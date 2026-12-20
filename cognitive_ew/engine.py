from __future__ import annotations
import hashlib, math
from pathlib import Path
import numpy as np

def generate_sub_noise_lpi_bpsk(
    n_samples: int = 8192,
    fs: float = 10_000_000.0,
    sym_rate: float = 625_000.0,
    fc: float = 1_250_000.0,
    snr_db: float = -8.0,
    seed: int = 2026,
) -> dict:
    """Synthesize sub-noise (-8 dB SNR) LPI BPSK signal buried below thermal noise floor."""
    rng = np.random.default_rng(seed)
    sps = int(round(fs / sym_rate))
    n_syms = n_samples // sps
    bits = 2.0 * rng.integers(0, 2, size=n_syms) - 1.0
    bb = np.repeat(bits, sps)[:n_samples]
    t = np.arange(n_samples, dtype=np.float64) / fs
    clean = bb * np.exp(1j * 2.0 * math.pi * fc * t)

    sig_pwr = float(np.mean(np.abs(clean) ** 2))
    noise_pwr = sig_pwr / (10.0 ** (snr_db / 10.0))
    noise = (rng.normal(0.0, math.sqrt(noise_pwr / 2.0), n_samples)
             + 1j * rng.normal(0.0, math.sqrt(noise_pwr / 2.0), n_samples))
    rx = clean + noise
    return {"rx": rx, "noise_only": noise, "fs": fs, "sym_rate": sym_rate, "fc": fc, "snr_db": snr_db}

def cyclostationary_scd_detect(rx: np.ndarray, fs: float = 10_000_000.0, target_alpha: float = 625_000.0) -> dict:
    """Compute Spectral Correlation Density (SCD) across cyclic frequencies alpha to detect sub-noise LPI signals."""
    x = np.asarray(rx, dtype=np.complex128)
    n = len(x)
    t = np.arange(n, dtype=np.float64) / fs
    alphas = np.linspace(250_000.0, 1_250_000.0, 41)
    scd_profile = np.zeros(len(alphas), dtype=np.float64)

    for idx, alpha in enumerate(alphas):
        # Conjugate cyclic autocorrelation at lag tau=1 sample (exploits BPSK baud-rate cyclostationarity)
        u_pos = x * np.exp(-1j * math.pi * alpha * t)
        u_neg = x * np.exp(+1j * math.pi * alpha * t)
        r_alpha = np.mean(u_pos[1:] * np.conj(u_neg[:-1]))
        scd_profile[idx] = abs(complex(r_alpha))

    peak_idx = int(np.argmax(scd_profile))
    est_alpha = float(alphas[peak_idx])
    med = max(float(np.median(scd_profile)), 1e-12)
    cyclic_snr_db = round(20.0 * math.log10(scd_profile[peak_idx] / med), 2)
    return {
        "alphas_hz": alphas,
        "scd_profile": scd_profile,
        "detected_cyclic_rate_hz": round(est_alpha, 1),
        "cyclic_peak_to_median_db": cyclic_snr_db,
        "lpi_detected": bool(cyclic_snr_db > 10.0 and abs(est_alpha - target_alpha) <= 30_000.0),
    }

def simulate_blind_fhss_dehopper(
    fs: float = 16_000_000.0,
    hop_samples: int = 1024,
    num_hops: int = 12,
    snr_db: float = 16.0,
    seed: int = 2026,
) -> dict:
    """Synthesize rapid FHSS burst stream (8 sps QPSK) and blindly track/de-hop every dwell period."""
    rng = np.random.default_rng(seed)
    hop_grid = np.array([-1.6e6, -1.0e6, -0.4e6, +0.4e6, +1.0e6, +1.6e6])
    true_freqs = rng.choice(hop_grid, size=num_hops)
    n_total = hop_samples * num_hops
    tx_rf = np.zeros(n_total, dtype=np.complex128)
    t_hop = np.arange(hop_samples, dtype=np.float64) / fs

    for h in range(num_hops):
        syms = ((2 * rng.integers(0, 2, size=hop_samples // 8) - 1)
                + 1j * (2 * rng.integers(0, 2, size=hop_samples // 8) - 1)) / math.sqrt(2.0)
        bb = np.repeat(syms, 8)
        tx_rf[h * hop_samples : (h + 1) * hop_samples] = bb * np.exp(1j * 2.0 * math.pi * true_freqs[h] * t_hop)

    noise_var = 1.0 / (10.0 ** (snr_db / 10.0))
    rx_rf = tx_rf + (rng.normal(0.0, math.sqrt(noise_var / 2.0), n_total)
                     + 1j * rng.normal(0.0, math.sqrt(noise_var / 2.0), n_total))

    n_fft = hop_samples * 8
    est_freqs = np.zeros(num_hops, dtype=np.float64)
    dehopped = np.zeros(n_total, dtype=np.complex128)
    fft_freqs = np.fft.fftfreq(n_fft, d=1.0 / fs)
    for h in range(num_hops):
        seg = rx_rf[h * hop_samples : (h + 1) * hop_samples]
        # 4th-power modulation stripping collapses QPSK hop onto a pure CW tone at 4*f_hat
        spec4 = np.abs(np.fft.fft((seg ** 4) * np.hanning(hop_samples), n=n_fft))
        f_hat = float(fft_freqs[int(np.argmax(spec4))]) / 4.0
        est_freqs[h] = f_hat
        dehopped[h * hop_samples : (h + 1) * hop_samples] = seg * np.exp(-1j * 2.0 * math.pi * f_hat * t_hop)

    freq_rmse_khz = round(float(np.sqrt(np.mean((est_freqs - true_freqs) ** 2))) / 1e3, 2)
    return {
        "rx_rf": rx_rf,
        "dehopped": dehopped,
        "true_freqs_mhz": np.round(true_freqs / 1e6, 2).tolist(),
        "est_freqs_mhz": np.round(est_freqs / 1e6, 2).tolist(),
        "hop_freq_rmse_khz": freq_rmse_khz,
        "fs": fs,
        "hop_samples": hop_samples,
    }

def run_cognitive_qlearning_antijam(num_channels: int = 6, episodes: int = 400, seed: int = 2026) -> dict:
    """Train tabular Q-Learning cognitive radio agent against a Markov sweeping jammer."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((num_channels, num_channels), dtype=np.float64)
    alpha_lr, gamma, eps = 0.25, 0.85, 0.15

    # Jammer sweeps +1 channel mod num_channels with 85% probability
    jam_ch = 0
    random_success, cog_success = [], []
    for ep in range(episodes):
        # Random hopping baseline
        rand_ch = int(rng.integers(0, num_channels))
        random_success.append(1.0 if rand_ch != jam_ch else 0.0)

        # Cognitive Q-learning action conditioned on last observed jammer channel
        state = jam_ch
        if rng.random() < eps:
            act = int(rng.integers(0, num_channels))
        else:
            act = int(np.argmax(Q[state]))

        # Advance jammer
        jam_ch = (jam_ch + 1) % num_channels if rng.random() < 0.85 else int(rng.integers(0, num_channels))
        reward = 1.0 if act != jam_ch else -1.0
        cog_success.append(1.0 if act != jam_ch else 0.0)
        Q[state, act] += alpha_lr * (reward + gamma * float(np.max(Q[jam_ch])) - Q[state, act])

    return {
        "random_hop_pdr_pct": round(100.0 * float(np.mean(random_success[-150:])), 1),
        "cognitive_qlearning_pdr_pct": round(100.0 * float(np.mean(cog_success[-150:])), 1),
        "pdr_curve_random": np.convolve(random_success, np.ones(25) / 25.0, mode="valid"),
        "pdr_curve_cognitive": np.convolve(cog_success, np.ones(25) / 25.0, mode="valid"),
    }

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
