import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cognitive_ew.engine import (
    cyclostationary_scd_detect,
    generate_sub_noise_lpi_bpsk,
    run_cognitive_qlearning_antijam,
    sha256_file,
    simulate_blind_fhss_dehopper,
)

def main():
    lpi = generate_sub_noise_lpi_bpsk(snr_db=-8.0, seed=2026)
    scd_sig = cyclostationary_scd_detect(lpi["rx"], target_alpha=625_000.0)
    scd_noise = cyclostationary_scd_detect(lpi["noise_only"], target_alpha=625_000.0)
    fhss = simulate_blind_fhss_dehopper(snr_db=16.0, seed=2026)
    ql = run_cognitive_qlearning_antijam(num_channels=6, episodes=400, seed=2026)

    iq_path = Path("data/fhss_12hop_16msps_capture.cf32")
    fhss["rx_rf"].astype(np.complex64).tofile(iq_path)

    # Plot 1: Cyclostationary SCD Sub-Noise LPI Detection (-8 dB SNR)
    plt.figure(figsize=(8.4, 4.1), dpi=140)
    plt.plot(scd_sig["alphas_hz"] / 1e3, scd_sig["scd_profile"], lw=1.8, color="#1f77b4", label=f"Sub-Noise LPI (-8 dB SNR, Peak={scd_sig['cyclic_peak_to_median_db']} dB)")
    plt.plot(scd_noise["alphas_hz"] / 1e3, scd_noise["scd_profile"], "--", lw=1.2, color="gray", label="Pure Thermal AWGN Floor")
    plt.axvline(625.0, color="#2ca02c", ls=":", lw=1.3, label="True Baud-Rate Cyclic Frequency (625 kHz)")
    plt.grid(True, alpha=0.3); plt.xlabel("Cyclic Frequency alpha (kHz)"); plt.ylabel("Spectral Correlation |R_alpha|")
    plt.title("Cyclostationary Spectral Correlation Density (SCD) Sub-Noise LPI Intercept")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/01_cyclostationary_lpi_detection.png"); plt.close()

    # Plot 2: Blind FHSS Hop Tracking & Frequency Recovery
    hops = np.arange(1, len(fhss["true_freqs_mhz"]) + 1)
    plt.figure(figsize=(8.4, 4.1), dpi=140)
    plt.step(hops, fhss["true_freqs_mhz"], where="mid", lw=2.0, color="black", label="True Emitter Hop Carrier (MHz)")
    plt.plot(hops, fhss["est_freqs_mhz"], "o--", color="#d62728", label=f"4th-Power Blind Tracker (RMSE={fhss['hop_freq_rmse_khz']} kHz)")
    plt.grid(True, alpha=0.3); plt.xlabel("Hop Dwell Index"); plt.ylabel("Baseband Offset (MHz)")
    plt.title("Blind FHSS Hop Carrier Tracking & Digital De-Hopping")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/02_blind_fhss_hop_tracking.png"); plt.close()

    # Plot 3: Cognitive Q-Learning Anti-Jamming Learning Curve
    plt.figure(figsize=(8.4, 4.1), dpi=140)
    plt.plot(100.0 * ql["pdr_curve_random"], "--", color="#d62728", alpha=0.8, label=f"Unintelligent Random Hopping (PDR={ql['random_hop_pdr_pct']}%)")
    plt.plot(100.0 * ql["pdr_curve_cognitive"], lw=2.0, color="#2ca02c", label=f"Cognitive Q-Learning Agent (PDR={ql['cognitive_qlearning_pdr_pct']}%)")
    plt.ylim(50, 102); plt.grid(True, alpha=0.35); plt.xlabel("Training Dwell Episode"); plt.ylabel("Rolling Packet Delivery Ratio (%)")
    plt.title("Reinforcement Learning (Q-Learning) Cognitive Jamming Avoidance")
    plt.legend(); plt.tight_layout(); plt.savefig("plots/03_cognitive_qlearning_antijam_pdr.png"); plt.close()

    # Plot 4: De-Hopped QPSK Constellation Lock
    bb = fhss["dehopped"][::8][:1200]
    bb /= np.sqrt(np.mean(np.abs(bb) ** 2))
    plt.figure(figsize=(5.4, 5.0), dpi=140)
    plt.scatter(bb.real, bb.imag, s=8, alpha=0.5, color="#1f77b4")
    plt.axhline(0, color="gray", lw=0.7); plt.axvline(0, color="gray", lw=0.7)
    plt.xlim(-1.6, 1.6); plt.ylim(-1.6, 1.6); plt.grid(True, alpha=0.3)
    plt.xlabel("In-Phase (I)"); plt.ylabel("Quadrature (Q)")
    plt.title("Blindly De-Hopped 12-Hop FHSS QPSK Constellation")
    plt.tight_layout(); plt.savefig("plots/04_dehopped_qpsk_constellation.png"); plt.close()

    rep = {
        "capture_file": str(iq_path),
        "capture_sha256": sha256_file(iq_path),
        "lpi_snr_db": -8.0,
        "lpi_detected": scd_sig["lpi_detected"],
        "cyclic_peak_to_median_db": scd_sig["cyclic_peak_to_median_db"],
        "fhss_hop_freq_rmse_khz": fhss["hop_freq_rmse_khz"],
        "random_hop_pdr_pct": ql["random_hop_pdr_pct"],
        "cognitive_qlearning_pdr_pct": ql["cognitive_qlearning_pdr_pct"],
        "hardware_status": "NOT_EXECUTED (synthetic 16 MSPS complex64 Cognitive EW benchmark)",
    }
    Path("reports/cognitive_ew_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))

if __name__ == "__main__":
    main()
