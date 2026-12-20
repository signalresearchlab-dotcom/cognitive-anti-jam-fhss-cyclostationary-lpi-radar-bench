import json, subprocess, sys
from cognitive_ew.engine import (
    cyclostationary_scd_detect,
    generate_sub_noise_lpi_bpsk,
    run_cognitive_qlearning_antijam,
    simulate_blind_fhss_dehopper,
)

def test_cyclostationary_detects_sub_noise_lpi():
    lpi = generate_sub_noise_lpi_bpsk(snr_db=-8.0)
    res = cyclostationary_scd_detect(lpi["rx"], target_alpha=625_000.0)
    assert res["lpi_detected"] is True
    assert abs(res["detected_cyclic_rate_hz"] - 625_000.0) <= 25_000.0

def test_cyclostationary_rejects_pure_awgn():
    lpi = generate_sub_noise_lpi_bpsk(snr_db=-8.0)
    res = cyclostationary_scd_detect(lpi["noise_only"], target_alpha=625_000.0)
    assert res["lpi_detected"] is False

def test_blind_fhss_dehopper_tracks_hops():
    fhss = simulate_blind_fhss_dehopper(snr_db=16.0)
    assert fhss["hop_freq_rmse_khz"] < 150.0
    assert len(fhss["est_freqs_mhz"]) == 12

def test_qlearning_antijam_outperforms_random_hopping():
    ql = run_cognitive_qlearning_antijam(num_channels=6, episodes=400)
    assert ql["cognitive_qlearning_pdr_pct"] > ql["random_hop_pdr_pct"] + 7.0
    assert ql["cognitive_qlearning_pdr_pct"] > 90.0

def test_cli_self_test():
    r = subprocess.run([sys.executable, "-m", "cognitive_ew", "--self-test"], capture_output=True, text=True, check=True)
    data = json.loads(r.stdout)
    assert data["lpi_detected"] is True
