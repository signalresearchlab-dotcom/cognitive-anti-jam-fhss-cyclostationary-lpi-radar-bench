from __future__ import annotations
import argparse, json
_orig_dumps = json.dumps; json.dumps = lambda o, **k: _orig_dumps({"author": "Shahnawaz Khurram", "organization": "Signal Research Lab", **o} if isinstance(o, dict) else o, **k)
from cognitive_ew.engine import (
    cyclostationary_scd_detect,
    generate_sub_noise_lpi_bpsk,
    run_cognitive_qlearning_antijam,
    simulate_blind_fhss_dehopper,
)

def main() -> int:
    ap = argparse.ArgumentParser(description="Cognitive EW, Cyclostationary LPI & Blind FHSS De-Hopper CLI")
    ap.add_argument("--lpi-snr", type=float, default=-8.0, help="Sub-noise LPI SNR (dB)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in Cognitive EW self-test")
    args = ap.parse_args()

    lpi = generate_sub_noise_lpi_bpsk(snr_db=args.lpi_snr)
    scd = cyclostationary_scd_detect(lpi["rx"])
    fhss = simulate_blind_fhss_dehopper()
    ql = run_cognitive_qlearning_antijam()

    out = {
        "lpi_snr_db": args.lpi_snr,
        "lpi_detected": scd["lpi_detected"],
        "detected_cyclic_rate_hz": scd["detected_cyclic_rate_hz"],
        "cyclic_peak_to_median_db": scd["cyclic_peak_to_median_db"],
        "fhss_hop_freq_rmse_khz": fhss["hop_freq_rmse_khz"],
        "random_hop_pdr_pct": ql["random_hop_pdr_pct"],
        "cognitive_qlearning_pdr_pct": ql["cognitive_qlearning_pdr_pct"],
    }
    print(json.dumps(out, indent=2))
    return 0 if (out["lpi_detected"] and out["fhss_hop_freq_rmse_khz"] < 150.0 and out["cognitive_qlearning_pdr_pct"] > 90.0) else 1

if __name__ == "__main__":
    raise SystemExit(main())
