# Cognitive Anti-Jamming FHSS, Cyclostationary LPI Detector & Q-Learning EW Bench

Defense Electronic Warfare (EW) and Cognitive Radio DSP suite combining **Cyclostationary Spectral Correlation Density (`SCD`)** for sub-noise (`-8 dB` SNR) LPI waveform interception, **4th-power blind `FHSS` hop-carrier tracking & digital de-hopping**, and **Markov `Q-Learning` cognitive jamming avoidance**.

## Diagnostic Visualizations
![Cyclostationary LPI Detection](plots/01_cyclostationary_lpi_detection.png)
![Blind FHSS Hop Tracking](plots/02_blind_fhss_hop_tracking.png)
![Cognitive Q-Learning Anti-Jam PDR](plots/03_cognitive_qlearning_antijam_pdr.png)
![De-Hopped QPSK Constellation](plots/04_dehopped_qpsk_constellation.png)

## Quickstart & CLI
```bash
pip install numpy matplotlib pytest
pytest -v
python3 -m cognitive_ew --self-test
python3 generate_artifacts.py
```

## Sample Capture & Provenance
- **IQ File:** `data/fhss_12hop_16msps_capture.cf32` (`complex64`, `16 MSPS`, 12-hop pseudo-random QPSK FHSS capture)
- **Audit Report & SHA-256:** `reports/cognitive_ew_report.json`
- **Verification Status:** `5/5 pytest` passing (`hardware_status: NOT_EXECUTED`).

---

## Author & License

- **Author:** Shahnawaz Khurram — Principal RF & DSP Engineer
- **Organization:** [Signal Research Lab](https://github.com/signalresearchlab-dotcom)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)

## Consulting, Custom R&D & Collaboration

![Signal Research Lab — Consulting & Collaboration](https://raw.githubusercontent.com/signalresearchlab-dotcom/cognitive-anti-jam-fhss-cyclostationary-lpi-radar-bench/main/SIGNAL_RESEARCH_LAB_SERVICES.png)
