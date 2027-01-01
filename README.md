# SCOUT-FL

Reference implementation and verified experimental summaries for **SCOUT-FL** (*Sensing-aware Client selection for Over-the-air Uplink Training in Federated Learning*): **"SCOUT-FL: Cognitive Primal-Dual Client Scheduling for Physically Coupled ISAC Over-the-Air Federated Learning."**

This repository contains the SCOUT-FL source code, unit tests, configurations, lightweight CPU reproduction scripts, compact machine-readable result CSVs (including aggregated outputs of compared methods for table/Pareto verification), and 805 raw per-seed SCOUT-FL run logs inside `SCOUT_FL_code_and_data.zip`. **No baseline source code is included.**

## Hardware Environment

| Purpose | Hardware | Memory / Notes |
| --- | --- | --- |
| FL training, OFAT campaign, RF/radar sweeps, ablations, JL probing, audits | NVIDIA L4 GPU (Google Colab runtime) | 24 GB VRAM; deterministic cuDNN settings |
| Single-thread scalability benchmark (`N = 100` to `1000`, `M = 3, 10, 25`) | Google Colab CPU | Single-threaded Python (`tracemalloc` heap tracking) |
| Local development, unit testing, analysis, figure generation, LaTeX compilation | Apple MacBook Pro (M2 Pro) | 16 GB unified RAM, macOS |

## Repository Layout

```text
.
├── SCOUT_FL_code_and_data.zip   # Full bundle: code + summaries + metadata + stats + 805 raw SCOUT-FL JSONs
├── scout_fl/                    # SCOUT-FL implementation, configs, tests, and analysis modules
├── analysis/
│   ├── reproduce_main_table.py      # Reproduces Table II & Table V probing block from CSVs
│   ├── reproduce_pareto_analysis.py # Reproduces Table III (n=16 distinct & n=22 campaign-weighted)
│   ├── reproduce_mse_diagnostics.py # Reproduces nominal MSE tail-risk audit (soft/hard/safeguard/reselect)
│   └── reproduce_statistics.py      # Reproduces deduplication counts & 23-distinct PHY aggregates
├── results/
│   ├── summaries/               # Machine-readable CSVs (nominal, campaign, distinct, pareto, PHY, probing, MSE, stats)
│   ├── metadata/                # experiment_manifest.csv & configuration_mapping.csv (SHA-256 deduplication map)
│   └── stats/                   # Saved diagnostics, audits, scaling, regret, convergence JSON/TXT logs
├── requirements.txt
├── LICENSE
└── README.md
```

Total complete archived run records across the study: **2,415** (150 rounds each, 0 incomplete): **805** SCOUT-FL-family JSON logs (bundled in `SCOUT_FL_code_and_data.zip` under `results/runs/`) and **1,610** baseline result logs (compact aggregated metrics exported in `results/summaries/*.csv`).

> **Legacy archive note:** `results/stats/gap_pareto.json` originates from an earlier pre-revision 25-entry campaign containing 7 repeated nominal entries and is retained for provenance only. Headline manuscript statistics use `results/summaries/pareto_results.csv` and `results/summaries/statistical_comparisons.csv` (`n=16` distinct feasible OFAT configurations).

## Reproduction Scope

1. **Reproduce reported tables & statistics from saved results (no GPU required):**
   ```bash
   python3 analysis/reproduce_main_table.py
   python3 analysis/reproduce_pareto_analysis.py
   python3 analysis/reproduce_mse_diagnostics.py
   python3 analysis/reproduce_statistics.py
   ```
2. **Verify unit tests, submodularity, and exact small-`N` audit:**
   ```bash
   pip install -r requirements.txt
   pytest scout_fl/tests -q
   python -m scout_fl.analysis.verify_submodularity
   python -m scout_fl.analysis.optimality_gap --trials 50 --out optimality_gap_check.json
   ```
3. **Rerunning SCOUT-FL training from scratch:** Entry points are in `scout_fl/experiments/` with configs in `scout_fl/configs/campaign_tccn.yaml`. Competing third-party baselines are intentionally omitted from this release, so baseline training cannot be rerun solely from this repository.

## Key Verified Results (5 Seeds, Sample SD `ddof=1`, Pooled Medians)

Nominal point (`CIFAR-10`, `N=100`, `K=10`, `T=150`, `B=1 MHz`, `P_max=-15 dBm`, `eps=1e-3`, independent per-round Rician `K=6 dB` fading):

| Metric | SCOUT-FL (soft) | SCOUT-FL (hard gate) |
| --- | --- | --- |
| Final test accuracy (peak) | 51.00 ± 3.05% (54.41%) | 50.47 ± 3.81% (53.03%) |
| Uncoupled final CRB | 0.0687 | 0.0649 |
| Coupled CRB (pooled med / final) | 0.536 / 0.575 | 0.511 / 0.361 |
| Pooled median / mean `MSE / eps` | 0.713 / 2.821 | 0.651 / 0.716 |
| Constraint violation rate | 21.1% (158/750) | 3.3% (25/750) |
| Coupled Pareto share (`n=16` distinct feasible) | 62.5% (10/16) | 68.8% (11/16) |

Additional highlights:
- **OFAT deduplication (`tccn_campaign`):** 25 sweep entries → **19 distinct configurations** (**16 distinct feasible**, excluding `-25/-30/-35 dBm`; 7 identical nominal aliases verified by SHA-256). Over the 16 distinct feasible configs: CollabSenseFed drops `81.2% → 12.5%` under precoder coupling (`+1.02 pp` mean / `+2.19 pp` median accuracy gain, `-46.6 pp` violations, `12/0/4` W/T/L, LOCO `[+0.88, +1.56] pp`); Sensing-Native drops `68.8% → 25.0%`; CRB-Only drops `100% → 18.8%`.
- **Physical-layer sweeps (`tccn_phy`):** 27 sweep entries → **23 distinct configurations** (5 nominal aliases). SCOUT-FL averages `49.89 ± 2.65%` accuracy with `3.6×` lower mean MSE than CollabSenseFed (`1.76×10^-3` vs. `6.40×10^-3`), peaking at `B* = 1.0 MHz` (`51.00%`).
- **JL-sketch gradient probing (`d_s=128, P=10`):** `6.17 KiB/round` (`6,320 B`; `1,619×` unrounded cut vs. `9,992.58 KiB/round` = `10,232,400 B` full gradient; `1 KiB = 1,024 B`), `8.33 ms` compute (`9.4×` faster), `51.40%` accuracy (paired `t`-test: `+0.40 ± 3.51 pp`, 95% CI `[-3.96, +4.75] pp`, `p = 0.814`).
- **Exact small-`N` audit (50 trials, 1,001 subsets each):** `mu = 0`: `0.9977` mean / `0.9798` min / `74%` feasible; `mu = 3`: `0.9893` mean / `0.6057` min / `98%` feasible.
- **Scalability (Colab CPU, single-thread):** `103.7 ms` (`18.1 KiB`) at `N=100` (`10.0×` vs. Asaad), `2.67 s` (`234.8 KiB`) at `N=500` (`13.1×`), `11.2 s` (`881.6 KiB`) at `N=1000` (`16.3×`).

## License

Released under the MIT License (Copyright (c) 2026 The Authors) for anonymous peer review.
