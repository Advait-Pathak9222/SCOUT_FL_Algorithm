# SCOUT-FL

Reference implementation, archived logs, and reproduction artifacts for **SCOUT-FL** (*Sensing-aware Client selection for Over-the-air Uplink Training in Federated Learning*): **"SCOUT-FL: Cognitive Primal-Dual Client Scheduling for Physically Coupled ISAC Over-the-Air Federated Learning."**

This repository contains the SCOUT-FL source code, unit tests, configurations, reproduction scripts, compact machine-readable result CSVs (including aggregated outputs of compared methods for table/Pareto verification), vector sensing figures, checksum manifests, and 805 raw per-seed SCOUT-FL run logs inside `SCOUT_FL_code_and_data.zip`. **No baseline source code is included.**

## Repository Layout

```text
.
├── SCOUT_FL_code_and_data.zip         # Archived code + stats + summaries + metadata + 805 raw SCOUT-FL JSONs
├── scout_fl/                          # Maintained SCOUT-FL implementation, configs, tests, analysis
├── historical/
│   └── archived_sensing_e371816/      # Exact pre-fix sensing code from commit e371816 (read-only provenance)
├── scripts/
│   ├── check_reference.py             # Reconstructs full-power reference CRB & checks coupled >= reference
│   ├── reproduce_sensing.py           # Reproduces Sec. VI-F CSVs, paired leakage checks, Fig. 4 & Fig. 5
│   └── README.md                      # Tested versions, exact CLI commands, and paper mapping
├── analysis/
│   ├── reproduce_main_table.py        # Table II & Table V probing block from saved CSVs
│   ├── reproduce_pareto_analysis.py   # Table III (n=16 distinct feasible & n=22 campaign-weighted)
│   ├── reproduce_mse_diagnostics.py   # Nominal MSE tail-risk diagnostics (soft/hard/safeguard/reselect)
│   └── reproduce_statistics.py        # Deduplication counts & current 18-distinct Sec. VI-F aggregate
├── results/
│   ├── sensing_revision/              # Current Fig. 4 (scout_control.pdf), Fig. 5 (scout_radio.pdf) & CSVs
│   ├── summaries/                     # Machine-readable CSVs (physical_layer_results.csv is HISTORICAL; see below)
│   ├── metadata/                      # Checksums, inclusion manifests, config mapping, experiment manifest
│   └── stats/                         # Saved diagnostics, audits, scaling, regret, convergence JSON/TXT logs
├── requirements.txt
├── LICENSE
└── README.md
```

Total complete archived run records across the study: **2,415** (150 rounds each, 0 incomplete): **805** SCOUT-FL-family JSON logs (bundled verbatim in `SCOUT_FL_code_and_data.zip` under `results/runs/`) and **1,610** baseline result logs (compact aggregated metrics exported in `results/summaries/*.csv`). No replacement runs were generated during this revision.

## Historical Notes & Provenance

- **Original checksums:** `results/metadata/original_checksums.csv` records SHA-256 checksums for all original outer `results/` files, `SCOUT_FL_code_and_data.zip`, and all nested files inside `SCOUT_FL_code_and_data.zip/results/`. Raw run JSONs in `SCOUT_FL_code_and_data.zip/results/runs/` remain byte-for-byte unchanged.
- **Historical 27-entry physical-layer summary:** `results/summaries/physical_layer_results.csv` (27 sweep entries / 23 distinct) and `results/metadata/configuration_mapping.csv` are preserved verbatim as **historical** files so `scripts/reproduce_sensing.py` reads the exact original paths. Companion inclusion flags and exclusion reasons live in `results/metadata/physical_layer_inclusion.csv` and `results/metadata/reference_audit_manifest.csv`.
- **Archived clutter/SI double-application (commit `e371816`):** The historical `build_scenario` (preserved under `historical/archived_sensing_e371816/`) passed `clutter_ratio` and `si_ratio` into `sensing_snr` / `bistatic_physical_snr`, and `run_fl_synthetic.py` passed them again into `realized_sensing_crb` -> `apply_echo_coupling`. Consequently, **every `C_sensing_clutter=` entry (including `0.0`) is excluded** from the current Section VI-F analysis. The maintained code in `scout_fl/experiments/run_synthetic.py` fixes this by keeping the selection reference free of clutter and self-interference so `apply_echo_coupling` applies both ratios exactly once (verified by unit tests in `scout_fl/tests/test_sensing.py`). Excluded clutter runs are **not** described as corrected evidence, and no replacement runs were generated.
- **Legacy `results/stats/gap_pareto.json`:** Pre-revision 25-entry campaign containing 7 nominal aliases; retained for provenance only. Headline Table III statistics use `results/summaries/pareto_results.csv` and `results/summaries/statistical_comparisons.csv` (`n=16` distinct feasible OFAT configurations).

## Current Figures (Superseding Prior Sensing Plots)

- **Current Fig. 4:** [`results/sensing_revision/scout_control.pdf`](results/sensing_revision/scout_control.pdf) — (a) dual price, (b) budget sweep, (c) echo leakage, (d) power-backoff scatter. Supersedes prior `figM4_dual_radar_strip.pdf` (and earlier `figC5`/`figC7` clutter panels).
- **Current Fig. 5:** [`results/sensing_revision/scout_radio.pdf`](results/sensing_revision/scout_radio.pdf) — (a) transmit power (retained with OFAT), (b) interference, (c) bandwidth, (d) bandwidth budget violations. Supersedes prior `figM5_phy_strip.pdf` (including the removed simulated-error CRB panel).
- **Important scope note:** These are **model-based sensing results** and **repeated observations** (same nominal rounds paired across coupling/leakage settings). Prior claims of empirical ML localisation or independent validation using Gaussian errors sampled from inverse information have been removed.

## Numerical Reference Model vs. Physical Bistatic Equation

The archived experiments evaluate a **calibrated numerical reference model**, separate from the physical bistatic radar equation:

- **Full-power selection reference SNR:** For client-target range $r$ (metres), transmit power cap $p$ (dBm), and per-target reflectivity $R_m = \max(\mathcal{N}(1, 0.3^2), 10^{-3})$ drawn from `numpy.random.default_rng(seed)`:
  $$\mathrm{SNR}^{\mathrm{ref}}_{k,m} = 100 \, R_m \, 10^{(p + 15)/10} \left(\frac{10}{\max(r, 10)}\right)^2.$$
- **FIM & CRB (Eq. 16):** Fixed range coefficient `k_range = 1.0`, angular coefficient `k_angle` (`0.05` nominal), weak identity prior $\mathbf{J}_0 = 0.001\,\mathbf{I}_2$, and **unit target weights**. Equation (16) is the **sum** of inverse-information traces, $\sum_{m=1}^M \operatorname{tr}(\mathbf{J}_m(\mathcal{S})^{-1})$.
- **Coupled calculation:** `apply_echo_coupling` applies AirComp precoder power backoff $\alpha_{k,t}$ and the interference denominator of Eq. (14) **once**.
- **Proposition 6 fixed-cohort comparison:** Pairs identical active sets across coupling/leakage settings (`paired_leakage.csv`).
- **Bandwidth deadline expression:** $B^\star$ specifies the minimum feasible bandwidth for a fixed client set under a latency deadline; **no latency deadline was active** during the fixed-bandwidth sweeps.

## Reproduction Scope & Verified Environment

Tested with **Python `3.11.2`**, **NumPy `2.4.4`**, and **Matplotlib `3.10.8`**.

1. **Sensing audit and current Fig. 4 / Fig. 5 (from a clean directory, outer review ZIP):**
   ```bash
   python3 /path/to/repo/scripts/check_reference.py /abs/path/to/outer_review_release.zip
   python3 /path/to/repo/scripts/reproduce_sensing.py /abs/path/to/outer_review_release.zip /path/to/output_dir
   ```
   See [`scripts/README.md`](scripts/README.md) for details. `check_reference.py` writes `reference_audit.csv` in the current working directory and verifies **70,500 retained round records** (`10` `tccn_main`, `250` `tccn_campaign`, and `210` retained `tccn_phy` logs) at 5-decimal precision (`5.001e-6`). Note that this distinguishes **full-power reference reconstruction** from the **coupled ordering check** (`crb <= crb_coupled`); baseline trajectories are not reconstructed.
2. **Other summary tables (no GPU required):**
   ```bash
   python3 analysis/reproduce_main_table.py
   python3 analysis/reproduce_pareto_analysis.py
   python3 analysis/reproduce_mse_diagnostics.py
   python3 analysis/reproduce_statistics.py
   ```
3. **Unit tests & small-`N` audit:**
   ```bash
   pip install -r requirements.txt
   pytest scout_fl/tests -q
   python -m scout_fl.analysis.verify_submodularity
   python -m scout_fl.analysis.optimality_gap --trials 50 --out optimality_gap_check.json
   ```
4. **Baselines omitted:** Competing third-party baseline implementations are excluded, so baseline training cannot be rerun solely from this repository.

## Key Verified Results

- **Nominal point** (`CIFAR-10`, `N=100`, `K=10`, `T=150`, `B=1 MHz`, `P_max=-15 dBm`, `eps=1e-3`, independent per-round Rician `K=6 dB` fading, 5 seeds, sample SD `ddof=1`, pooled medians):
  - Soft SCOUT-FL: `51.00 ± 3.05%` final (`54.41%` peak), uncoupled CRB `0.0687`, coupled CRB `0.536` med / `0.575` final, MSE/eps `0.713` med / `2.821` mean, `21.1%` violations (`158/750`).
  - Hard gate (`scout_greedy`): `50.47 ± 3.81%` final (`53.03%` peak), uncoupled CRB `0.0649`, coupled CRB `0.511` med / `0.361` final, MSE/eps `0.651` med / `0.716` mean, `3.3%` violations (`25/750`).
- **OFAT Pareto (`tccn_campaign`, transmit-power sweep retained here):** 25 sweep entries → 19 distinct (**16 distinct feasible**). Soft SCOUT-FL holds **`62.5%` (`10/16`)** coupled Pareto share (hard gate `68.8%`, `11/16`; CollabSenseFed drops `81.2% → 12.5%`).
- **Section VI-F retained radio aggregate** (excluding every `C_sensing_clutter=` entry including `0.0`: **21 entries**, 7 methods, 5 seeds = **735 runs**; 4 nominal aliases counted once → **18 distinct configurations**; arithmetic mean and sample SD across 18 five-seed accuracy means):
  - Soft SCOUT-FL (`scout_v2`): **`49.40 ± 2.72%`**, mean aggregation MSE **`0.001886`**
  - Hard gate (`scout_greedy`): **`49.90 ± 2.11%`**, mean aggregation MSE **`0.005581`**
  - CollabSenseFed: **`49.59 ± 0.82%`**, mean aggregation MSE **`0.006923`**
  *(Note: soft selection does not have the highest mean radio accuracy; hard gate and CollabSenseFed are higher, while soft selection achieves lower mean aggregation MSE.)*
- **Fig. 4(d) paired nominal soft cohorts (`xi = 0`, model-based, repeated observations):** 5 seeds × 150 rounds = **750 strict increases** (`crb_coupled > crb`), median within-round ratio **`9.21`**. Across all 6 leakage levels (`0.0` to `0.1`), soft cohorts are identical; pooled median coupled CRB rises `0.536 → 1.894` (soft) and `0.941 → 2.404` (CollabSenseFed).
- **Fig. 5(d) `4 MHz` budget violations (model-based, repeated observations):** **`25.1%`** (soft), **`88.8%`** (hard), **`100.0%`** (CollabSenseFed).
- **JL-sketch gradient probing (`d_s=128, P=10`):** `6.17 KiB/round` (`6,320 B`; `1,619×` unrounded cut vs. `9,992.58 KiB/round` = `10,232,400 B` full; `1 KiB = 1,024 B`), `8.33 ms` compute (`9.4×` faster), `51.40%` accuracy (paired `t`-test: `+0.40 ± 3.51 pp`, 95% CI `[-3.96, +4.75] pp`, `p = 0.814`).
- **Exact small-`N` audit (50 trials, 1,001 subsets each):** `mu = 0`: `0.9977` mean / `0.9798` min / `74%` feasible; `mu = 3`: `0.9893` mean / `0.6057` min / `98%` feasible.
- **Scalability (single-thread CPU):** `103.7 ms` (`18.1 KiB`) at `N=100` (`10.0×` vs. Asaad), `2.67 s` (`234.8 KiB`) at `N=500` (`13.1×`), `11.2 s` (`881.6 KiB`) at `N=1000` (`16.3×`).

## License

Released under the MIT License (`Copyright (c) 2026 The Authors`) for anonymous peer review.
