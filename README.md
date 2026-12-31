# SCOUT-FL

Reference implementation and experimental data for **SCOUT-FL** (*Sensing-aware Client selection for Over-the-air Uplink Training in Federated Learning*), a cognitive client scheduler for ISAC-enabled over-the-air federated learning.

This repository contains the SCOUT-FL implementation, unit tests, configuration files, and generated SCOUT-FL result logs. Baseline implementations are omitted.

## Hardware Environment

All reported experiments and verification steps were run on the following hardware:

| Purpose | Hardware | Memory / Notes |
| --- | --- | --- |
| Main FL training, 25-point campaign, 27 RF/radar sweeps, ablations, JL probing, audits | NVIDIA L4 GPU (Google Colab runtime) | 24 GB VRAM; single-process runs with deterministic cuDNN settings |
| Single-thread scalability benchmark (`N = 100` to `1000`, `M = 3, 10, 25`) | Google Colab CPU | Single-threaded Python (`tracemalloc` heap tracking) |
| Local development, unit testing, figure generation, LaTeX compilation | Apple MacBook Pro (M2 Pro) | 16 GB unified RAM, macOS |

## Contents

```text
.
├── SCOUT_FL_code_and_data.zip   # Full bundle: scout_fl/ + configs + tests + stats + 805 raw SCOUT-FL run JSONs
├── scout_fl/
│   ├── sim/                     # Physical link budget, Rician/Rayleigh fading, AirComp, bistatic FIM/CRB, latency
│   ├── fl/                      # CNN models, clients/server, FedAvg, 5 datasets, Dirichlet/spatial splits, JL sketch
│   ├── objectives/              # Facility-location learning, log-det FIM sensing, coverage, fairness, primal-dual
│   ├── selection/               # Selector interface, lazy greedy, SCOUT-FL penalized greedy (O(1) MSE tracking)
│   ├── experiments/             # End-to-end SCOUT-FL federated training & synthetic scenario runners
│   ├── analysis/                # Submodularity check, exact small-N audit, regret, feasibility, convergence scripts
│   ├── configs/                 # TCCN configs (campaign_tccn.yaml, fl_cifar.yaml, fl_synthetic_small.yaml, ablation.yaml)
│   ├── utils/                   # Config loader, device helper, deterministic seeding, atomic JSON run store
│   └── tests/                   # Unit tests for AirComp, sensing/FIM, utilities, primal-dual, FL pipeline
├── results/
│   └── stats/                   # Aggregated summary JSON/TXT logs (digests, diagnostics, audits, scaling, regret)
├── requirements.txt
├── LICENSE
└── README.md
```

`SCOUT_FL_code_and_data.zip` includes everything above plus `results/runs/`, containing all **805** per-seed SCOUT-FL JSON logs (`scout_v2`, `scout_greedy`, component ablations, JL-sketch probing runs, budget/weight sensitivity sweeps, reselection, safeguard checks, and Stage 6/7 campaign and physical-layer sweeps; 153.9 MB uncompressed, ~18.4 MB compressed).

## Setup

Python 3.10 or 3.11 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To inspect the full raw per-seed logs:

```bash
unzip SCOUT_FL_code_and_data.zip -d scout_fl_full
```

## Verification & Quick Checks

Run the unit test suite:

```bash
pytest scout_fl/tests -q
```

Verify numerical submodularity and the exact small-`N` brute-force optimality-gap audit (`N=14, K=4, M=3`, 50 trials):

```bash
python -m scout_fl.analysis.verify_submodularity
python -m scout_fl.analysis.optimality_gap --trials 50 --out optimality_gap_check.json
```

## Key SCOUT-FL Results (5-Seed L4 Runs)

Nominal point (`CIFAR-10`, `N=100`, `K=10`, `T=150`, `B=1 MHz`, `P_max=-15 dBm`, `eps=1e-3`, independent per-round Rician `K=6 dB` fading):

| Metric | SCOUT-FL (soft) | SCOUT-FL (hard gate) |
| --- | --- | --- |
| Final test accuracy (peak) | 51.00 ± 2.72% (54.41%) | 50.47 ± 3.41% (53.04%) |
| Uncoupled final CRB | 0.0687 | 0.0649 |
| Coupled CRB (median / final) | 0.554 / 0.575 | 0.518 / 0.361 |
| Median `MSE / eps` | 0.71 | 0.65 |
| Constraint violation rate | 21.1% | 3.3% |
| Jaccard overlap w/ comm-only | 0.160 | 0.169 |
| Coupled Pareto share (22 feasible OFAT pts) | 72.7% (16/22) | 77.3% (17/22) |

Additional verified highlights (full logs in `results/stats/` and `SCOUT_FL_code_and_data.zip`):

- **Cross-dataset peak / final accuracy (`tccn_campaign`):** CIFAR-10 `54.4% / 51.0%`, CIFAR-100 `21.7% / 20.7%`, EMNIST `78.9% / 77.0%`, Fashion-MNIST `85.2% / 81.6%`, UCI-HAR `94.0% / 92.6%`.
- **JL-sketch gradient probing (`d_s=128, P=10`):** `6.2 KB/round` (`1,612×` reduction vs. `9,992.6 KB/round` full gradient), `8.3 ms` compute (`9.5×` faster), `51.40%` accuracy (`p = 0.814` paired t-test vs. full probing).
- **Exact small-`N` audit (50 trials, 1,001 subsets each):** `mu = 0`: `0.9977` mean / `0.9798` min / `74%` feasible; `mu = 3`: `0.9893` mean / `0.6057` min / `98%` feasible.
- **Measured curvature (`gamma`):** `0.99945 ± 0.00013` (5 seeds), refining `(1 - 1/e)` from `0.63212` to `0.63227`.
- **Physical-layer sweeps (27 points, `tccn_phy`):** `50.1 ± 4.2%` mean accuracy; exact peak at closed-form `B* = 1.0 MHz` (`51.00%`); `0.278` coupled CRB at `INR = +7 dB`; monotone `0.71–0.88 eps` median MSE.

## License

Released under the MIT License for research reproducibility.
