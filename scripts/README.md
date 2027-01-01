# Sensing Verification & Reproduction Scripts

Both scripts read **archived saved data only** (no training, no GPU, no baseline code) and accept the absolute path of the completed outer review ZIP (containing `SCOUT_FL_code_and_data.zip`, `results/summaries/*.csv`, and `results/metadata/*.csv` at the archive root).

## Tested Environment

- **Python:** `3.11.2`
- **NumPy:** `2.4.4`
- **Matplotlib:** `3.10.8`

## Exact Commands (from a clean working directory)

```bash
# 1. Reconstruct full-power reference CRB for all archived SCOUT-FL logs
#    Writes reference_audit.csv in the current working directory.
python3 /path/to/repo/scripts/check_reference.py /abs/path/to/outer_review_release.zip

# 2. Reproduce Section VI-F tables, paired leakage checks, Fig. 4, and Fig. 5
#    Optional second argument selects the output directory (default: '.').
python3 /path/to/repo/scripts/reproduce_sensing.py /abs/path/to/outer_review_release.zip /path/to/output_dir
```

Note: both scripts expect a root-level outer ZIP (such as the `anonymous.4open.science` download archive). `check_reference.py` writes `reference_audit.csv` in the current working directory. Companion inclusion flags separating retained runs from excluded `C_sensing_clutter=` rows live in `results/metadata/reference_audit_manifest.csv` and `results/metadata/physical_layer_inclusion.csv`.

## Paper Mapping

| Output file (`results/sensing_revision/`) | Script | Manuscript target | Notes |
| --- | --- | --- | --- |
| `reference_audit.csv` | `check_reference.py` | Reference CRB audit (Sec. II-D, VI-F) | 70,500 retained round records across 10 `tccn_main`, 250 `tccn_campaign`, and 210 retained `tccn_phy` logs verified at 5-decimal precision (`5.001e-6`). Baseline trajectories are not reconstructed. Companion inclusion flags in `results/metadata/reference_audit_manifest.csv`. |
| `phy_included.csv` | `reproduce_sensing.py` | Section VI-F retained sweep (147 rows = 21 entries × 7 methods) | Excludes all 6 `C_sensing_clutter=` entries (including `0.0`); marks the 18 distinct representative configurations. |
| `phy_aggregate.csv` | `reproduce_sensing.py` | Section VI-F 18-config aggregate | Arithmetic mean and sample SD (`ddof=1`) across 18 five-seed accuracy means and mean aggregation MSE. |
| `paired_leakage.csv` | `reproduce_sensing.py` | Fig. 4(c)–(d) & Proposition 6 fixed-cohort comparison | Verifies identical selected cohorts across all 6 leakage levels `xi` for `scout_v2` and `scout_greedy` (5 seeds × 150 rounds = 750 repeated observations per `xi`). |
| `scout_control.pdf` | `reproduce_sensing.py` | **Current Fig. 4** (supersedes prior `figM4_dual_radar_strip.pdf`) | (a) Dual price, (b) budget sweep, (c) echo leakage, (d) power-backoff scatter (model-based sensing; 750 strict increases, median ratio `9.21`). |
| `scout_radio.pdf` | `reproduce_sensing.py` | **Current Fig. 5** (supersedes prior `figM5_phy_strip.pdf`) | (a) Transmit power (retained with OFAT), (b) interference, (c) bandwidth (no active deadline), (d) bandwidth budget violations (`4 MHz`: `25.1%` soft, `88.8%` hard, `100%` CollabSenseFed). |
