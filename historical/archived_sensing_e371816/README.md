# Archived Sensing Code (Commit `e371816`)

This directory preserves verbatim copies of the three sensing-related modules from commit `e371816` (the historical release version that accompanied the archived raw logs):

- `run_synthetic.py`
- `sensing.py`
- `fim.py`

In that archived version, `build_scenario` passed `clutter_ratio` and `si_ratio` into `sensing_snr(...)` (or `clutter_w` / `si_w` into `bistatic_physical_snr(...)`), and `run_fl_synthetic.py` subsequently passed `clutter_ratio` and `si_ratio` into `realized_sensing_crb(...)` -> `apply_echo_coupling(...)`. For nonzero clutter or self-interference, the denominator `(1 + clutter_ratio + si_ratio)` was therefore applied **twice** in the coupled CRB calculation.

For zero-clutter, zero-SI runs (including `tccn_main`, `tccn_campaign`, and the 21 non-clutter `tccn_phy` sweep entries), the factor is `1.0`, so outputs are unaffected. Every `C_sensing_clutter=` entry (including `0.0`) is excluded from the current Section VI-F analysis via `results/metadata/physical_layer_inclusion.csv`.

The maintained code in `scout_fl/experiments/run_synthetic.py` fixes this by keeping the selection reference free of clutter and self-interference so `apply_echo_coupling` applies both ratios exactly once. No replacement training runs have been generated.
