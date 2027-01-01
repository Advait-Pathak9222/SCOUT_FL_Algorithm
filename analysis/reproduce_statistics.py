"""Reproduce deduplication counts and current 18-distinct included physical-layer aggregates.

Reads the preserved historical CSVs together with the companion inclusion manifest
(results/metadata/physical_layer_inclusion.csv) so all C_sensing_clutter= entries
(including 0.0) are excluded from the current Section VI-F aggregate.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "results" / "summaries"
META = ROOT / "results" / "metadata"


def main() -> None:
    cfg_rows = list(csv.DictReader((META / "configuration_mapping.csv").open()))
    inc_rows = list(csv.DictReader((META / "physical_layer_inclusion.csv").open()))

    camp_sub = [r for r in cfg_rows if r["campaign"] == "tccn_campaign"]
    camp_dist = [r for r in camp_sub if r["is_distinct_representative"] == "1"]
    camp_feas = [r for r in camp_dist if r["is_feasible"] == "1"]
    print(f"tccn_campaign : sweep_entries={len(camp_sub):2d} distinct={len(camp_dist):2d} distinct_feasible={len(camp_feas):2d}")

    phy_inc = [r for r in inc_rows if r["analysis_included"] == "1"]
    phy_exc = [r for r in inc_rows if r["analysis_included"] == "0"]
    phy_rep = {r["sweep_label"] for r in phy_inc if r["current_distinct_rep_18"] == "1"}
    print(
        f"tccn_phy      : included_entries={len(phy_inc):2d} distinct_included={len(phy_rep):2d} "
        f"(excluded_clutter_entries={len(phy_exc)}; historical CSV retains all {len(inc_rows)} entries)"
    )

    by_m_acc = defaultdict(list)
    by_m_mse = defaultdict(list)
    with (SUM / "physical_layer_results.csv").open() as f:
        for r in csv.DictReader(f):
            if r["sweep_label"] in phy_rep:
                by_m_acc[r["method"]].append(float(r["acc_final_mean_pct"]))
                by_m_mse[r["method"]].append(float(r["mse_mean_pooled"]))

    print("\n=== Section VI-F Physical-Layer Aggregate (18 distinct included configs; excl. C_sensing_clutter=*) ===")
    for m in sorted(by_m_acc):
        vals = by_m_acc[m]
        print(
            f"{m:16s} n={len(vals):2d} acc={statistics.mean(vals):5.2f}±{statistics.stdev(vals):4.2f}% (sample SD) "
            f"mean_mse={statistics.mean(by_m_mse[m]):.6f}"
        )


if __name__ == "__main__":
    main()
