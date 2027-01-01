"""Reproduce deduplicated configuration counts and 23-distinct physical-layer sweep aggregates."""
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
    for camp in ("tccn_campaign", "tccn_phy"):
        sub = [r for r in cfg_rows if r["campaign"] == camp]
        dist = [r for r in sub if r["is_distinct_representative"] == "1"]
        feas = [r for r in dist if r["is_feasible"] == "1"]
        print(f"{camp:14s}: sweep_entries={len(sub):2d} distinct={len(dist):2d} distinct_feasible={len(feas):2d}")

    rep_phy = {r["sweep_label"] for r in cfg_rows if r["campaign"] == "tccn_phy" and r["is_distinct_representative"] == "1"}
    by_m_acc = defaultdict(list)
    by_m_mse = defaultdict(list)
    with (SUM / "physical_layer_results.csv").open() as f:
        for r in csv.DictReader(f):
            if r["sweep_label"] in rep_phy:
                by_m_acc[r["method"]].append(float(r["acc_final_mean_pct"]))
                by_m_mse[r["method"]].append(float(r["mse_mean_pooled"]))

    print("\n=== Physical-Layer Aggregate (23 distinct configs) ===")
    for m in sorted(by_m_acc):
        vals = by_m_acc[m]
        print(
            f"{m:16s} acc={statistics.mean(vals):5.2f}±{statistics.stdev(vals):4.2f}% (sample SD) "
            f"mean_mse={statistics.mean(by_m_mse[m]):.3e}"
        )


if __name__ == "__main__":
    main()
