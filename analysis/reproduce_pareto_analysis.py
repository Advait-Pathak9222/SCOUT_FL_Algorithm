"""Reproduce Table III Pareto shares and paired comparisons (n=16 distinct vs n=22 campaign-weighted)."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "results" / "summaries"


def main() -> None:
    print("=== Pareto-Optimal Shares (Uncoupled -> Coupled Final CRB) ===")
    with (SUM / "pareto_results.csv").open() as f:
        for r in csv.DictReader(f):
            print(
                f"{r['cohort']:22s} {r['method']:16s} "
                f"{int(r['unc_count']):2d}/{r['n_configs']} ({float(r['unc_pct']):5.1f}%) -> "
                f"{int(r['coup_fin_count']):2d}/{r['n_configs']} ({float(r['coup_fin_pct']):5.1f}%)"
            )

    print("\n=== Paired Differences (SCOUT-FL minus rival; descriptive Wilcoxon + Holm) ===")
    with (SUM / "statistical_comparisons.csv").open() as f:
        for r in csv.DictReader(f):
            print(
                f"{r['cohort']:22s} {r['rival']:16s} dAcc={float(r['dacc_mean']):+6.2f} "
                f"(med {float(r['dacc_med']):+6.2f}) p={float(r['dacc_p_wilcoxon']):.4g} "
                f"holm={float(r['dacc_p_holm']):.4g} W/T/L={r['wtl_acc']} "
                f"LOCO=[{float(r['loco_dacc_min']):+.2f},{float(r['loco_dacc_max']):+.2f}] "
                f"dCRB_c={float(r['dcrb_fin_mean']):+6.3f} dViol={float(r['dviol_mean']):+6.1f}"
            )


if __name__ == "__main__":
    main()
