"""Reproduce MSE tail-risk diagnostics across soft, hard-gate, safeguard, and reselect policies."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "results" / "summaries"


def main() -> None:
    print("=== Nominal MSE Tail-Risk Diagnostics (750 pooled rounds, eps=1e-3) ===")
    with (SUM / "mse_diagnostics.csv").open() as f:
        for r in csv.DictReader(f):
            print(
                f"{r['variant']:20s} acc={float(r['acc_final_mean_pct']):5.2f}% "
                f"med={float(r['r_med_pooled']):.3f} mean={float(r['r_mean_pooled']):.3f} "
                f"p90={float(r['p90_r']):.2f} p99={float(r['p99_r']):.2f} max={float(r['max_r']):.2f} "
                f">1/3/10e={r['gt_1e']}/{r['gt_3e']}/{r['gt_10e']} "
                f"top1%={float(r['top_1pct_mse_share_pct']):5.1f}% "
                f"max_streak={r['streak_max']}"
            )


if __name__ == "__main__":
    main()
