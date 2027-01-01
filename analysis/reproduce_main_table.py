"""Reproduce Table II (nominal 14-method comparison) and Table V (JL probing) from saved CSV summaries."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "results" / "summaries"


def main() -> None:
    print("=== Table II: Nominal Operating Point (CIFAR-10, P_max=-15 dBm, eps=1e-3, 5 seeds) ===")
    print(f"{'Method':16s} {'Acc (sample SD)':>16s} {'Peak':>6s} {'CRB_fin':>8s} {'CRB_c (m/f)':>13s} {'r_med':>6s} {'Viol%':>6s} {'Ov.':>6s} {'Uniq':>5s} {'Sel ms':>7s}")
    with (SUM / "nominal_results.csv").open() as f:
        for r in csv.DictReader(f):
            acc = f"{float(r['acc_final_mean_pct']):.2f}±{float(r['acc_final_sd_sample_pct']):.2f}"
            cc = f"{float(r['crb_coup_med_pooled']):.3f}/{float(r['crb_coup_fin_mean']):.3f}"
            print(
                f"{r['method']:16s} {acc:>16s} {float(r['acc_peak_mean_pct']):6.2f} "
                f"{float(r['crb_fin_mean']):8.4f} {cc:>13s} {float(r['r_med_pooled']):6.2f} "
                f"{float(r['viol_pct']):6.1f} {float(r['jaccard_comm_only']):6.3f} "
                f"{float(r['uniq_clients_mean']):5.1f} {float(r['sel_ms_mean']):7.1f}"
            )

    print("\n=== Table V (lower block): Gradient Probing Overhead (KiB = 1024 B) ===")
    rows = list(csv.DictReader((SUM / "probing_results.csv").open()))
    full_b = float(rows[0]["probe_bytes_per_round"])
    sk10_b = float(rows[-1]["probe_bytes_per_round"])
    for r in rows:
        print(
            f"{r['config']:24s} acc={float(r['acc_final_mean_pct']):5.2f}% "
            f"crb={float(r['crb_fin_mean']):.4f} crb_c={float(r['crb_coup_fin_mean']):.3f} "
            f"viol={float(r['viol_pct']):4.1f}% payload={float(r['probe_kib_per_round']):8.2f} KiB "
            f"airtime={float(r['probe_airtime_ms']):8.2f} ms compute={float(r['probe_compute_ms']):5.2f} ms"
        )
    print(f"Exact unrounded payload ratio (full / sketch128_every10): {full_b / sk10_b:.2f}x")


if __name__ == "__main__":
    main()
