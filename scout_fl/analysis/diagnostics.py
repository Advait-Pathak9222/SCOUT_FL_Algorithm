"""End-to-end overhead and dual-loop diagnostics report (R1.4, R1.5, R1.6, R1.7, R2.2).

Extracts from the run store:
  - Per-round wall-clock breakdown: probe_time, probe_comm_latency_s, select_time,
    train_time, agg_time, round_time, round_latency_s
  - Total uplink probing communication bytes (all N clients)
  - Constraint violation frequency (%), dual mu trajectory stats (init/mean/max/final)
  - Safeguard trigger rate, deep-fade reselection swaps
  - Empirical gradient selection bias and facility-location cover radius
  - Realized coupled CRB and AirComp precoder transmit-power backoff

CLI:
    python -m scout_fl.analysis.diagnostics --tag tccn_main --runs-root runs
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def summarize_tag(runs_root: str, tag: str) -> dict:
    files = glob.glob(os.path.join(runs_root, tag, "**", "*.json"), recursive=True)
    by_method: dict[str, list[dict]] = defaultdict(list)
    for f in files:
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not d.get("complete") or not d.get("rounds"):
            continue
        m = d.get("meta", {}).get("method", "?")
        by_method[m].append(d)

    out = {}
    for m, runs in sorted(by_method.items()):
        acc_f, acc_p, crb_f, crb_c, mse_m = [], [], [], [], []
        viol_r, mu_max, mu_fin, mu_mean = [], [], [], []
        sg_r, swaps_m, bias_r, cov_r, backoff_m = [], [], [], [], []
        p_t, p_bytes, p_comm, s_t, tr_t, agg_t, rnd_lat = [], [], [], [], [], [], []
        for d in runs:
            rs = d["rounds"]
            accs = [r["test_acc"] for r in rs]
            acc_f.append(accs[-1]); acc_p.append(max(accs))
            crb_f.append(rs[-1]["crb"])
            crb_c.append(rs[-1].get("crb_coupled", rs[-1]["crb"]))
            mse_m.append(np.mean([r["agg_mse"] for r in rs]))
            viol_r.append(np.mean([r.get("infeasible_round", 0) for r in rs]))
            mus = [r.get("dual_mse", 0.0) for r in rs]
            mu_max.append(max(mus)); mu_fin.append(mus[-1]); mu_mean.append(np.mean(mus))
            sg_r.append(np.mean([r.get("safeguard_used", 0) for r in rs]))
            swaps_m.append(np.mean([r.get("reselect_swaps", 0) for r in rs]))
            bias_r.append(np.mean([r.get("grad_bias_rel", 0.0) for r in rs]))
            cov_r.append(np.mean([r.get("cover_radius", 0.0) for r in rs]))
            backoff_m.append(np.mean([r.get("mean_tx_backoff", 1.0) for r in rs]))
            p_t.append(np.mean([r.get("probe_time", 0.0) for r in rs]))
            p_bytes.append(np.mean([r.get("probe_bytes_total", 0.0) for r in rs]))
            p_comm.append(np.mean([r.get("probe_comm_latency_s", 0.0) for r in rs]))
            s_t.append(np.mean([r.get("select_time", 0.0) for r in rs]))
            tr_t.append(np.mean([r.get("train_time", 0.0) for r in rs]))
            agg_t.append(np.mean([r.get("agg_time", 0.0) for r in rs]))
            rnd_lat.append(np.mean([r.get("round_latency_s", 0.0) for r in rs]))

        out[m] = {
            "seeds": len(runs),
            "acc_final": round(float(np.mean(acc_f)) * 100, 2),
            "acc_std": round(float(np.std(acc_f)) * 100, 2),
            "acc_peak": round(float(np.mean(acc_p)) * 100, 2),
            "crb_final": round(float(np.mean(crb_f)), 5),
            "crb_coupled_final": round(float(np.mean(crb_c)), 5),
            "mse_mean": float(f"{np.mean(mse_m):.4e}"),
            "violation_rate_pct": round(float(np.mean(viol_r)) * 100, 2),
            "dual_mean": round(float(np.mean(mu_mean)), 4),
            "dual_max": round(float(np.mean(mu_max)), 4),
            "dual_final": round(float(np.mean(mu_fin)), 4),
            "safeguard_rate_pct": round(float(np.mean(sg_r)) * 100, 2),
            "reselect_swaps_mean": round(float(np.mean(swaps_m)), 3),
            "grad_bias_rel_mean": round(float(np.mean(bias_r)), 4),
            "cover_radius_mean": round(float(np.mean(cov_r)), 4),
            "tx_backoff_mean": round(float(np.mean(backoff_m)), 4),
            "probe_ms": round(float(np.mean(p_t)) * 1e3, 2),
            "probe_kb": round(float(np.mean(p_bytes)) / 1024.0, 2),
            "probe_comm_ms": round(float(np.mean(p_comm)) * 1e3, 2),
            "select_ms": round(float(np.mean(s_t)) * 1e3, 2),
            "train_ms": round(float(np.mean(tr_t)) * 1e3, 2),
            "agg_ms": round(float(np.mean(agg_t)) * 1e3, 2),
            "round_latency_ms": round(float(np.mean(rnd_lat)) * 1e3, 2),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--tag", default="tccn_main")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    res = summarize_tag(args.runs_root, args.tag)
    if not res:
        raise SystemExit(f"no complete runs found under {args.runs_root}/{args.tag}")
    print(f"\n=== Diagnostics: {args.runs_root}/{args.tag} ===")
    print(f"{'method':18s} {'acc':>6s} {'crb':>7s} {'crb_c':>7s} {'viol%':>6s} {'mu_fin':>7s} {'bias':>6s} {'p_KiB':>8s} {'p_ms':>7s} {'s_ms':>6s}")
    for m, v in res.items():
        print(f"{m:18s} {v['acc_final']:6.2f} {v['crb_final']:7.4f} {v['crb_coupled_final']:7.4f} "
              f"{v['violation_rate_pct']:6.1f} {v['dual_final']:7.3f} {v['grad_bias_rel_mean']:6.3f} "
              f"{v['probe_kb']:8.1f} {v['probe_ms']:7.1f} {v['select_ms']:6.1f}")
    out = args.out or os.path.join("research", "paper", "figures", "stats", f"diagnostics_{args.tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"written -> {out}")


if __name__ == "__main__":
    main()
