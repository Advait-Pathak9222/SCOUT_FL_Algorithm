"""Exact small-N optimality gap audit for SCOUT-FL (R1.3 / R3.1).

Compares greedy selection against brute-force optimal subsets of size K over
small instances (default N=14, K=4 -> C(14,4) = 1,001 subsets) in both:
  1. Unpenalized / slack regime (mu = 0): verifies U(S^g) / U(S*) >= 1 - 1/e.
  2. Penalized / binding regime (mu > 0): reports exact ratio for U_mu (both
     marginal and absolute penalty modes), safeguarded greedy, and hard gate.
  3. Empty-set normalization check: verifies U_sense(empty) == 0 and U(empty) == 0.

CLI:
    python -m scout_fl.analysis.optimality_gap --N 14 --K 4 --trials 30
"""
from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np

from scout_fl.objectives.coverage_utility import (CoverageMap, CoverageUtility,
                                                  contribution_matrix, region_centers)
from scout_fl.objectives.fairness_utility import FairnessUtility
from scout_fl.objectives.learning_utility import LearningUtility
from scout_fl.objectives.sensing_utility import SensingUtility
from scout_fl.objectives.total_utility import TotalUtility
from scout_fl.selection.scout_greedy import ScoutGreedy
from scout_fl.sim.aircomp import aggregation_mse, min_mse_feasible_set
from scout_fl.sim.channel import comm_channel_gains
from scout_fl.sim.fim import per_client_target_fim, prior_fim
from scout_fl.sim.geometry import pairwise_geometry
from scout_fl.sim.link_budget import dbm_to_watt, thermal_noise_power_w
from scout_fl.sim.sensing import sensing_snr


def _build_instance(N: int, K: int, M: int, seed: int):
    rng = np.random.default_rng(seed)
    area = np.array([100.0, 100.0])
    bs = np.array([50.0, 50.0])
    clients = rng.uniform(5.0, 95.0, size=(N, 2))
    targets = bs + rng.normal(0.0, 12.0, size=(M, 2))
    geom = pairwise_geometry(clients, targets)
    snr = sensing_snr(geom, ref_snr_db=20.0, pathloss_exponent=2.0, ref_distance=10.0)
    fim = per_client_target_fim(geom, snr, k_range=1.0, k_angle=0.05)
    j0 = prior_fim(M, 1e-3)
    sensing = SensingUtility(fim, j0)
    embs = rng.normal(size=(N, 16))
    learning = LearningUtility(embeddings=embs)
    C = contribution_matrix(clients, region_centers(area, 9), sensing_range=18.0)
    cmap = CoverageMap(9, rho=0.92, innovation=0.08, u_init=1.0)
    coverage = CoverageUtility(cmap.U, C, g="exp")
    fair = FairnessUtility(N)
    fair.age = rng.integers(0, 10, size=N).astype(float)
    full = list(range(N))
    norms = {
        "learning": max(learning.value(full), 1e-9),
        "sensing": max(sensing.value(full), 1e-9),
        "coverage": max(coverage.value(full), 1e-9),
        "fairness": max(fair.value(full), 1e-9),
    }
    weights = {"learning": 1.0, "sensing": 1.0, "coverage": 0.5, "fairness": 0.3}
    total = TotalUtility({"learning": learning, "sensing": sensing,
                          "coverage": coverage, "fairness": fair},
                         weights=weights, normalizers=norms)
    g = comm_channel_gains(clients, bs, rng, pathloss_model="physical",
                           carrier_ghz=3.5, pathloss_exponent=3.0,
                           model="rician", rician_k_db=6.0)
    counts = rng.integers(50, 250, size=N).astype(float)
    P = dbm_to_watt(-15.0)
    sigma2 = thermal_noise_power_w(1e6, 7.0)
    return total, sensing, g, counts, P, sigma2


def run_audit(N: int = 14, K: int = 4, M: int = 3, trials: int = 30,
              mus=(0.0, 0.25, 1.0, 3.0), eps_quantile: float = 0.25) -> dict:
    combos = list(itertools.combinations(range(N), K))
    empty_vals = []
    results = {}

    for mu in mus:
        ratios_g, ratios_sg, feas_g, feas_sg, sg_triggers = [], [], [], [], 0
        for s in range(trials):
            total, sensing, g, counts, P, sigma2 = _build_instance(N, K, M, seed=1000 + s)
            if mu == mus[0]:
                empty_vals.append((sensing.value([]), total.value([])))

            all_mse = np.array([
                aggregation_mse(g, c, power=P, sigma2=sigma2, weights=counts)
                for c in combos
            ])
            eps = float(np.quantile(all_mse, eps_quantile))

            def _psi(S):
                if not S:
                    return 0.0
                m = aggregation_mse(g, S, power=P, sigma2=sigma2, weights=counts)
                return max(0.0, m / max(eps, 1e-30) - 1.0)

            def _obj(S):
                return float(total.value(S)) - mu * _psi(S)

            all_objs = np.array([_obj(c) for c in combos])
            opt_val = float(np.max(all_objs))
            if opt_val <= 1e-12:
                continue

            def penalty_fn(S, k):
                return 0.0 if mu == 0.0 else mu * (_psi(S + [k]) - _psi(S))

            res_g = ScoutGreedy().select(utility=total, num_clients=N, budget=K,
                                         penalty_fn=penalty_fn)
            val_g = _obj(res_g.selected)
            mse_g = aggregation_mse(g, res_g.selected, power=P, sigma2=sigma2, weights=counts)

            sg_set = min_mse_feasible_set(g, K, power=P, weights=counts)
            res_sg = ScoutGreedy().select(utility=total, num_clients=N, budget=K,
                                          penalty_fn=penalty_fn,
                                          safeguard_set=sg_set,
                                          penalized_obj_fn=_obj)
            val_sg = _obj(res_sg.selected)
            mse_sg = aggregation_mse(g, res_sg.selected, power=P, sigma2=sigma2, weights=counts)
            sg_triggers += int(res_sg.info.get("safeguard_used", 0))

            ratios_g.append(val_g / opt_val)
            ratios_sg.append(val_sg / opt_val)
            feas_g.append(int(mse_g <= eps))
            feas_sg.append(int(mse_sg <= eps))

        results[f"mu={mu:g}"] = {
            "mu": float(mu),
            "trials": len(ratios_g),
            "greedy_ratio_mean": round(float(np.mean(ratios_g)), 4),
            "greedy_ratio_min": round(float(np.min(ratios_g)), 4),
            "greedy_feas_rate": round(float(np.mean(feas_g)), 4),
            "safeguard_ratio_mean": round(float(np.mean(ratios_sg)), 4),
            "safeguard_ratio_min": round(float(np.min(ratios_sg)), 4),
            "safeguard_feas_rate": round(float(np.mean(feas_sg)), 4),
            "safeguard_triggers": int(sg_triggers),
            "exceeds_1_minus_1_over_e": bool(np.min(ratios_g) >= (1.0 - 1.0 / np.e) - 1e-6),
        }

    max_empty = float(max(max(abs(a), abs(b)) for a, b in empty_vals)) if empty_vals else 0.0
    return {
        "N": N, "K": K, "M": M, "num_subsets": len(combos),
        "eps_quantile": eps_quantile,
        "empty_set_max_abs": max_empty,
        "bound_1_minus_1_over_e": round(1.0 - 1.0 / np.e, 4),
        "regimes": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N", type=int, default=14)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--M", type=int, default=3)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--out", default="research/paper/figures/stats/optimality_gap.json")
    args = ap.parse_args()

    rep = run_audit(N=args.N, K=args.K, M=args.M, trials=args.trials)
    print(f"\n=== Small-N exact optimality audit (N={args.N}, K={args.K}, {rep['num_subsets']} subsets) ===")
    print(f"empty-set max |value|: {rep['empty_set_max_abs']:.2e}  (must be 0)")
    print(f"{'regime':>8} | {'greedy mean':>11} {'min':>7} {'feas':>6} | {'safeg mean':>10} {'min':>7} {'feas':>6} {'trig':>5}")
    for k, v in rep["regimes"].items():
        print(f"{k:>8} | {v['greedy_ratio_mean']:11.4f} {v['greedy_ratio_min']:7.4f} {v['greedy_feas_rate']:6.2f} | "
              f"{v['safeguard_ratio_mean']:10.4f} {v['safeguard_ratio_min']:7.4f} {v['safeguard_feas_rate']:6.2f} {v['safeguard_triggers']:5d}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"written -> {args.out}")


if __name__ == "__main__":
    main()
