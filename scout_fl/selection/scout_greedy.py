"""SCOUT-FL selector: greedy maximization of the (composite) utility under a
cardinality budget, with optional hard-constraint feasibility (v1) OR soft
primal-dual penalties (v2).

* Unconstrained        -> lazy-greedy (CELF), (1 - 1/e) guarantee.
* feasible(S, k)        -> v1 hard-gate constraint-integrated greedy (+ relax-and-log).
* penalty_fn(S, k)      -> v2 soft primal-dual penalty: score = marginal - penalty
                           (no hard exclusion; fixes the v1 CRB-inversion bug).

``utility`` (SensingUtility or composite TotalUtility) only needs the incremental
API: init_state / add / marginal_gain.
"""
from __future__ import annotations

import math
import time
from typing import Callable

from scout_fl.selection.base import Selector, SelectionResult
from scout_fl.selection.lazy_greedy import lazy_greedy


def _safe_score(x) -> float:
    """Convert a marginal score to a sortable float; non-finite scores are worst."""
    try:
        score = float(x)
    except (TypeError, ValueError):
        return float("-inf")
    return score if math.isfinite(score) else float("-inf")


def naive_greedy(utility, num_clients: int, budget: int, candidates=None):
    """Plain greedy (re-evaluates every candidate each step)."""
    remaining = set(range(num_clients)) if candidates is None else set(candidates)
    state = utility.init_state()
    selected, evals = [], 0
    while remaining and len(selected) < budget:
        best_k, best_gain = None, float("-inf")
        for k in remaining:
            gain = _safe_score(utility.marginal_gain(state, k))
            evals += 1
            if gain > best_gain:
                best_k, best_gain = k, gain
        if best_k is None:
            best_k = min(remaining)
        selected.append(best_k)
        state = utility.add(state, best_k)
        remaining.discard(best_k)
    return selected, state, evals


def constrained_greedy(utility, num_clients: int, budget: int,
                       feasible: Callable[[list, int], bool] | None = None,
                       relax: bool = True, candidates=None):
    """v1 hard-gate greedy; returns (selected, state, evals, relaxed)."""
    remaining = set(range(num_clients)) if candidates is None else set(candidates)
    state = utility.init_state()
    selected, evals, relaxed = [], 0, 0
    while remaining and len(selected) < budget:
        feas = [k for k in remaining if (feasible is None or feasible(selected, k))]
        if feas:
            pool = feas
        elif relax:
            pool, relaxed = list(remaining), relaxed + 1
        else:
            break
        best_k, best_gain = None, float("-inf")
        for k in pool:
            gain = _safe_score(utility.marginal_gain(state, k))
            evals += 1
            if gain > best_gain:
                best_k, best_gain = k, gain
        if best_k is None:
            best_k = min(pool)
        selected.append(best_k)
        state = utility.add(state, best_k)
        remaining.discard(best_k)
    return selected, state, evals, relaxed


def penalized_greedy(utility, num_clients: int, budget: int,
                     penalty_fn: Callable[[list, int], float], candidates=None):
    """v2 soft primal-dual greedy: maximize (marginal_gain - penalty_fn(S, k))."""
    remaining = set(range(num_clients)) if candidates is None else set(candidates)
    state = utility.init_state()
    selected, evals = [], 0
    while remaining and len(selected) < budget:
        best_k, best_score = None, float("-inf")
        for k in remaining:
            gain = _safe_score(utility.marginal_gain(state, k))
            penalty = _safe_score(penalty_fn(selected, k))
            score = float("-inf") if not math.isfinite(gain + penalty) else gain - penalty
            evals += 1
            if score > best_score:
                best_k, best_score = k, score
        if best_k is None:
            best_k = min(remaining)
        selected.append(best_k)
        state = utility.add(state, best_k)
        remaining.discard(best_k)
    return selected, state, evals


def deep_fade_reselect(utility, selected: list[int], num_clients: int, *,
                       mse_fn: Callable[[list[int]], float],
                       mse_eps: float,
                       bottleneck_fn: Callable[[list[int]], int],
                       max_swaps: int = 2) -> tuple[list[int], int]:
    """Practical safeguard for min-coupled AirComp MSE under deep fading.

    Because MSE(S) is dominated by the weakest active link, a single deep-faded
    client can push an otherwise strong set over budget. If ``mse_fn(selected) > mse_eps``,
    this iteratively replaces the bottleneck client (returned by ``bottleneck_fn``)
    with the highest-utility unselected client that either restores feasibility
    or strictly reduces the aggregation MSE. Returns (new_selected, num_swaps).
    """
    sel = list(selected)
    swaps = 0
    for _ in range(max(int(max_swaps), 0)):
        cur_mse = float(mse_fn(sel))
        if cur_mse <= float(mse_eps) or not sel:
            break
        worst = int(bottleneck_fn(sel))
        if worst not in sel:
            break
        base = [k for k in sel if k != worst]
        remaining = [k for k in range(num_clients) if k not in sel]
        feas_cands, imp_cands = [], []
        for k in remaining:
            cand = base + [k]
            m_cand = float(mse_fn(cand))
            if m_cand <= float(mse_eps):
                feas_cands.append((utility.value(cand), k))
            elif m_cand < cur_mse:
                imp_cands.append((-m_cand, utility.value(cand), k))
        if feas_cands:
            _, best_k = max(feas_cands, key=lambda x: x[0])
        elif imp_cands:
            # Prefer larger MSE reduction first, breaking ties by utility.
            _, _, best_k = max(imp_cands, key=lambda x: (x[0], x[1]))
        else:
            break
        sel = base + [best_k]
        swaps += 1
    return sorted(int(k) for k in sel), swaps


class ScoutGreedy(Selector):
    name = "scout_greedy"

    def __init__(self, use_lazy: bool = True) -> None:
        self.use_lazy = use_lazy

    def select(self, utility, num_clients: int, budget: int,
               feasible: Callable[[list, int], bool] | None = None,
               penalty_fn: Callable[[list, int], float] | None = None,
               safeguard_set: list[int] | None = None,
               penalized_obj_fn: Callable[[list[int]], float] | None = None,
               candidates=None, **_) -> SelectionResult:
        start = time.perf_counter()
        relaxed = 0
        safeguard_used = False
        if penalty_fn is not None:                       # v2 soft primal-dual
            sel, _, evals = penalized_greedy(utility, num_clients, budget, penalty_fn, candidates)
            if safeguard_set is not None and penalized_obj_fn is not None:
                cand = [int(k) for k in safeguard_set]
                if (len(cand) == len(sel)
                        and _safe_score(penalized_obj_fn(cand)) > _safe_score(penalized_obj_fn(sel))):
                    sel = cand
                    safeguard_used = True
        elif feasible is not None:                       # v1 hard gate
            sel, _, evals, relaxed = constrained_greedy(
                utility, num_clients, budget, feasible=feasible, candidates=candidates)
        elif self.use_lazy:
            sel, _, evals = lazy_greedy(utility, num_clients, budget, candidates)
        else:
            sel, _, evals = naive_greedy(utility, num_clients, budget, candidates)
        return SelectionResult(
            selected=sorted(int(k) for k in sel),
            select_time=time.perf_counter() - start,
            info={"marginal_evals": evals,
                  "lazy": self.use_lazy and feasible is None and penalty_fn is None,
                  "relaxed_steps": relaxed,
                  "safeguard_used": int(safeguard_used)},
        )
