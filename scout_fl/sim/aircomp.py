"""AirComp / over-the-air aggregation distortion (channel-inversion model).

Computing the (optionally sample-weighted) average of selected clients' model
updates over the shared multiple-access channel via channel-inversion precoding:

    b_{k,t} = rho_t * p_{k,t} / h_{k,t},   sum_{k in S} p_{k,t} = 1,

subject to the per-client power budget E[|b_{k,t} dw_{k,t}|^2] <= P_k^max.
The optimal common denoising factor is set by the weakest weighted link:

    rho*(S)^2 = min_{k in S}  (P_k^max * g_k) / (p_k^2 * pi_k),

giving the noise-limited aggregation MSE

    MSE(S) = (sigma2 + I) / rho*(S)^2
           = (sigma2 + I) * max_{k in S}  (p_k^2 * pi_k) / (P_k^max * g_k).

For uniform weights p_k = 1 / |S|, this reduces identically to
``(sigma2 + I) / (|S|^2 * min_{k in S} g_k * P_k^max / pi_k)``.

Moreover, under aligned channel inversion, non-bottleneck clients MUST back off
their transmit power to ``P_k^tx(S) = rho*(S)^2 * p_k^2 * pi_k / g_k <= P_k^max``.
``precoder_tx_power_factors`` returns ``P_k^tx(S) / P_k^max in (0, 1]`` so the
sensing echo SNR can be explicitly coupled to the AirComp precoder.
"""
from __future__ import annotations

import numpy as np


def _resolve_params(channel_gains, selected, power, update_power, weights):
    idx = list(selected)
    g = np.asarray(channel_gains, dtype=float)[idx]
    P = np.asarray(power, dtype=float)
    P = P[idx] if P.ndim else np.full(len(idx), float(P), dtype=float)
    pi = np.asarray(update_power, dtype=float)
    pi = pi[idx] if pi.ndim else np.full(len(idx), float(pi), dtype=float)
    pi = np.maximum(pi, 1e-300)
    if weights is None:
        p = np.full(len(idx), 1.0 / len(idx), dtype=float)
    else:
        w = np.asarray(weights, dtype=float)[idx]
        w = np.maximum(w, 0.0)
        wsum = float(w.sum())
        p = (w / wsum) if wsum > 0.0 else np.full(len(idx), 1.0 / len(idx), dtype=float)
    return idx, g, P, pi, p


def aggregation_mse(channel_gains, selected, *, power: float = 1.0,
                    sigma2: float = 1.0, interference: float = 0.0,
                    update_power: float = 1.0, weights=None) -> float:
    """Channel-inversion AirComp aggregation MSE for a selected set.

    ``power`` is the per-client transmit budget P_k^max (scalar or length-N array).
    ``update_power`` is the per-entry power pi_k of the model update (scalar or array).
    ``weights`` is an optional length-N array of positive aggregation weights (e.g.,
    local dataset sizes ``|D_k|``), normalized over ``selected`` so ``sum p_k = 1``;
    ``None`` corresponds to uniform weights ``p_k = 1 / |S|``.
    ``interference`` is the aggregate co-channel power I, folded into ``sigma2 + I``.
    """
    idx = list(selected)
    if not idx:
        return float("inf")
    _, g, P, pi, p = _resolve_params(channel_gains, idx, power, update_power, weights)
    # Guard only positive-weight clients (a zero-weight client contributes nothing).
    active = p > 0.0
    if not np.any(active):
        return float("inf")
    # rho*^2 = min_{k: p_k > 0} (P_k * g_k) / (p_k^2 * pi_k)
    denom = (p[active] ** 2) * pi[active]
    rho2 = float(np.min((P[active] * g[active]) / denom))
    sigma2_eff = float(sigma2) + float(interference)
    # Guard the *degenerate* case only (no link => infinite aggregation error).
    if not np.isfinite(rho2) or rho2 <= 0.0:
        return float("inf")
    return float(sigma2_eff / rho2)


def aircomp_eta(channel_gains, selected, power: float = 1.0,
                update_power: float = 1.0, weights=None) -> float:
    """Receive scaling ``rho*^2 = min_k (g_k * P_k) / (p_k^2 * pi_k)`` (or old ``g_k P_k / pi`` if uniform, scaled by ``|S|^2``).

    For backward compatibility, when ``weights is None`` this returns
    ``min_k g_k P_k / pi_k = rho*^2 / |S|^2``. When ``weights`` is provided,
    this returns ``rho*^2`` directly.
    """
    idx = list(selected)
    if not idx:
        return 0.0
    _, g, P, pi, p = _resolve_params(channel_gains, idx, power, update_power, weights)
    if weights is None:
        return float(np.min(g * P / pi))
    active = p > 0.0
    if not np.any(active):
        return 0.0
    return float(np.min((g[active] * P[active]) / ((p[active] ** 2) * pi[active])))


def precoder_tx_power_factors(channel_gains, selected, *, power: float = 1.0,
                              update_power: float = 1.0, weights=None) -> np.ndarray:
    """Fraction of ``P_k^max`` actually transmitted by each client in ``selected``.

    Under channel-inversion alignment ``h_k b_k = rho* p_k``, the bottleneck client
    transmits at full power (factor 1.0), while every stronger client backs off to
    ``alpha_k = P_k^tx(S) / P_k^max = rho*(S)^2 p_k^2 pi_k / (P_k^max g_k) <= 1``.
    Returns a length-``|selected|`` array aligned with ``selected``.
    """
    idx = list(selected)
    if not idx:
        return np.zeros(0, dtype=float)
    _, g, P, pi, p = _resolve_params(channel_gains, idx, power, update_power, weights)
    active = p > 0.0
    if not np.any(active):
        return np.zeros(len(idx), dtype=float)
    ratios = (P[active] * g[active]) / ((p[active] ** 2) * pi[active])
    rho2 = float(np.min(ratios))
    if not np.isfinite(rho2) or rho2 <= 0.0:
        return np.zeros(len(idx), dtype=float)
    alpha = np.zeros(len(idx), dtype=float)
    valid = (P > 0.0) & (g > 0.0)
    alpha[valid] = np.clip(rho2 * (p[valid] ** 2) * pi[valid] / (P[valid] * g[valid]), 0.0, 1.0)
    return alpha


def min_gain_for_mse(mse_eps: float, budget: int, power: float = 1.0,
                     sigma2: float = 1.0, interference: float = 0.0,
                     update_power: float = 1.0) -> float:
    """Min channel gain a client needs so a full-budget uniform-weight set meets ``MSE <= eps``.

    From ``(sigma2 + I) * pi / (budget^2 * P * g_min) <= eps``.
    """
    P = float(np.min(power)) if np.ndim(power) else float(power)
    num = (float(sigma2) + float(interference)) * max(float(update_power), 1e-300)
    return float(num / (max(int(budget), 1) ** 2 * P * max(mse_eps, 1e-300)))


def min_mse_feasible_set(channel_gains, budget: int, *, power: float = 1.0,
                         weights=None, update_power: float = 1.0) -> list[int]:
    """Return the size-``budget`` subset minimizing aggregation MSE (safeguard set S^circ).

    For uniform weights this selects the ``budget`` clients with largest
    ``g_k * P_k / pi_k``. For heterogeneous weights ``q_k``, it ranks by the
    weighted link quality ``g_k * P_k / (q_k^2 * pi_k)``, which is exact for a
    fixed weight sum and near-optimal in general.
    """
    g = np.asarray(channel_gains, dtype=float)
    N = g.shape[0]
    K = min(max(int(budget), 0), N)
    if K == 0:
        return []
    P = np.asarray(power, dtype=float)
    P = P if P.ndim else np.full(N, float(P), dtype=float)
    pi = np.asarray(update_power, dtype=float)
    pi = pi if pi.ndim else np.full(N, float(pi), dtype=float)
    pi = np.maximum(pi, 1e-300)
    if weights is None:
        score = (P * g) / pi
    else:
        w = np.maximum(np.asarray(weights, dtype=float), 1e-30)
        score = (P * g) / ((w ** 2) * pi)
    top = np.argsort(-score)[:K]
    return sorted(int(k) for k in top)
