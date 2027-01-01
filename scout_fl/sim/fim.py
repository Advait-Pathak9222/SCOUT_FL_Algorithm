"""Per-client, per-target Fisher Information Matrix (FIM) for 2-D localization.

Model rationale (this is the crux of SCOUT-FL's "high-SNR != high-value" claim)
------------------------------------------------------------------------------
Each client, observing a target, contributes information about the target's 2-D
position (x, y). A range (time-of-flight) measurement informs the *radial*
direction ``u`` (client->target); an angle (DoA) measurement informs the
*tangential* direction ``v``, with cross-range error growing like range^2.
Modeling the per-client position FIM in a common (x, y) frame:

    J_{k,m} = a_r * u u^T  +  a_a * v v^T,        (2x2, PSD)
    a_r = gamma_{k,m} * k_range                   (radial / range information)
    a_a = gamma_{k,m} * k_angle / range^2         (tangential / cross-range info)

with gamma the linear sensing SNR. Because J is anisotropic and oriented by the
viewing geometry, two clients at the *same* bearing pile information onto the
same axis (diminishing returns), while a client at a *complementary* bearing
fills the weak axis — so angular diversity, not raw SNR, drives the accumulated
information ``J_m(S) = J_0 + sum_{k in S} J_{k,m}`` and the resulting CRB.

The construction (sum of positively-weighted outer products) is PSD by design.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def db_to_linear(db: Any) -> np.ndarray:
    """Convert dB (e.g. SNR) to linear scale."""
    return 10.0 ** (np.asarray(db, dtype=float) / 10.0)


def per_client_target_fim(geom: dict[str, Any], snr_linear: np.ndarray,
                          k_range: float, k_angle: float) -> np.ndarray:
    """Build the (K, M, 2, 2) stack of per-client per-target position FIMs.

    Parameters
    ----------
    geom : output of :func:`scout_fl.sim.geometry.pairwise_geometry`
    snr_linear : (K,) or (K, M) linear sensing SNR (gamma)
    k_range : radial (range) information coefficient (proportional to bandwidth^2)
    k_angle : tangential (angle/cross-range) information coefficient
    """
    u = geom["u"]                       # (K, M, 2)
    v = geom["v"]                       # (K, M, 2)
    rng = geom["range"]                 # (K, M)

    snr = np.asarray(snr_linear, dtype=float)
    if snr.ndim == 1:
        snr = snr[:, None]              # (K, 1) -> broadcast over M
    a_r = snr * float(k_range)                                  # (K, M)
    a_a = snr * float(k_angle) / np.clip(rng, 1e-9, None) ** 2  # (K, M)

    uuT = u[..., :, None] * u[..., None, :]    # (K, M, 2, 2)
    vvT = v[..., :, None] * v[..., None, :]    # (K, M, 2, 2)
    fim = a_r[..., None, None] * uuT + a_a[..., None, None] * vvT
    return fim                                  # (K, M, 2, 2), PSD


def prior_fim(num_targets: int, prior: float, dim: int = 2) -> np.ndarray:
    """Prior/regularization FIM ``J_0 = prior * I`` per target -> (M, dim, dim).

    A small positive prior keeps every accumulated FIM strictly positive
    definite, so log-det and matrix inverses are numerically stable even before
    any client is selected.
    """
    eye = np.eye(dim)
    return float(prior) * np.broadcast_to(eye, (num_targets, dim, dim)).copy()


def realized_sensing_crb(geom: dict[str, Any], base_snr: np.ndarray, selected,
                         k_range: float, k_angle: float, prior: np.ndarray,
                         target_weights: np.ndarray | None = None, *,
                         tx_power_factors: np.ndarray | None = None,
                         echo_leakage: float = 0.0,
                         clutter_ratio: float = 0.0,
                         si_ratio: float = 0.0) -> tuple[float, float]:
    """Compute realized (weighted_crb, weighted_logdet_gain) for ``selected``.

    Expects ``base_snr`` to be the clutter- and SI-free full-power reference SNR;
    unlike the idealized additive full-power FIM cache, this applies once:
      * AirComp precoder transmit-power backoff (``tx_power_factors``),
      * imperfect echo separation / cross-client interference (``echo_leakage``),
      * clutter and residual self-interference (``clutter_ratio``, ``si_ratio``).
    When all optional arguments are at their defaults, the result matches
    ``SensingUtility`` identically.
    """
    from scout_fl.sim.crb import crb_trace, logdet_spd
    from scout_fl.sim.sensing import apply_echo_coupling

    idx = list(selected)
    M = int(prior.shape[0])
    w = np.ones(M, dtype=float) if target_weights is None else np.asarray(target_weights, dtype=float)
    acc = np.array(prior, dtype=float, copy=True)
    if idx:
        sinr_sel = apply_echo_coupling(
            base_snr, idx, tx_power_factors=tx_power_factors,
            echo_leakage=echo_leakage, clutter_ratio=clutter_ratio, si_ratio=si_ratio)
        sub_geom = {
            "u": geom["u"][idx],
            "v": geom["v"][idx],
            "range": geom["range"][idx],
        }
        fim_sel = per_client_target_fim(sub_geom, sinr_sel, k_range, k_angle)
        acc = acc + fim_sel.sum(axis=0)
    crb_val = float((w * crb_trace(acc)).sum())
    logdet_val = float((w * (logdet_spd(acc) - logdet_spd(prior))).sum())
    return crb_val, logdet_val
