"""Sensing SNR models: calibrated reference-SNR and physical bistatic radar.

Two base models are supported:

1. Calibrated reference-SNR distance-decay model (default):
       SNR_lin = 10^(ref_snr_db/10) * RCS * (ref_distance / range)^pathloss_exponent
   When ``tx_power_dbm`` and ``ref_tx_power_dbm`` are both given, the echo SNR
   shifts by their dB difference so a transmit-power sweep moves both sensing
   and communication.

2. Physical bistatic radar equation (``bistatic_physical_snr``):
       SNR_{k,m} = P_k * G_t * G_r * lambda_c^2 * RCS_m * G_proc
                   / ((4*pi)^3 * r_{k,m}^2 * r_{m,BS}^2 * (sigma2 + I_clutter + I_SI))

On top of either clutter-/SI-free full-power reference model, ``apply_echo_coupling``
applies the AirComp--ISAC couplings exactly once in the coupled SINR denominator:
  * AirComp precoder power backoff: non-bottleneck clients transmit at
    ``P_k^tx(S) = alpha_k(S) * P_k^max <= P_k^max`` to stay aligned.
  * Imperfect echo separation across concurrent clients: residual
    cross-correlation / SIC leakage ``xi * sum_{j in S \\ {k}} SNR_eff_{j,m}``.
  * Clutter and residual full-duplex self-interference ratios relative to thermal noise.
Keep ``clutter_ratio=0, si_ratio=0`` (and ``clutter_w=0, si_w=0``) when building
a reference SNR passed to ``apply_echo_coupling`` / ``realized_sensing_crb``.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from scout_fl.sim.link_budget import SPEED_OF_LIGHT


def sensing_snr(geom: dict[str, Any], ref_snr_db: float, pathloss_exponent: float,
                rcs: Any = 1.0, ref_distance: float = 1.0,
                tx_power_dbm: float | None = None,
                ref_tx_power_dbm: float | None = None,
                clutter_ratio: float = 0.0,
                si_ratio: float = 0.0) -> np.ndarray:
    """Return the (K, M) linear sensing SNR stack (single-client, full P_max).

    The echo that carries the sensing information is the same transmission that
    carries the model update, so the echo power is proportional to the transmit
    power. Passing ``tx_power_dbm`` together with the ``ref_tx_power_dbm`` at
    which ``ref_snr_db`` was calibrated shifts the whole sensing SNR by their
    difference in dB. ``clutter_ratio`` and ``si_ratio`` represent clutter and
    residual self-interference power normalized to thermal noise ``sigma^2``.
    """
    rng = np.clip(geom["range"], ref_distance, None)            # (K, M)
    ref_snr_db = float(ref_snr_db)
    if tx_power_dbm is not None and ref_tx_power_dbm is not None:
        ref_snr_db += float(tx_power_dbm) - float(ref_tx_power_dbm)
    snr0 = 10.0 ** (ref_snr_db / 10.0)
    rcs = np.asarray(rcs, dtype=float)                          # scalar or (M,)
    decay = (float(ref_distance) / rng) ** float(pathloss_exponent)
    denom = 1.0 + max(float(clutter_ratio), 0.0) + max(float(si_ratio), 0.0)
    return (snr0 * rcs * decay) / denom                         # (K, M) linear


def bistatic_physical_snr(geom: dict[str, Any], targets: np.ndarray, bs: np.ndarray,
                          *, tx_power_w: float | np.ndarray, sigma2_w: float,
                          carrier_ghz: float = 3.5, rcs: Any = 1.0,
                          tx_gain_dbi: float = 0.0, rx_gain_dbi: float = 10.0,
                          proc_gain_db: float = 15.0,
                          clutter_w: float = 0.0, si_w: float = 0.0,
                          min_dist_m: float = 1.0) -> np.ndarray:
    """Two-way bistatic radar equation SNR stack -> (K, M) linear.

    ``r_{k,m}`` is client->target range (from ``geom['range']``) and
    ``r_{m,BS}`` is target->BS range. ``proc_gain_db`` captures coherent matched-
    filter gain over the sensing preamble/frame symbols.
    """
    r_km = np.clip(geom["range"], min_dist_m, None)             # (K, M)
    r_mbs = np.clip(np.linalg.norm(np.asarray(targets, float) - np.asarray(bs, float), axis=1),
                    min_dist_m, None)                           # (M,)
    lam = SPEED_OF_LIGHT / (float(carrier_ghz) * 1e9)
    gt = 10.0 ** (float(tx_gain_dbi) / 10.0)
    gr = 10.0 ** (float(rx_gain_dbi) / 10.0)
    gp = 10.0 ** (float(proc_gain_db) / 10.0)
    P = np.asarray(tx_power_w, dtype=float)
    if P.ndim == 1:
        P = P[:, None]
    rcs_arr = np.asarray(rcs, dtype=float)
    num = P * gt * gr * (lam ** 2) * rcs_arr * gp
    denom_geo = ((4.0 * np.pi) ** 3) * (r_km ** 2) * (r_mbs[None, :] ** 2)
    noise_eff = float(sigma2_w) + max(float(clutter_w), 0.0) + max(float(si_w), 0.0)
    return num / (denom_geo * max(noise_eff, 1e-300))


def apply_echo_coupling(base_snr_km: np.ndarray, selected, *,
                        tx_power_factors: np.ndarray | None = None,
                        echo_leakage: float = 0.0,
                        clutter_ratio: float = 0.0,
                        si_ratio: float = 0.0) -> np.ndarray:
    """Realized echo SINR for each client in ``selected`` -> (|selected|, M).

    When ``tx_power_factors`` is provided (from
    :func:`scout_fl.sim.aircomp.precoder_tx_power_factors`), row ``i`` is scaled
    by client ``selected[i]``'s actual AirComp transmit-power fraction
    ``P_k^tx(S) / P_k^max <= 1``.

    When ``echo_leakage > 0`` (quasi-orthogonal preambles / imperfect SIC),
    other concurrent clients' echoes leak into client ``k``'s range-angle
    estimate with cross-correlation factor ``xi = echo_leakage``:

        SINR_{k,m}(S) = SNR_eff_{k,m} / (1 + c + s + xi * sum_{j in S\\{k}} SNR_eff_{j,m}).

    When ``echo_leakage == 0`` (orthogonal sensing preambles), echoes separate
    cleanly and the additive FIM structure holds identically.
    """
    idx = list(selected)
    base = np.asarray(base_snr_km, dtype=float)
    if not idx:
        return np.zeros((0, base.shape[1]), dtype=float)
    snr_eff = base[idx].copy()                                  # (|S|, M)
    if tx_power_factors is not None:
        alpha = np.asarray(tx_power_factors, dtype=float).reshape(-1, 1)
        snr_eff = snr_eff * alpha
    base_denom = 1.0 + max(float(clutter_ratio), 0.0) + max(float(si_ratio), 0.0)
    xi = max(float(echo_leakage), 0.0)
    if xi == 0.0 or len(idx) == 1:
        return snr_eff / base_denom
    total = snr_eff.sum(axis=0, keepdims=True)                  # (1, M)
    other = np.maximum(total - snr_eff, 0.0)                    # (|S|, M)
    return snr_eff / (base_denom + xi * other)


def bandwidth_range_scale(bandwidth_hz: float, ref_bandwidth_hz: float = 1.0e6) -> float:
    """Range FIM coefficient scale ``(B / B_ref)^2`` (delay CRB scales as ``1/B^2``)."""
    return float((float(bandwidth_hz) / max(float(ref_bandwidth_hz), 1.0)) ** 2)
