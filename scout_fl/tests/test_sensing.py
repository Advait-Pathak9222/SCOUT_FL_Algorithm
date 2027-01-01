"""Unit tests: FIM/CRB correctness, submodularity, greedy, gate.

Run:  pytest scout_fl/tests -q
"""
from __future__ import annotations

import itertools

import numpy as np

from scout_fl.analysis.verify_submodularity import verify_submodular
from scout_fl.objectives.sensing_utility import SensingUtility
from scout_fl.selection.lazy_greedy import lazy_greedy
from scout_fl.selection.scout_greedy import ScoutGreedy, naive_greedy, penalized_greedy
from scout_fl.sim.crb import logdet_spd
from scout_fl.sim.fim import db_to_linear, per_client_target_fim, prior_fim
from scout_fl.sim.geometry import pairwise_geometry


def _microbench_utility():
    clients = np.array([[0.0, 0.0], [5.0, 6.0], [50.0, 40.0]])
    targets = np.array([[50.0, 0.0]])
    geom = pairwise_geometry(clients, targets)
    snr = db_to_linear([20.0, 20.0, 10.0])
    fim = per_client_target_fim(geom, snr, k_range=1.0, k_angle=0.02)
    j0 = prior_fim(1, 1e-3)
    return SensingUtility(fim, j0)


def _random_utility(seed=0, K=12, M=3):
    rng = np.random.default_rng(seed)
    clients = rng.uniform(0, 100, size=(K, 2))
    targets = rng.uniform(0, 100, size=(M, 2))
    geom = pairwise_geometry(clients, targets)
    snr = db_to_linear(rng.uniform(0, 25, size=K))
    fim = per_client_target_fim(geom, snr, k_range=1.0, k_angle=0.05)
    return SensingUtility(fim, prior_fim(M, 1e-3))


def test_fim_is_psd():
    util = _random_utility()
    eigvals = np.linalg.eigvalsh(util.J)        # (K, M, 2)
    assert np.all(eigvals > -1e-9)


def test_logdet_monotone_in_clients():
    util = _microbench_utility()
    base = util.value([0])
    more = util.value([0, 2])
    assert more >= base - 1e-12               # adding a client never reduces log-det


def test_crb_decreases_with_more_information():
    util = _microbench_utility()
    crb_one = float(util.crb([0]).sum())
    crb_two = float(util.crb([0, 2]).sum())
    assert crb_two < crb_one                  # complementary client reduces CRB


def test_microbenchmark_ordering():
    """The crux: complementary pair {1,3} beats the redundant high-SNR pair {1,2}."""
    util = _microbench_utility()
    crb_12 = float(util.crb([0, 1]).sum())    # two high-SNR, same bearing
    crb_13 = float(util.crb([0, 2]).sum())    # high-SNR + complementary medium-SNR
    crb_23 = float(util.crb([1, 2]).sum())
    assert crb_13 < crb_12
    assert crb_23 < crb_12


def test_scout_greedy_picks_complementary_pair():
    util = _microbench_utility()
    res = ScoutGreedy(use_lazy=True).select(utility=util, num_clients=util.K, budget=2)
    assert 2 in res.selected                  # must include the complementary client (idx 2)


def test_lazy_matches_naive_greedy():
    util = _random_utility(seed=1, K=15)
    lazy_sel, _, _ = lazy_greedy(util, util.K, budget=5)
    naive_sel, _, _ = naive_greedy(util, util.K, budget=5)
    assert lazy_sel == naive_sel              # CELF == plain greedy for monotone submodular


def test_greedy_respects_budget():
    util = _random_utility()
    res = ScoutGreedy().select(utility=util, num_clients=util.K, budget=4)
    assert len(res.selected) == 4
    assert len(set(res.selected)) == 4


def test_f_sense_is_submodular():
    util = _random_utility(seed=2, K=12)
    report = verify_submodular(util.value, list(range(util.K)),
                               n_samples=2000, rng=np.random.default_rng(7))
    assert report["is_submodular"]
    assert report["is_monotone"]


def test_reproducible_selection():
    u1, u2 = _random_utility(seed=3), _random_utility(seed=3)
    s1 = ScoutGreedy().select(utility=u1, num_clients=u1.K, budget=5).selected
    s2 = ScoutGreedy().select(utility=u2, num_clients=u2.K, budget=5).selected
    assert s1 == s2


class _NanUtility:
    def init_state(self):
        return []

    def marginal_gain(self, state, k):
        return float("nan")

    def add(self, state, k):
        return state + [k]


def test_greedy_handles_nonfinite_marginals_without_none_selection():
    util = _NanUtility()
    assert naive_greedy(util, 4, 3)[0] == [0, 1, 2]
    assert lazy_greedy(util, 4, 3)[0] == [0, 1, 2]
    assert penalized_greedy(util, 4, 3, penalty_fn=lambda S, k: float("nan"))[0] == [0, 1, 2]
    res = ScoutGreedy(use_lazy=False).select(
        utility=util, num_clients=4, budget=3, feasible=lambda S, k: False)
    assert res.selected == [0, 1, 2]


def test_echo_snr_tracks_transmit_power():
    """The transmission that carries the update also illuminates the target, so the echo
    SNR must move with the transmit power once the reference power is declared."""
    from scout_fl.sim.sensing import sensing_snr
    geom = {"range": np.full((4, 2), 20.0)}
    ref = sensing_snr(geom, 20.0, 2.0, ref_distance=10.0,
                      tx_power_dbm=-15.0, ref_tx_power_dbm=-15.0)
    base = sensing_snr(geom, 20.0, 2.0, ref_distance=10.0)
    assert np.allclose(ref, base), "the reference power must leave the calibration untouched"
    for tx, factor in ((-5.0, 10.0), (-25.0, 0.1), (-35.0, 0.01)):
        got = sensing_snr(geom, 20.0, 2.0, ref_distance=10.0,
                          tx_power_dbm=tx, ref_tx_power_dbm=-15.0)
        assert np.allclose(got, base * factor, rtol=1e-9)
    # without a declared reference the sensing axis stays independent of the power
    assert np.allclose(sensing_snr(geom, 20.0, 2.0, ref_distance=10.0, tx_power_dbm=-35.0), base)


def test_fading_redraw_changes_the_channel_but_not_the_geometry():
    from scout_fl.sim.channel import large_scale_gain, small_scale_fading
    clients = np.random.default_rng(0).uniform(0.0, 100.0, (30, 2))
    bs = np.array([50.0, 50.0])
    L = large_scale_gain(clients, bs, pathloss_model="physical")
    rng = np.random.default_rng(3)
    blocks = [L * small_scale_fading(30, rng) for _ in range(6)]
    assert not np.allclose(blocks[0], blocks[1]), "fading must move between coherence blocks"
    ratios = np.stack([b / L for b in blocks])
    assert 0.5 < ratios.mean() < 2.0, "fading power should average near one"


def test_echo_coupling_leakage_clutter_and_precoder_backoff():
    """Imperfect echo separation, clutter, SI, and precoder backoff must degrade SINR/CRB."""
    from scout_fl.sim.fim import realized_sensing_crb
    from scout_fl.sim.sensing import apply_echo_coupling, bistatic_physical_snr

    rng = np.random.default_rng(9)
    clients = rng.uniform(5.0, 95.0, (8, 2))
    targets = np.array([[50.0, 50.0], [45.0, 55.0]])
    bs = np.array([50.0, 50.0])
    geom = pairwise_geometry(clients, targets)
    base_snr = bistatic_physical_snr(geom, targets, bs, tx_power_w=1e-4, sigma2_w=2e-14)
    assert base_snr.shape == (8, 2) and np.all(base_snr > 0)

    sel = [0, 1, 2, 3]
    clean = apply_echo_coupling(base_snr, sel)
    assert np.allclose(clean, base_snr[sel])
    leaked = apply_echo_coupling(base_snr, sel, echo_leakage=0.05)
    assert np.all(leaked < clean)
    cluttered = apply_echo_coupling(base_snr, sel, clutter_ratio=1.0, si_ratio=0.5)
    assert np.allclose(cluttered, clean / 2.5, rtol=1e-9)

    j0 = prior_fim(2, 1e-3)
    crb_ideal, _ = realized_sensing_crb(geom, base_snr, sel, 1.0, 0.05, j0)
    crb_leak, _ = realized_sensing_crb(geom, base_snr, sel, 1.0, 0.05, j0, echo_leakage=0.1)
    crb_back, _ = realized_sensing_crb(
        geom, base_snr, sel, 1.0, 0.05, j0,
        tx_power_factors=np.array([0.2, 0.5, 1.0, 0.3]))
    assert crb_leak > crb_ideal
    assert crb_back > crb_ideal


def test_safeguard_and_deep_fade_reselect():
    """Safeguard picks min-MSE set when penalized objective beats greedy; reselect swaps bottleneck."""
    from scout_fl.selection.scout_greedy import deep_fade_reselect

    util = _random_utility(seed=4, K=8, M=2)
    g = np.array([1.0, 1.0, 1.0, 0.01, 0.9, 0.85, 0.8, 0.75])
    sel = [0, 1, 2, 3]  # client 3 is deep-faded
    mse_fn = lambda S: float(1.0 / (len(S) ** 2 * min(g[k] for k in S)))
    bottleneck = lambda S: min(S, key=lambda k: g[k])
    new_sel, swaps = deep_fade_reselect(util, sel, 8, mse_fn=mse_fn, mse_eps=0.1,
                                        bottleneck_fn=bottleneck, max_swaps=2)
    assert 3 not in new_sel and swaps >= 1 and mse_fn(new_sel) <= 0.1


def _synthetic_scenario_cfg(clutter_ratio: float = 0.0, si_ratio: float = 0.0,
                            sense_model: str = "reference_snr"):
    from scout_fl.utils.config import Config
    return Config({
        "network": {"num_clients": 3, "num_targets": 1, "num_regions": 2, "area_size": [100.0, 100.0]},
        "geometry": {
            "source": "synthetic", "layout": "random", "random_clients": False, "random_targets": False,
            "clients": [[20.0, 50.0], [50.0, 20.0], [80.0, 50.0]],
            "targets": [[50.0, 50.0]],
            "bs_position": [50.0, 50.0],
        },
        "sensing": {
            "model": sense_model, "rcs_mean": 1.0, "rcs_std": 0.0,
            "ref_snr_db": 20.0, "ref_tx_power_dbm": -15.0, "ref_distance": 10.0,
            "pathloss_exponent": 2.0, "k_range": 1.0, "k_angle": 0.05,
            "prior_fim": 1e-3, "clutter_ratio": clutter_ratio, "si_ratio": si_ratio,
        },
        "physical": {"enabled": True, "tx_power_dbm": -15.0, "carrier_ghz": 3.5,
                     "noise_figure_db": 7.0, "temperature_k": 290.0},
        "aircomp": {"bandwidth": 1.0e6},
        "coverage": {"sensing_range": 20.0},
    })


def test_maintained_reference_free_of_clutter_and_applied_once():
    """Single full-power contribution with clutter_ratio=1, xi=0 halves coupled information
    while leaving the selection reference SNR and FIM completely unchanged."""
    from scout_fl.experiments.run_synthetic import build_scenario
    from scout_fl.sim.fim import realized_sensing_crb
    from scout_fl.sim.sensing import apply_echo_coupling

    scn_zero = build_scenario(_synthetic_scenario_cfg(clutter_ratio=0.0, si_ratio=0.0), np.random.default_rng(0))
    scn_clut = build_scenario(_synthetic_scenario_cfg(clutter_ratio=1.0, si_ratio=0.0), np.random.default_rng(0))
    assert np.allclose(scn_clut.snr, scn_zero.snr, rtol=1e-12, atol=1e-12)
    assert np.allclose(scn_clut.fim, scn_zero.fim, rtol=1e-12, atol=1e-12)

    sinr_clean = apply_echo_coupling(scn_clut.snr, [0], tx_power_factors=np.array([1.0]),
                                     echo_leakage=0.0, clutter_ratio=0.0, si_ratio=0.0)
    sinr_clut = apply_echo_coupling(scn_clut.snr, [0], tx_power_factors=np.array([1.0]),
                                    echo_leakage=0.0, clutter_ratio=1.0, si_ratio=0.0)
    assert np.allclose(sinr_clut, 0.5 * sinr_clean, rtol=1e-12, atol=1e-12)

    # Verify single-target coupled FIM information (J_m - J_0) halves exactly.
    sub_geom = {"u": scn_clut.geom["u"][[0]], "v": scn_clut.geom["v"][[0]], "range": scn_clut.geom["range"][[0]]}
    info_ref = per_client_target_fim(sub_geom, scn_clut.snr[[0]], 1.0, 0.05).sum(axis=0)
    info_clut = per_client_target_fim(sub_geom, sinr_clut, 1.0, 0.05).sum(axis=0)
    assert np.allclose(info_clut, 0.5 * info_ref, rtol=1e-12, atol=1e-12)

    # Same contract holds for bistatic_physical model.
    scn_bz = build_scenario(_synthetic_scenario_cfg(clutter_ratio=0.0, si_ratio=0.0, sense_model="bistatic_physical"),
                            np.random.default_rng(0))
    scn_bc = build_scenario(_synthetic_scenario_cfg(clutter_ratio=1.0, si_ratio=0.5, sense_model="bistatic_physical"),
                            np.random.default_rng(0))
    assert np.allclose(scn_bc.snr, scn_bz.snr, rtol=1e-12, atol=1e-12)
    sinr_bc = apply_echo_coupling(scn_bc.snr, [0], tx_power_factors=np.array([1.0]),
                                  echo_leakage=0.0, clutter_ratio=1.0, si_ratio=0.5)
    assert np.allclose(sinr_bc, scn_bz.snr[[0]] / 2.5, rtol=1e-12, atol=1e-12)

    # Coupled CRB increases strictly under clutter when information halves.
    crb_clean, _ = realized_sensing_crb(scn_clut.geom, scn_clut.snr, [0], 1.0, 0.05, scn_clut.j0,
                                        tx_power_factors=np.array([1.0]), clutter_ratio=0.0, si_ratio=0.0)
    crb_clut, _ = realized_sensing_crb(scn_clut.geom, scn_clut.snr, [0], 1.0, 0.05, scn_clut.j0,
                                       tx_power_factors=np.array([1.0]), clutter_ratio=1.0, si_ratio=0.0)
    assert crb_clut > crb_clean


def test_echo_coupling_equality_without_losses():
    """With unit backoff and zero leakage/clutter/SI, realized CRB equals the reference exactly."""
    from scout_fl.experiments.run_synthetic import build_scenario
    from scout_fl.sim.fim import realized_sensing_crb
    from scout_fl.sim.sensing import apply_echo_coupling

    scn = build_scenario(_synthetic_scenario_cfg(0.0, 0.0), np.random.default_rng(0))
    sel = [0, 1, 2]
    util = SensingUtility(scn.fim, scn.j0, scn.w)
    sinr = apply_echo_coupling(scn.snr, sel, tx_power_factors=np.ones(len(sel)),
                               echo_leakage=0.0, clutter_ratio=0.0, si_ratio=0.0)
    assert np.allclose(sinr, scn.snr[sel], rtol=1e-12, atol=1e-12)
    crb_c, ld_c = realized_sensing_crb(scn.geom, scn.snr, sel, 1.0, 0.05, scn.j0, scn.w,
                                       tx_power_factors=np.ones(len(sel)),
                                       echo_leakage=0.0, clutter_ratio=0.0, si_ratio=0.0)
    assert np.isclose(crb_c, float((scn.w * util.crb(sel)).sum()), rtol=1e-12, atol=1e-12)
    assert np.isclose(ld_c, float(util.value(sel)), rtol=1e-12, atol=1e-12)


def test_echo_coupling_monotone_in_leakage_at_fixed_powers():
    """At fixed transmit-power factors, increasing leakage strictly lowers SINR and raises CRB."""
    from scout_fl.experiments.run_synthetic import build_scenario
    from scout_fl.sim.fim import realized_sensing_crb
    from scout_fl.sim.sensing import apply_echo_coupling

    scn = build_scenario(_synthetic_scenario_cfg(0.0, 0.0), np.random.default_rng(0))
    sel = [0, 1, 2]
    alpha = np.array([1.0, 0.5, 0.25])
    xis = [0.0, 0.001, 0.01, 0.05, 0.1]
    sinrs = [apply_echo_coupling(scn.snr, sel, tx_power_factors=alpha, echo_leakage=xi) for xi in xis]
    crbs = [realized_sensing_crb(scn.geom, scn.snr, sel, 1.0, 0.05, scn.j0, scn.w,
                                 tx_power_factors=alpha, echo_leakage=xi)[0] for xi in xis]
    for i in range(len(xis) - 1):
        assert np.all(sinrs[i + 1] < sinrs[i])
        assert crbs[i + 1] > crbs[i]


def test_zero_clutter_computations_unchanged():
    """Zero-clutter, zero-SI reference SNR and coupled CRB match the archived formula identically."""
    from scout_fl.experiments.run_synthetic import build_scenario
    from scout_fl.sim.fim import realized_sensing_crb

    scn = build_scenario(_synthetic_scenario_cfg(0.0, 0.0), np.random.default_rng(0))
    d = scn.geom["range"]
    expected_snr = 10.0 ** ((20.0 + (-15.0) + 15.0) / 10.0) * 1.0 * (10.0 / np.clip(d, 10.0, None)) ** 2
    assert np.allclose(scn.snr, expected_snr, rtol=1e-12, atol=1e-12)
    crb_old, ld_old = realized_sensing_crb(scn.geom, expected_snr, [0, 1], 1.0, 0.05, scn.j0, scn.w)
    crb_new, ld_new = realized_sensing_crb(scn.geom, scn.snr, [0, 1], 1.0, 0.05, scn.j0, scn.w,
                                           clutter_ratio=0.0, si_ratio=0.0)
    assert np.isclose(crb_new, crb_old, rtol=1e-12, atol=1e-12)
    assert np.isclose(ld_new, ld_old, rtol=1e-12, atol=1e-12)
