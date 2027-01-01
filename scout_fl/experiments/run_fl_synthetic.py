"""End-to-end SCOUT-FL federated training runner.

Each round: probe all clients (cheap gradient embedding + local loss) -> build
the composite SCOUT-FL utility (real learning + sensing log-det FIM + coverage/
freshness + fairness) -> select under the AirComp-MSE feasibility gate -> train
the selected clients locally -> FedAvg (optionally OTA-distorted by the AirComp
MSE) -> evaluate -> update coverage/fairness state -> log FL + ISAC metrics.

Runs each selection method (SCOUT-FL + minimal baselines) as its own federated
training for a first comparison.

Run:
  python -m scout_fl.experiments.run_fl_synthetic --config scout_fl/configs/fl_synthetic_small.yaml [--quick]
  make fl-synthetic-small
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np
import torch
import yaml

from scout_fl.experiments.run_synthetic import build_scenario
from scout_fl.fl.aggregation import aggregate
from scout_fl.fl.client import local_train, probe_loss_and_embedding
from scout_fl.fl.fastpath import (auto_chunk, batched_probe, evaluate_fast,
                                  local_train_fast, make_jl_projection,
                                  store_from_datasets)
from scout_fl.fl.datasets import build_client_datasets, load_fl_dataset
from scout_fl.fl.models import build_model, num_params
from scout_fl.analysis.pareto import hypervolume, normalize_objectives, pareto_front, per_method_volume
from scout_fl.fl.partitioning import partition, partition_report, partition_spatial
from scout_fl.fl.server import FLServer
from scout_fl.objectives.coverage_utility import CoverageMap, CoverageUtility
from scout_fl.objectives.fairness_utility import FairnessUtility
from scout_fl.objectives.primal_dual import DualState, ParticipationDual
from scout_fl.objectives.learning_utility import LearningUtility
from scout_fl.objectives.sensing_utility import SensingUtility
from scout_fl.objectives.total_utility import TotalUtility
from scout_fl.selection.scout_greedy import ScoutGreedy, deep_fade_reselect
from scout_fl.sim.aircomp import (aggregation_mse, min_gain_for_mse,
                                  min_mse_feasible_set, precoder_tx_power_factors)
from scout_fl.sim.channel import small_scale_fading
from scout_fl.sim.channel import comm_channel_gains
from scout_fl.sim.energy_latency import round_energy_latency
from scout_fl.sim.fim import realized_sensing_crb
from scout_fl.sim.nonstationary import WirelessISACNonstationarity
from scout_fl.utils.config import load_config, to_plain
from scout_fl.utils.device import describe_device, release, resolve_device, tune_backend
from scout_fl.utils.logging_utils import RunLogger
from scout_fl.utils.runstore import (load_unit, participation_from_rows, save_unit,
                                      unit_path)
from scout_fl.utils.seed import seed_everything


def _apply_quick(cfg) -> None:
    """Shrink everything for a fast smoke run."""
    cfg.network.num_clients = 10
    cfg.network.budget = 3
    cfg.fl.rounds = 3
    cfg.fl.subsample_train = 2000
    cfg.fl.subsample_test = 1000
    cfg.fl.local_epochs = 1


def _subsample(x, y, n, rng):
    if not n or n >= len(y):
        return x, y
    idx = rng.choice(len(y), size=int(n), replace=False)
    return x[idx], y[idx]


def _zscore(a):
    """Standardize a vector (zero mean, unit std); all-zeros if constant."""
    a = np.asarray(a, dtype=float)
    s = a.std()
    return (a - a.mean()) / s if s > 1e-9 else np.zeros_like(a)


def _physical_params(cfg, n_params, avg_local_samples):
    """Genuine physical units from the link budget (or None if physical mode is off):
    sigma^2 = thermal noise k_B*T*F*B (W); P from dBm (W); model payload = #params*bits;
    compute = cycles_per_sample * local_samples * epochs (cycles). Energy->J, latency->s."""
    phys = cfg.get("physical", {})
    if not phys or not phys.get("enabled"):
        return None
    from scout_fl.sim.link_budget import dbm_to_watt, thermal_noise_power_w
    B = float(cfg.aircomp.bandwidth)
    sigma2 = thermal_noise_power_w(B, float(phys.get("noise_figure_db", 7.0)),
                                   float(phys.get("temperature_k", 290.0)))
    P = dbm_to_watt(float(phys.get("tx_power_dbm", 0.0)))
    # Aggregate co-channel interference, treated as Gaussian and folded into the noise
    # floor: every downstream expression sees only sigma^2 + I.
    _i = phys.get("interference_dbm")
    I = 0.0 if _i is None or str(_i).strip().lower() in ("", "none", "null") else dbm_to_watt(float(_i))
    model_bits = float(n_params) * float(phys.get("bits_per_param", 32))
    cpu_cycles = (float(phys.get("cycles_per_sample", 1.0e6)) * float(max(avg_local_samples, 1.0))
                  * float(cfg.fl.get("local_epochs", 1)))
    return {"power": P, "sigma2": sigma2, "interference": I,
            "model_bits": model_bits, "cpu_cycles": cpu_cycles}


_OTA_FORCE_ON = set()
_OTA_FORCE_OFF = set()
_FEDSGD_METHODS = set()


# Utility-ablation variants of SCOUT-FL v2 (component knockouts for R2.1).
_SCOUT_ABLATIONS = {
    "scout_no_learn":         {"alpha_learning": 0.0},
    "scout_no_sense":         {"lambda_sense": 0.0},
    "scout_no_cov":           {"lambda_coverage": 0.0},
    "scout_no_fair":          {"lambda_fairness": 0.0},
    "scout_learn_sense_only": {"lambda_coverage": 0.0, "lambda_fairness": 0.0},
    "scout_no_mse":           {"_no_mse": True},
}
_SCOUT_V2_FAMILY = {"scout_v2", *_SCOUT_ABLATIONS.keys()}





def _parse_eps_schedule(spec):
    """Parse ``constraints.mse_eps_schedule`` into {round: eps}.

    Accepts the compact CLI string "75:1.5e-4,120:1e-3", a mapping, or a list of
    [round, eps] pairs. Rounds are 0-based; at the START of round t the aggregation
    budget becomes eps and the dual limit follows. Empty/None -> no schedule, so the
    default behaviour of every existing experiment is unchanged. Used by the TCCN
    cognitive-adaptation experiment (scripts/tccn_experiments.sh, E-R1)."""
    if not spec:
        return {}
    if isinstance(spec, str):
        out = {}
        for part in spec.split(","):
            r, _, e = part.partition(":")
            out[int(r.strip())] = float(e.strip())
        return out
    if isinstance(spec, dict):
        return {int(k): float(v) for k, v in spec.items()}
    if isinstance(spec, (int, float)):
        # YAML 1.1 reads "75:0.000123" as a base sixty number, 4500.000123, so an override
        # written that way arrives here as a scalar and the schedule is silently lost.
        raise ValueError(
            f"mse_eps_schedule={spec!r} is a bare number, which means the override was "
            "parsed as a sexagesimal value. Pass the schedule as a list of pairs, "
            "for example constraints.mse_eps_schedule=[[75,1.5e-4]].")
    return {int(r): float(e) for r, e in spec}


def run_one(method, cfg, scn, g, client_datasets, x_test, y_test,
            input_shape, num_classes, base_seed, out_path=None, meta=None):
    """Run a full federated training for one selection ``method``; return rows + participation.

    If ``out_path`` is given, the per-round rows are written to that JSON after EACH
    round (atomic), marked ``complete`` with final objectives at the end — this is the
    resumable per-round result store (see utils/runstore.py)."""
    device = resolve_device(cfg.fl.get("device", "auto"))
    K, budget, rounds = scn.K, int(cfg.network.budget), int(cfg.fl.rounds)
    rng = np.random.default_rng(base_seed)
    torch.manual_seed(base_seed)

    server = FLServer(build_model(cfg.fl.model, input_shape, num_classes), device=device)
    cmap = CoverageMap(scn.R, rho=cfg.coverage.rho, innovation=cfg.coverage.innovation, u_init=1.0)
    fair = FairnessUtility(K)
    sensing = SensingUtility(scn.fim, scn.j0, scn.w)              # static across rounds
    full = list(range(K))
    ns_model = WirelessISACNonstationarity(cfg, scn, g, base_seed)

    # Fast path. The probe is 69 percent of a round at the campaign operating point, and it
    # is 100 separate forward and backward passes on one mini batch each, so it is bound by
    # launch and transfer overhead rather than by arithmetic. Holding the data on the device
    # and differentiating every client in one vectorised call removes both. Falls back to the
    # original path whenever the data will not fit or torch.func is unavailable.
    _fl = cfg.get("fl", {})
    use_fast = bool(_fl.get("fast_path", False))
    _chunk_cfg = _fl.get("probe_chunk", 25)
    _cap = _fl.get("max_device_data_gb")
    store = None
    if use_fast:
        store = store_from_datasets(client_datasets, device,
                                    None if _cap is None else float(_cap) * 1e9)
        if store is None:
            print("[fast] the training subsample does not fit the device cap, "
                  "staying on the host-resident path", flush=True)
    probe_chunk = 25
    if store is not None:
        _share = float(_fl.get("cuda_memory_fraction") or 1.0)
        probe_chunk = (auto_chunk(store, int(cfg.fl.batch_size), num_params(server.model),
                                  share=_share)
                       if str(_chunk_cfg).lower() == "auto" else int(_chunk_cfg))
        print(f"[fast] device store {store.nbytes()/1e6:.0f} MB, "
              f"probe chunk {probe_chunk} of {store.num_clients} clients", flush=True)
    x_test_d, y_test_d = x_test, y_test
    if store is not None:
        try:
            x_test_d, y_test_d = x_test.to(device), y_test.to(device)
        except (RuntimeError, MemoryError):
            x_test_d, y_test_d = x_test, y_test
    torch_gen = torch.Generator(device=device) if store is not None else None
    if torch_gen is not None:
        torch_gen.manual_seed(int(base_seed) + 4242)

    aircomp_on = bool(cfg.aircomp.enabled)
    # Physical units (genuine link budget) override the normalized P/sigma2/model_bits/cpu_cycles
    # so energy is in Joules, latency in seconds, and P*g/sigma2 is a true SNR (see sim/link_budget.py).
    _avg_local = float(np.mean([len(d) for d in client_datasets])) if client_datasets else 1.0
    client_counts = np.asarray([len(d) for d in client_datasets], dtype=float) if client_datasets else np.ones(K)
    weight_mode = str(cfg.aircomp.get("weight_mode", "uniform")).lower()
    aircomp_weights = client_counts if weight_mode == "sample" else None
    n_model_params = num_params(server.model)
    phys = _physical_params(cfg, n_model_params, _avg_local)
    if phys is not None:
        P, sigma2, model_bits, cpu_cycles = phys["power"], phys["sigma2"], phys["model_bits"], phys["cpu_cycles"]
        interference = phys["interference"]
    else:
        P, sigma2 = float(cfg.aircomp.power), float(cfg.aircomp.sigma2)
        interference = 0.0
        model_bits, cpu_cycles = float(cfg.aircomp.model_bits), float(cfg.energy.cpu_cycles)
    mse_eps = cfg.constraints.mse_agg_max
    _scout_abl = _SCOUT_ABLATIONS.get(method, {})
    if _scout_abl.get("_no_mse"):
        mse_eps = None
    _dual_limit = 1.0 if (cfg.constraints.get("dual_normalized", False) and mse_eps) else mse_eps
    duals = DualState({"mse": _dual_limit}, lr=float(cfg.constraints.get("dual_lr", 0.5)))  # SCOUT-FL v2
    eps_schedule = _parse_eps_schedule(cfg.constraints.get("mse_eps_schedule"))
    dual_norm = bool(cfg.constraints.get("dual_normalized", False))
    dual_v_max = cfg.constraints.get("dual_v_max", None)
    dual_v_max = float(dual_v_max) if dual_v_max is not None else None
    penalty_mode = str(cfg.constraints.get("penalty_mode", "marginal")).lower()
    use_safeguard = bool(cfg.constraints.get("safeguard", False))
    use_reselect = bool(cfg.constraints.get("reselect_deep_fade", False))
    reselect_max_swaps = int(cfg.constraints.get("reselect_max_swaps", 2))
    # Sensing coupling parameters (echo separation, clutter, SI, precoder power backoff).
    _sens_cfg = cfg.get("sensing", {}) or {}
    couple_precoder = bool(_sens_cfg.get("couple_precoder_power", False))
    echo_leakage = float(_sens_cfg.get("echo_leakage", 0.0))
    clutter_ratio = float(_sens_cfg.get("clutter_ratio", 0.0))
    si_ratio = float(_sens_cfg.get("si_ratio", 0.0))
    # Probe efficiency parameters (R1.6 / R2.2: full vs last_layer vs JL sketch, periodic).
    probe_mode = str(_fl.get("probe_mode", "full")).lower()
    probe_sketch_dim = int(_fl.get("probe_sketch_dim", 128))
    probe_interval = max(int(_fl.get("probe_interval", 1)), 1)
    jl_proj = None
    if probe_mode == "sketch":
        jl_proj = make_jl_projection(n_model_params, probe_sketch_dim, seed=base_seed,
                                     device=device if store is not None else "cpu")
    _cached_losses, _cached_embs = None, None
    _last_names = [n for n, _ in server.model.named_parameters()][-2:]
    _last_dim = sum(int(p.numel()) for n, p in server.model.named_parameters() if n in _last_names)
    _emb_dim = (probe_sketch_dim if probe_mode == "sketch"
                else (_last_dim if probe_mode == "last_layer" else n_model_params))

    def _mse_viol(mse_value, eps_value):
        """Positive part of the (optionally normalized) budget violation."""
        if eps_value is None:
            return 0.0
        if dual_norm:
            return max(0.0, float(mse_value) / max(float(eps_value), 1e-30) - 1.0)
        return max(0.0, float(mse_value) - float(eps_value))
    fair_dual = ParticipationDual(K, budget,                # Participation fairness tracker
                                  lr=float(cfg.objectives.get("fair_dual_lr", 1.0)))
    ota_on = bool(cfg.aircomp.get("ota_distortion", False))
    _ota_scale_cfg = cfg.aircomp.get("ota_noise_scale", 1.0)
    ota_scale = 1.0 if str(_ota_scale_cfg).lower() == "auto" else float(_ota_scale_cfg)
    obj = cfg.objectives
    participation = np.zeros(K)
    rows = []

    use_twin = False
    twin = None
    vis_model = None
    vis_feats = None

    # Time-varying channel. The geometry (path loss) is fixed for a run; the small-scale
    # term is redrawn every `coherence_rounds` rounds when channel.fading_per_round is on,
    # so the scheduler faces a channel that actually moves and the dual price has something
    # to track. Off by default, which reproduces the block-static behaviour.
    _chan = cfg.get("channel", {})
    fade_per_round = bool(_chan.get("fading_per_round", False))
    coherence = max(int(_chan.get("coherence_rounds", 1)), 1)
    large_scale = getattr(scn, "large_scale", None)
    if fade_per_round and large_scale is None:
        fade_per_round = False        # no separable large-scale term available
    fade_rng = np.random.default_rng(int(base_seed) + 7717)
    _g_block = np.asarray(g, dtype=float)
    # Per-entry power pi of the transmitted update. Clients normalise to unit power before
    # transmission (standard AirComp practice), so pi cancels out of the aggregation-error
    # CONSTRAINT and epsilon keeps its meaning as a bound on the relative error. pi re-enters
    # where it belongs, on the distortion actually injected into the model: the noise added to
    # the aggregate has std sqrt(pi) * sqrt(MSE). Measured from the previous round's updates,
    # which is what the server can broadcast as the next round's normalisation.
    update_power = float(cfg.aircomp.get("update_power_init", 1.0))
    auto_pi = str(cfg.aircomp.get("ota_noise_scale", "")).lower() == "auto"

    for t in range(rounds):
        print(f"[run] method={method} seed={base_seed} round={t + 1}/{rounds}", flush=True)
        ns_diag = {}
        if fade_per_round and t % coherence == 0:
            _g_block = np.asarray(large_scale, dtype=float) * small_scale_fading(
                K, fade_rng, model=_chan.get("model", "rician"),
                rician_k_db=float(_chan.get("rician_k_db", 6.0)))
        g_round = _g_block
        if ns_model.enabled:
            ns_state = ns_model.round_state(t)
            g_round = ns_state.channel_gains
            scn.snr = ns_state.sensing_snr
            scn.fim = ns_state.fim
            sensing = SensingUtility(scn.fim, scn.j0, scn.w)
            ns_diag.update(ns_state.diagnostics)
        if t in eps_schedule:               # mid-run budget change (cognitive-adaptation experiment)
            mse_eps = eps_schedule[t]
            if "mse" in duals.limits and not dual_norm:
                duals.limits["mse"] = float(mse_eps)
            print(f"[eps-schedule] round {t}: aggregation-MSE budget -> {mse_eps:g}", flush=True)
        g_flat = server.global_flat()
        # --- probe every client on the current global model (loss + grad embedding) ---
        tic = time.perf_counter()
        did_probe = (t % probe_interval == 0) or (_cached_embs is None)
        if did_probe:
            if store is not None:
                server.set_global(g_flat)
                losses, embs = batched_probe(server.model, store,
                                             batch_size=int(cfg.fl.batch_size),
                                             chunk=probe_chunk, generator=torch_gen,
                                             probe_mode=probe_mode, proj=jl_proj)
                losses = np.asarray(losses, dtype=float)
            else:
                losses = np.zeros(K)
                embs = []
                for k in range(K):
                    server.set_global(g_flat)
                    lk, ek = probe_loss_and_embedding(server.model, client_datasets[k],
                                                      batch_size=cfg.fl.batch_size, device=device,
                                                      max_batches=int(cfg.fl.get("probe_batches", 1)))
                    if probe_mode == "last_layer" and ek.size > _last_dim:
                        ek = ek[-_last_dim:]
                    elif probe_mode == "sketch" and jl_proj is not None:
                        ek = ek @ jl_proj.cpu().numpy()
                    losses[k] = lk
                    embs.append(ek)
                embs = np.stack(embs)
            _cached_losses, _cached_embs = losses, embs
        else:
            losses, embs = _cached_losses, _cached_embs
        if ns_model.enabled:
            losses, embs, probe_diag = ns_model.adjust_probes(t, losses, embs)
            ns_diag.update(probe_diag)
        probe_time = time.perf_counter() - tic
        # Uplink communication overhead for collecting embeddings + CSI + target geom from all N clients.
        # float32 (4 bytes) per embedding entry + 12 bytes (loss, channel gain, position/CSI scalar).
        _meta_bytes_per_client = 12
        _bytes_per_client = (int(embs.shape[1]) * 4 + _meta_bytes_per_client) if did_probe else _meta_bytes_per_client
        probe_bytes_total = int(K * _bytes_per_client)
        _sigma2_eff = float(sigma2) + float(interference)
        _med_rate = float(cfg.aircomp.bandwidth) * float(np.log2(1.0 + max(P * float(np.median(g_round)) / max(_sigma2_eff, 1e-300), 0.0)))
        # Orthogonal control-channel uplink time to gather probes from all N clients (conservative upper bound).
        probe_comm_latency_s = float((probe_bytes_total * 8.0) / max(_med_rate, 1.0))

        # --- composite SCOUT-FL utility (real embeddings; no placeholders) ---
        learning = LearningUtility(embeddings=embs)
        coverage = CoverageUtility(cmap.U, scn.C, g=cfg.coverage.saturating)
        weights = {
            "learning": float(_scout_abl.get("alpha_learning", obj.alpha_learning)),
            "sensing": float(_scout_abl.get("lambda_sense", obj.lambda_sense)),
            "coverage": float(_scout_abl.get("lambda_coverage", obj.lambda_coverage)),
            "fairness": float(_scout_abl.get("lambda_fairness", obj.lambda_fairness)),
        }
        norms = {"learning": max(learning.value(full), 1e-9), "sensing": max(sensing.value(full), 1e-9),
                 "coverage": max(coverage.value(full), 1e-9), "fairness": max(fair.value(full), 1e-9)}
        total = TotalUtility(
            {"learning": learning, "sensing": sensing, "coverage": coverage, "fairness": fair},
            weights=weights, normalizers=norms)

        # per-client latency = comm time (channel-dependent) + compute time (per-client
        # compute-speed heterogeneity) + sensing time. The per-client compute term makes
        # latency NOT a pure function of channel gain, so FedCS/ISCC selectors differ from comm_only.
        _rate = cfg.aircomp.bandwidth * np.log2(1.0 + P * np.asarray(g_round) / max(_sigma2_eff, 1e-300))
        _het = scn.compute_het if getattr(scn, "compute_het", None) is not None else np.ones(K)
        per_client_latency = (model_bits / np.clip(_rate, 1e-9, None)
                              + cpu_cycles / (cfg.energy.cpu_freq * _het) + cfg.energy.t_sense)

        # trust-gated twin: per-client feature [bias, loss, |grad|, gain] (standardized) ->
        # predicted loss-drop -> bounded relative learning multiplier in [1-trust, 1+trust].
        twin_feats, learn_mult = None, None
        if use_twin:
            twin_feats = np.stack([np.ones(K), _zscore(losses),
                                   _zscore(np.linalg.norm(embs, axis=1)), _zscore(g_round)], axis=1)
            preds = twin_feats @ twin.w
            learn_mult = 1.0 + twin_trust * np.tanh(_zscore(preds))

        # --- select ---
        reselect_swaps = 0
        tic = time.perf_counter()
        if method == "scout_greedy":
            feasible = None
            if aircomp_on and mse_eps is not None:
                if aircomp_weights is None:
                    g_min = min_gain_for_mse(mse_eps, budget, P, sigma2,
                                             interference=interference)
                    feasible = lambda S, k: g_round[k] >= g_min
                else:
                    # Exact weighted feasibility check under sample-weighted AirComp.
                    feasible = lambda S, k: (
                        aggregation_mse(g_round, S + [k], power=P, sigma2=sigma2,
                                        interference=interference,
                                        weights=aircomp_weights) <= mse_eps
                    )
            res = ScoutGreedy().select(utility=total, num_clients=K, budget=budget, feasible=feasible)
        elif method in _SCOUT_V2_FAMILY:
            mu_now = float(duals.mu.get("mse", 0.0)) if (aircomp_on and mse_eps is not None) else 0.0
            def _mse_of(S_):
                return aggregation_mse(g_round, S_, power=P, sigma2=sigma2,
                                       interference=interference, weights=aircomp_weights)
            def _psi(S_):
                return _mse_viol(_mse_of(S_), mse_eps) if S_ else 0.0
            if penalty_mode == "marginal":
                # O(1) exact incremental MSE(S U {k}) via precomputed r_k = q_k^2 / (P * g_k).
                _q = (np.ones(K, dtype=float) if aircomp_weights is None
                      else np.maximum(np.asarray(aircomp_weights, dtype=float), 0.0))
                _pg = np.maximum(float(P) * np.asarray(g_round, dtype=float), 0.0)
                _r = np.where(_pg > 0.0, (_q ** 2) / np.where(_pg > 0.0, _pg, 1.0), np.inf)
                _s2e = float(sigma2) + float(interference)
                _inv_eps = 1.0 / max(float(mse_eps), 1e-30) if mse_eps is not None else 0.0
                _state_cache: dict[tuple[int, ...], tuple[float, float, float]] = {(): (0.0, 0.0, 0.0)}
                def _s_stats(S_):
                    key = tuple(S_)
                    st = _state_cache.get(key)
                    if st is None:
                        if not S_:
                            st = (0.0, 0.0, 0.0)
                        else:
                            mr = float(_r[S_].max())
                            sq = float(_q[S_].sum())
                            mval = (_s2e * mr / (sq * sq)) if (sq > 0.0 and np.isfinite(mr)) else float("inf")
                            st = (mr, sq, max(0.0, mval * _inv_eps - 1.0))
                        _state_cache[key] = st
                    return st
                def penalty_fn(S, k):
                    if mu_now <= 0.0 or mse_eps is None:
                        return 0.0
                    mr, sq, cur_psi = _s_stats(S)
                    nr = float(_r[k]) if float(_r[k]) > mr else mr
                    nsq = sq + float(_q[k])
                    nm = (_s2e * nr / (nsq * nsq)) if (nsq > 0.0 and np.isfinite(nr)) else float("inf")
                    return mu_now * (max(0.0, nm * _inv_eps - 1.0) - cur_psi)
            else:
                def penalty_fn(S, k):
                    if mu_now <= 0.0 or mse_eps is None:
                        return 0.0
                    return mu_now * _psi(S + [k])
            def _pen_obj(S_):
                # Match the exact clipped objective optimized by penalized greedy (no artificial
                # credit for unused budget below eps, which would collapse feasible sets to comm_only).
                return float(total.value(S_)) - mu_now * _psi(S_)
            sg_set = (min_mse_feasible_set(g_round, budget, power=P, weights=aircomp_weights)
                      if (use_safeguard and aircomp_on and mse_eps is not None) else None)
            res = ScoutGreedy().select(utility=total, num_clients=K, budget=budget,
                                       penalty_fn=penalty_fn,
                                       safeguard_set=sg_set,
                                       penalized_obj_fn=_pen_obj if sg_set is not None else None)
            if use_reselect and aircomp_on and mse_eps is not None:
                def _bottleneck(S_):
                    if not S_:
                        return -1
                    idx_s = np.asarray(S_, dtype=int)
                    if aircomp_weights is None:
                        scores = g_round[idx_s]
                    else:
                        w_s = np.maximum(aircomp_weights[idx_s], 1e-30)
                        scores = g_round[idx_s] / (w_s ** 2)
                    return int(idx_s[int(np.argmin(scores))])
                new_sel, reselect_swaps = deep_fade_reselect(
                    total, list(res.selected), K,
                    mse_fn=_mse_of, mse_eps=float(mse_eps),
                    bottleneck_fn=_bottleneck, max_swaps=reselect_max_swaps)
                res.selected = new_sel
        else:
            raise ValueError(f"unknown selection method {method!r}")
        sel_time = time.perf_counter() - tic
        selected = res.selected
        participation[selected] += 1

        # --- local training of selected clients (FedSGD = single step; else FedAvg) ---
        tic = time.perf_counter()
        max_steps = 1 if method in _FEDSGD_METHODS else None
        updates, counts, train_losses = [], [], []
        for k in selected:
            server.set_global(g_flat)
            if store is not None:
                out = local_train_fast(server.model, store, int(k),
                                       epochs=int(cfg.fl.local_epochs), lr=float(cfg.fl.lr),
                                       batch_size=int(cfg.fl.batch_size),
                                       optimizer=cfg.fl.optimizer, max_steps=max_steps,
                                       generator=torch_gen)
            else:
                out = local_train(server.model, client_datasets[k], epochs=int(cfg.fl.local_epochs),
                                  lr=float(cfg.fl.lr), batch_size=int(cfg.fl.batch_size),
                                  optimizer=cfg.fl.optimizer, device=device, max_steps=max_steps)
            updates.append(out["update"]); counts.append(out["num_samples"]); train_losses.append(out["loss"])
        train_time = time.perf_counter() - tic

        # --- aggregate (FedAvg; OTA-distorted for OTA-FL/ISCC methods) + apply ---
        tic = time.perf_counter()
        ota_this = True if method in _OTA_FORCE_ON else (False if method in _OTA_FORCE_OFF else ota_on)
        mse = (aggregation_mse(g_round, selected, power=P, sigma2=sigma2,
                               interference=interference, weights=aircomp_weights)
               if aircomp_on else 0.0)
        if method in _SCOUT_V2_FAMILY and aircomp_on and mse_eps is not None:
            # dual ascent on the realized violation; under dual_normalized the constraint is
            # mse/eps <= 1, so the update sees an O(1) violation and eta needs no rescaling.
            # Optional dual_v_max clips extreme fading-outlier spikes (motivated by Prop. 5 (P1);
            # clipping prevents instability but does not by itself bound the unclipped mean).
            if dual_norm:
                _realized = float(mse) / max(float(mse_eps), 1e-30)
                if dual_v_max is not None:
                    _realized = min(_realized, 1.0 + dual_v_max)
            else:
                _realized = float(mse)
            duals.update({"mse": _realized})
        # Actual AirComp precoder transmit-power backoff factors alpha_k in (0, 1].
        tx_alpha = (precoder_tx_power_factors(g_round, selected, power=P, weights=aircomp_weights)
                    if aircomp_on else np.ones(len(selected), dtype=float))
        # Realized sensing CRB / log-det under precoder-power backoff + echo leakage + clutter + SI.
        if getattr(scn, "geom", None) is not None:
            _k_range_eff = float(cfg.sensing.k_range)
            if cfg.sensing.get("scale_k_range_with_bandwidth", False):
                from scout_fl.sim.sensing import bandwidth_range_scale
                _k_range_eff *= bandwidth_range_scale(float(cfg.aircomp.bandwidth),
                                                      float(cfg.sensing.get("ref_bandwidth_hz", 1.0e6)))
            crb_coupled, logdet_coupled = realized_sensing_crb(
                scn.geom, scn.snr, selected, _k_range_eff, float(cfg.sensing.k_angle),
                scn.j0, scn.w,
                tx_power_factors=(tx_alpha if couple_precoder else None),
                echo_leakage=echo_leakage, clutter_ratio=clutter_ratio, si_ratio=si_ratio)
        else:
            crb_coupled = float((scn.w * sensing.crb(selected)).sum())
            logdet_coupled = float(sensing.value(selected))
        # Empirical gradient selection bias (R1.5) & facility-location cover radius.
        _all_w = client_counts / max(float(client_counts.sum()), 1e-12)
        _g_pop = _all_w @ embs
        _sel_w = client_counts[selected] / max(float(client_counts[selected].sum()), 1e-12)
        _g_sel = _sel_w @ embs[selected]
        grad_bias_norm = float(np.linalg.norm(_g_sel - _g_pop))
        _pop_norm = max(float(np.linalg.norm(_g_pop)), 1e-12)
        grad_bias_rel = float(grad_bias_norm / _pop_norm)
        _sq = np.einsum("ij,ij->i", embs, embs)
        _d2_sel = np.maximum(_sq[:, None] + _sq[None, selected] - 2.0 * (embs @ embs[selected].T), 0.0)
        cover_radius = float(np.sqrt(_d2_sel.min(axis=1)).mean())
        noise_scale = np.sqrt(update_power) if auto_pi else ota_scale
        agg = aggregate(updates, counts, ota=ota_this, mse=mse, scale=noise_scale, rng=rng)
        server.apply_aggregated_update(g_flat, agg)
        if auto_pi and updates:
            # Per-entry power of the transmitted signal, averaged over the active set. The
            # server learns it from the updates it has just received and broadcasts it as the
            # normalisation for the next round, so the value used in round t is the one
            # measured in round t-1 and the loop stays causal.
            update_power = float(np.mean([np.mean(np.asarray(u, dtype=float) ** 2)
                                          for u in updates]))
        agg_time = time.perf_counter() - tic

        # --- evaluate + ISAC metrics ---
        if store is not None:
            test_loss, test_acc = evaluate_fast(server.model, x_test_d, y_test_d)
        else:
            test_loss, test_acc = server.evaluate(x_test, y_test)

        # --- twin: learn feature->realized-loss-drop, refresh trust (surrogate validity) ---
        if use_twin:
            delta = max(0.0, prev_loss - test_loss) if prev_loss is not None else 0.0
            for k in selected:
                twin.update(twin_feats[k], delta)
            tw_pred_hist.append(float(np.mean((twin_feats @ twin.w)[selected])))
            tw_real_hist.append(delta)
            if len(tw_real_hist) >= 4:
                ph, rh = tw_pred_hist[-12:], tw_real_hist[-12:]
                if np.std(ph) > 1e-9 and np.std(rh) > 1e-9:
                    c = float(np.corrcoef(ph, rh)[0, 1])
                    if np.isfinite(c):
                        twin_corr = c
                        twin_trust = float(np.clip(c, 0.0, 1.0))  # bad twin (c<=0) -> ignored
            prev_loss = test_loss

        el = round_energy_latency(selected, g_round, power=P, sigma2=sigma2,
                                  bandwidth=cfg.aircomp.bandwidth, model_bits=model_bits,
                                  cpu_cycles=cpu_cycles, cpu_freq=cfg.energy.cpu_freq,
                                  kappa=cfg.energy.kappa, e_sense=cfg.energy.e_sense,
                                  t_sense=cfg.energy.t_sense)
        row = {
            "method": method, "round": t,
            "train_loss": round(float(np.mean(train_losses)), 5),
            "test_loss": round(float(test_loss), 5), "test_acc": round(float(test_acc), 5),
            "selected": list(selected),
            "learning_util": round(float(learning.value(selected)), 4),
            "sensing_logdet": round(float(sensing.value(selected)), 4),
            "coverage_util": round(float(coverage.value(selected)), 4),
            "fairness_util": round(float(fair.value(selected)), 4),
            "crb": round(float((scn.w * sensing.crb(selected)).sum()), 5),
            "crb_coupled": round(float(crb_coupled), 5),
            "logdet_coupled": round(float(logdet_coupled), 4),
            "mean_tx_backoff": round(float(np.mean(tx_alpha)) if tx_alpha.size else 0.0, 5),
            "agg_mse": round(float(mse), 8),
            "infeasible_round": int(mse_eps is not None and mse > float(mse_eps)),
            "reselect_swaps": int(reselect_swaps),
            "update_power": float(f"{update_power:.6g}"),
            "grad_bias_norm": round(grad_bias_norm, 6),
            "grad_bias_rel": round(grad_bias_rel, 5),
            "cover_radius": round(cover_radius, 5),
            "probe_bytes_total": int(probe_bytes_total),
            "probe_comm_latency_s": round(probe_comm_latency_s, 6),
            "did_probe": int(did_probe),
            "round_latency_s": round(float(np.max(per_client_latency[selected])), 6),
            # P6 convergence: ||aggregated update||^2 is the per-round descent driver (proxy for
            # the eta/2 ||grad F||^2 term); regressed against agg_mse in analysis/convergence.py.
            "grad_sq": round(float(np.dot(agg, agg)), 8),
            # P2 primal-dual feasibility: the MSE dual mu and the realized constraint violation.
            "dual_mse": round(float(duals.mu.get("mse", 0.0)), 6),
            "mse_violation": round(float(max(0.0, mse - (mse_eps or 0.0))), 8),
            "mse_eps": (round(float(mse_eps), 8) if mse_eps is not None else None),
            "energy": round(float(el["energy"]), 6), "latency": round(float(el["latency"]), 6),
            "probe_time": round(probe_time, 4), "select_time": round(sel_time, 5),
            "train_time": round(train_time, 4), "agg_time": round(agg_time, 5),
            "round_time": round(probe_time + sel_time + train_time + agg_time, 4),
        }
        row.update(ns_diag)                                    # opt-in non-stationary wireless/ISAC diagnostics
        if getattr(res, "info", None):
            row.update({k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v)
                        for k, v in res.info.items()})

                # All ablation variants share the same update logic so their P_m and ridge
        # twin evolve correctly — only the scoring weights differ, not the state dynamics.
        if vis_model is not None and vis_feats is not None:
            _actual_gnorms = np.zeros(K)
            for _i, _k in enumerate(selected):
                _actual_gnorms[_k] = float(np.linalg.norm(updates[_i]))
            vis_model.update(list(selected), vis_feats, _actual_gnorms)

        rows.append(row)
        if out_path is not None:                               # checkpoint after every round (resumable)
            save_unit(out_path, meta or {}, rows, complete=False)

        # --- evolve ISAC state for next round ---
        cmap.update(selected, scn.C)
        fair.update(selected)
        fair_dual.update(selected)                             # Participation deficit update

    if out_path is not None:
        save_unit(out_path, meta or {}, rows, complete=True,
                  objectives=_objectives(rows, participation, K))
    return rows, participation


def _objectives(rows, participation, K):
    """Per-run scalar objectives.

    Aggregation convention (deliberate, stated for the paper): ``acc`` is the FINAL-round
    test accuracy (the trained model's quality), while sensing/comm objectives
    (``logdet``/``crb``/``agg_mse``/``energy``) are MEANS over rounds — i.e. the *average
    sustained* sensing/comm quality maintained throughout the mission, matching the
    perception-maintenance framing (the network must keep sensing well WHILE training).
    For transparency the FINAL-round sensing values (``logdet_final``/``crb_final``) are
    also reported so the alternative end-state convention is available; the Pareto/bake-off
    use the round-mean (_OBJ_KEYS)."""
    accs = [r["test_acc"] for r in rows]
    jain = float(participation.sum() ** 2 / (K * np.square(participation).sum() + 1e-12))
    return {"acc": float(accs[-1]), "best_acc": float(max(accs)),
            "logdet": float(np.mean([r["sensing_logdet"] for r in rows])),
            "crb": float(np.mean([r["crb"] for r in rows])),
            "agg_mse": float(np.mean([r["agg_mse"] for r in rows])),
            "jain": jain, "energy": float(np.mean([r["energy"] for r in rows])),
            "round_s": float(np.mean([r["round_time"] for r in rows])),
            "logdet_final": float(rows[-1]["sensing_logdet"]),
            "crb_final": float(rows[-1]["crb"]),
            "crb_coupled": float(np.mean([r.get("crb_coupled", r["crb"]) for r in rows])),
            "crb_coupled_final": float(rows[-1].get("crb_coupled", rows[-1]["crb"])),
            "infeasible_rate": float(np.mean([r.get("infeasible_round", 0) for r in rows])),
            "mean_dual_mse": float(np.mean([r.get("dual_mse", 0.0) for r in rows])),
            "mean_grad_bias_rel": float(np.mean([r.get("grad_bias_rel", 0.0) for r in rows])),
            "mean_probe_bytes": float(np.mean([r.get("probe_bytes_total", 0) for r in rows])),
            "mean_probe_time_s": float(np.mean([r.get("probe_time", 0.0) for r in rows])),
            "mean_probe_comm_s": float(np.mean([r.get("probe_comm_latency_s", 0.0) for r in rows])),
            "mean_select_time_s": float(np.mean([r.get("select_time", 0.0) for r in rows])),
            "mean_tx_backoff": float(np.mean([r.get("mean_tx_backoff", 1.0) for r in rows]))}


def run_unit(method, cfg, scn, g, client_datasets, x_te, y_te, input_shape, num_classes,
             seed, runs_root=None, tag="run", point="base"):
    """Resumable single (point, method, seed) unit: load from runs/ if complete, else run+save."""
    path = unit_path(runs_root, tag, point, method, seed) if runs_root else None
    if path is not None:
        cached = load_unit(path)
        if cached is not None:
            rows = cached["rounds"]
            part = participation_from_rows(rows, scn.K)
            print(f"  [resume] {point}/{method} seed{seed}: loaded {len(rows)} rounds from {path}")
            return rows, part, cached["objectives"]
    print(f"  [start] {point}/{method} seed{seed}: {int(cfg.fl.rounds)} rounds", flush=True)
    meta = {"method": method, "seed": int(seed), "point": point, "tag": tag, "K": scn.K,
            "budget": int(cfg.network.budget), "rounds": int(cfg.fl.rounds),
            "dataset": cfg.fl.dataset, "model": cfg.fl.model}
    rows, part = run_one(method, cfg, scn, g, client_datasets, x_te, y_te,
                         input_shape, num_classes, base_seed=seed, out_path=path, meta=meta)
    release(resolve_device(cfg.fl.get("device", "auto")))
    return rows, part, _objectives(rows, part, scn.K)


def run_seed(cfg, ds, seed, runs_root=None, tag="run", point="base"):
    """Run every selection method for one seed; return per-method objectives + rows + report."""
    rng = seed_everything(seed)
    scn = build_scenario(cfg, rng)
    chan_source = cfg.channel.get("source", "synthetic")
    if chan_source != "synthetic":
        # real per-client comm channel gains from an external dataset (synthetic fallback)
        from scout_fl.fl.datasets_external import load_channel_realizations
        g = load_channel_realizations(chan_source, scn.K, rng, root=cfg.fl.get("data_root", "data"))
    else:
        _phys = cfg.get("physical", {})
        from scout_fl.sim.channel import large_scale_gain
        scn.large_scale = large_scale_gain(
            scn.clients, np.asarray(cfg.geometry.bs_position, dtype=float),
            snr_ref_db=cfg.channel.snr_ref_db, ref_distance=cfg.channel.reference_distance,
            pathloss_exponent=cfg.channel.pathloss_exponent,
            pathloss_model=("physical" if _phys and _phys.get("enabled") else "reference_snr"),
            carrier_ghz=float(_phys.get("carrier_ghz", 3.5)) if _phys else 3.5)
        g = comm_channel_gains(scn.clients, np.asarray(cfg.geometry.bs_position, dtype=float), rng,
                               snr_ref_db=cfg.channel.snr_ref_db, ref_distance=cfg.channel.reference_distance,
                               pathloss_exponent=cfg.channel.pathloss_exponent,
                               model=cfg.channel.model, rician_k_db=cfg.channel.rician_k_db,
                               pathloss_model=("physical" if _phys and _phys.get("enabled") else "reference_snr"),
                               carrier_ghz=float(_phys.get("carrier_ghz", 3.5)) if _phys else 3.5)
    # per-client compute-speed heterogeneity (stragglers): makes per-client latency depend on
    # COMPUTE as well as channel gain, so resource-aware baselines (FedCS, FedAVG/FedSGD-ISCC)
    # are genuinely distinct from communication-only selection. Drawn AFTER g so the channel
    # realization is unchanged. Shared across methods within a seed (fair comparison).
    if getattr(scn, "compute_het", None) is None:
        scn.compute_het = rng.uniform(0.1, 1.0, scn.K)   # up to 10x straggler spread
    x_tr, y_tr = _subsample(ds.x_train, ds.y_train, cfg.fl.get("subsample_train"), rng)
    x_te, y_te = _subsample(ds.x_test, ds.y_test, cfg.fl.get("subsample_test"), rng)
    if cfg.fl.non_iid == "spatial":
        parts = partition_spatial(np.asarray(y_tr), scn.cluster_assignment,
                                  cfg.fl.get("dirichlet_alpha", 0.5), np.random.default_rng(seed))
    else:
        parts = partition(np.asarray(y_tr), scn.K, cfg.fl.non_iid,
                          cfg.fl.get("dirichlet_alpha", 0.5), np.random.default_rng(seed), min_size=1)
    client_datasets = build_client_datasets(x_tr, y_tr, parts)
    report = partition_report(np.asarray(y_tr), parts, ds.num_classes)

    objs, rows_all = {}, []
    for method in cfg.selection.get("methods", ["scout_greedy"]):
        rows, _participation, objs_m = run_unit(
            method, cfg, scn, g, client_datasets, x_te, y_te, ds.input_shape, ds.num_classes,
            seed, runs_root=runs_root, tag=tag, point=point)
        for r in rows:
            r2 = dict(r); r2["seed"] = seed; rows_all.append(r2)
        objs_m = dict(objs_m); objs_m["seed"] = int(seed)      # carry seed for paired-test alignment
        objs[method] = objs_m
    return objs, rows_all, report


_OBJ_KEYS = ["acc", "logdet", "crb", "agg_mse", "jain"]
_OBJ_DIRS = [1, 1, -1, -1, 1]      # +1 higher-better, -1 lower-better
_AGG_KEYS = ("acc", "best_acc", "logdet", "crb", "agg_mse", "jain", "energy", "round_s")


def run_bakeoff(cfg, ds, seeds, runs_root=None, tag="run", point="base"):
    """Run every method for every seed; return (per_method objectives, all rows, partition report).

    ``runs_root`` enables the resumable per-round JSON store: completed (point, method,
    seed) units are loaded and skipped; the process can be killed and re-run safely."""
    per_method = defaultdict(list)
    all_rows, report = [], None
    for seed in seeds:
        objs, rows, report = run_seed(cfg, ds, seed, runs_root=runs_root, tag=tag, point=point)
        all_rows.extend(rows)
        for m, o in objs.items():
            per_method[m].append(o)
    return per_method, all_rows, report


def aggregate_results(per_method):
    """Mean/std per method + Pareto (normalized volume, non-dominated mask) over the objectives."""
    methods = list(per_method)
    agg = {m: {k: (float(np.mean([o[k] for o in per_method[m]])),
                   float(np.std([o[k] for o in per_method[m]]))) for k in _AGG_KEYS}
           for m in methods}
    mat = np.array([[agg[m][k][0] for k in _OBJ_KEYS] for m in methods])
    norm = normalize_objectives(mat, _OBJ_DIRS)
    vol = per_method_volume(norm)
    nd = pareto_front(norm)
    pareto = {m: {"aggregate_volume": round(float(vol[i]), 4), "pareto_optimal": bool(nd[i])}
              for i, m in enumerate(methods)}
    return methods, agg, norm, vol, nd, pareto


def main() -> None:
    parser = argparse.ArgumentParser(description="SCOUT-FL multi-seed Pareto bake-off")
    parser.add_argument("--config", default="scout_fl/configs/fl_synthetic_small.yaml")
    parser.add_argument("--override", nargs="*", default=None)
    parser.add_argument("--quick", action="store_true", help="tiny fast smoke run")
    args = parser.parse_args()

    cfg = load_config(args.config, args.override)
    if args.quick:
        _apply_quick(cfg)
    device = resolve_device(cfg.fl.get("device", "auto"))
    print(f"[device] requested={cfg.fl.get('device', 'auto')} -> using {device} ({describe_device(device)})")
    _tuned = tune_backend(device, deterministic=bool(cfg.fl.get("deterministic", True)),
                          memory_fraction=cfg.fl.get("cuda_memory_fraction"))
    print(f"[device] {_tuned}")
    seeds = [int(s) for s in (cfg.get("seeds") or [int(cfg.get("seed", 0))])]
    if args.quick:
        seeds = seeds[:2]
    logger = RunLogger(cfg.get("output_dir", "outputs"), "fl_synthetic", seeds[0], to_plain(cfg))
    with logger.path("config_used.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(to_plain(cfg), fh, sort_keys=False)

    ds = load_fl_dataset(cfg.fl.dataset, root=cfg.fl.data_root, download=bool(cfg.fl.download))

    runs_root = cfg.get("runs_dir", "runs")                    # resumable per-round JSON store
    tag = str(cfg.get("experiment", "fl_synthetic"))
    print(f"[runs] resumable store: {runs_root}/{tag}/base/  (re-run to resume; delete to recompute)")
    per_method, all_rows, report = run_bakeoff(cfg, ds, seeds, runs_root=runs_root, tag=tag, point="base")
    methods, agg, norm, vol, nd, pareto = aggregate_results(per_method)

    logger.save_csv("metrics.csv", _subset(all_rows, list(all_rows[0].keys())))
    logger.save_json("summary.json", {"seeds": seeds, "aggregate": agg, "pareto": pareto,
                                       "set_hypervolume": round(float(hypervolume(norm)), 4)})
    logger.save_json("partition.json", report)
    logger.save_json("per_seed.json", {m: per_method[m] for m in methods})  # for analysis/stats.py
    _print_bakeoff(logger, cfg, report, methods, agg, pareto, seeds)
    _decide_scout(methods, agg, pareto, vol)
    _maybe_stats(logger, methods, per_method)
    _maybe_plot(cfg, logger, methods, agg, norm, nd)


def _subset(rows, cols):
    return [{c: (str(r[c]) if c == "selected" else r.get(c)) for c in cols} for r in rows]


def _print_bakeoff(logger, cfg, report, methods, agg, pareto, seeds):
    print("\n=== SCOUT-FL bake-off (multi-seed, Pareto) ===")
    print(f"run dir: {logger.dir}")
    print(f"dataset={cfg.fl.dataset} model={cfg.fl.model} non_iid={cfg.fl.non_iid} "
          f"layout={cfg.geometry.get('layout', 'random')} | K={cfg.network.num_clients} "
          f"budget={cfg.network.budget} rounds={cfg.fl.rounds} seeds={seeds}")
    print(f"partition top-class-fraction={report['mean_top_class_fraction']:.3f}\n")
    print(f"  {'method':>13} | {'acc':>13} | {'logdet↑':>14} | {'CRB↓':>15} | "
          f"{'Jain↑':>13} | {'aggVol↑':>7} | {'Pareto':>6}")
    for m in methods:
        a = agg[m]
        print(f"  {m:>13} | {a['acc'][0]:.3f}±{a['acc'][1]:.3f} | "
              f"{a['logdet'][0]:8.2f}±{a['logdet'][1]:4.2f} | {a['crb'][0]:8.3f}±{a['crb'][1]:5.3f} | "
              f"{a['jain'][0]:.3f}±{a['jain'][1]:.3f} | {pareto[m]['aggregate_volume']:>7} | "
              f"{('  ✓' if pareto[m]['pareto_optimal'] else '  ·'):>6}")
    print("\naggVol = MEAN of min-max-normalized (acc, logdet, -CRB, -MSE, Jain); higher=all-round "
          "better. Pareto ✓ = non-dominated across those objectives. (Read per-axis too.)")


def _decide_scout(methods, agg, pareto, vol):
    idx = {m: i for i, m in enumerate(methods)}
    scout = [m for m in ("scout_greedy", "scout_v2") if m in idx]
    base = [m for m in ("random", "snr_only", "loss", "fedavg_iscc", "fixed_weighted") if m in idx]
    if not scout or not base:
        print("\n[decision] insufficient methods present to judge SCOUT vs baselines.")
        return
    best_scout = max(scout, key=lambda m: vol[idx[m]])
    best_base = max(base, key=lambda m: vol[idx[m]])
    margin = vol[idx[best_scout]] - vol[idx[best_base]]
    nd_scout = any(pareto[m]["pareto_optimal"] for m in scout)
    print(f"\n[decision] best SCOUT={best_scout} (aggVol {vol[idx[best_scout]]:.3f}) vs "
          f"best baseline={best_base} (aggVol {vol[idx[best_base]]:.3f}); margin {margin:+.3f}; "
          f"SCOUT Pareto-optimal: {nd_scout}.")
    if nd_scout and margin >= 0.05:
        print("[decision] -> SCOUT shows a CLEAR aggregate advantage: VIABLE (keep).")
    elif nd_scout and margin >= 0.0:
        print("[decision] -> SCOUT competitive but margin small: MARGINAL (needs full baselines + "
              "more seeds).")
    else:
        print("[decision] -> SCOUT does NOT clearly improve the aggregate: recommend SKIPPING SCOUT ")
    print("NOTE: heuristic call on the current (partial) baseline set + small run; the final "
          "decision needs the full high-fidelity baselines and a longer multi-seed sweep.")


def _maybe_stats(logger, methods, per_method):
    """Run the Test-E statistical report (mean±std, CI, paired t / Wilcoxon, Friedman+Nemenyi)."""
    from scout_fl.analysis.stats import format_report, statistical_report
    n_seeds = min((len(per_method[m]) for m in methods), default=0)
    if n_seeds < 2:
        print("\n[stats] only one seed — skipping significance tests (run >=2 seeds, campaign target >=5).")
        return
    reference = methods[0]
    report = statistical_report({m: per_method[m] for m in methods}, reference=reference)
    logger.save_json("stats_report.json", report)
    print("\n" + format_report(report))
    if n_seeds < 5:
        print(f"[stats] NOTE: {n_seeds} seeds — under-powered; the campaign target is >=5 seeds.")



def _maybe_plot(cfg, logger, methods, agg, norm, nd):
    if not cfg.get("logging", {}).get("save_plots", True):
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    accs = [agg[m]["acc"][0] for m in methods]
    lds = [agg[m]["logdet"][0] for m in methods]
    for i, m in enumerate(methods):
        ax1.scatter(accs[i], lds[i], s=90 if nd[i] else 40, marker="*" if nd[i] else "o")
        ax1.annotate(m, (accs[i], lds[i]), fontsize=7)
    ax1.set_xlabel("test accuracy"); ax1.set_ylabel("log-det coverage-diversity")
    ax1.set_title("accuracy vs sensing (★ = Pareto-optimal)")
    ax2.bar(methods, per_method_volume(norm), color="#4C72B0")
    ax2.set_ylabel("mean normalized score"); ax2.set_title("All-round score (higher better)")
    ax2.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(logger.path("plots", "bakeoff.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
