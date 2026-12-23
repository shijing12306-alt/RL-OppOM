"""Factorized, masked dual-clip PPO for joint power derating and maintenance."""

from __future__ import annotations

import os

# -------------------------------------------------------------------------
# Runtime guards for Windows/Conda environments.
# These variables must be set before importing numpy / torch / matplotlib.
# They prevent the common "libiomp5md.dll already initialized" crash and
# force a non-GUI matplotlib backend, avoiding QThreadStorage errors after
# figure generation.
# -------------------------------------------------------------------------
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import math
import time
import random
import importlib.util
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

try:
    torch.set_num_threads(1)
except Exception:
    pass


# =========================================================
# 1. Configuration
# =========================================================
@dataclass
class PPOConfig:
    # Paths
    env_file_path: str = ""  # replace with v57 env if saved under another name
    save_dir: str = ''

    # Unified post-processing/plotting interface
    plot_script_path: str = ''
    cbm_daily_path: str = ''
    oppm_daily_path: str = ''
    plot_outdir: str = ''
    generate_internal_algorithm_figures: bool = True

    # Reproducibility
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Environment
    horizon_days: int = 6935
    num_envs: int = 4
    rollout_steps: int = 256

    # Training
    total_updates: int = 1200
    ppo_epochs: int = 4
    minibatch_size: int = 256
    learning_rate: float = 0.0001
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.15
    value_clip_coef: float = 0.15
    value_loss_coef: float = 0.5
    entropy_coef_start: float = 0.022
    entropy_coef_end: float = 0.004
    max_grad_norm: float = 0.5
    target_kl: float = 0.015

    # Lightweight PPO improvements for long-horizon maintenance learning.
    # Dual-clip stabilizes updates for large negative advantages caused by
    # rare CM/near-failure events; Huber value loss reduces critic sensitivity
    # to heavy-tailed lifecycle costs.  These are algorithmic stabilizers, not
    # maintenance-count targets.
    use_dual_clip_ppo: bool = True
    dual_clip_coef: float = 3.0
    use_huber_value_loss: bool = True
    value_huber_delta: float = 10.0
    use_layer_norm_encoder: bool = True

    # Network
    hidden_dim_1: int = 256
    hidden_dim_2: int = 128

    # Applied-Energy-style OppOM reward:
    # r_t = (G_op - w_m C_M - w_r P_rel - w_cm P_CM - w_sw C_switch
    #        + w_delta B_risk_reduction - P_invalid) / reward_scale_CNY
    # De-rating revenue loss is not subtracted again because it is already
    # reflected in G_op.
    reward_weight_generation: float = 1.0
    reward_weight_maintenance: float = 1.2
    reward_weight_reliability: float = 1.55
    reward_weight_corrective: float = 4.5
    reward_weight_derating_switch: float = 1.0
    reward_weight_risk_reduction_credit: float = 0.2
    reward_weight_derating_load_credit: float = 0.25
    # v25/v53: dense hazard-based expected failure-risk cost from the environment.
    # This is a continuous risk utility, not a behavior-count target.
    reward_weight_expected_failure: float = 2.0
    # v27/v55: soft autonomous maintenance-frequency regularization from environment.
    # It is an economic soft penalty, not an action-count target or hard mask.
    reward_weight_maintenance_frequency: float = 1.8
    # v30/v56: soft de-rating regularization from the environment.
    # This discourages routine mild/deep curtailment while keeping DR available
    # as an autonomous risk-control action.
    reward_weight_derating_soft_penalty: float = 1.0
    derating_load_credit_CNY: float = 50000.0
    reward_scale_CNY: float = 100000.0

    # Reliability utility thresholds aligned with v46 env.
    R_ref: float = 0.6
    R_risk: float = 0.35
    R_failure: float = 0.01

    # Reliability penalties for bottleneck reliability. Warning-zone pressure
    # is moderate to make preventive actions learnable; severe-risk pressure is
    # strong enough to avoid relying on corrective maintenance.
    reliability_warning_beta_CNY: float = 60000.0
    reliability_risk_beta_CNY: float = 8000000.0

    # v25: use v53 dense expected failure risk; avoid double-counting event disutility.
    # These are not behavior-count targets.  They are utility/cost terms that
    # make reliability close to R_failure and unplanned corrective events
    # economically undesirable, so PPO can learn preventive replacement.
    near_failure_threshold: float = 0.12
    near_failure_barrier_beta_CNY: float = 1200000.0
    corrective_event_disutility_CNY: float = 0.0

    reward_clip_low: float = -120.0
    reward_clip_high: float = 30.0

    # Backward-compatible logging only.
    maintenance_cost_norm_CNY: float = 2400000.0

    # Evaluation and snapshot selection
    eval_interval_updates: int = 20
    eval_episodes: int = 5
    best_score_mode: str = 'paper_hard_safe'
    best_selection_start_update: int = 40
    # v57 paper-facing best-snapshot selector.
    # The selected snapshot should satisfy the manuscript logic: zero/near-zero
    # failures, limited high-risk exposure, limited maintenance frequency and
    # limited de-rating, while maximizing lifecycle profit.
    paper_high_risk_soft_limit_days: float = 100.0
    paper_derating_soft_limit_days: float = 150.0
    paper_deep_derating_soft_limit_days: float = 30.0
    paper_pm_soft_limit_windows: float = 60.0
    paper_failure_penalty_CNY: float = 12000000.0
    paper_high_risk_excess_penalty_CNY_per_day: float = 20000.0
    paper_pm_excess_penalty_CNY_per_window: float = 70000.0
    paper_derating_excess_penalty_CNY_per_day: float = 5000.0
    paper_deep_derating_excess_penalty_CNY_per_day: float = 80000.0
    # v58 hard-safe model-selection constraints. These are used only for
    # selecting the reported best checkpoint; they do not change the environment
    # transition dynamics and do not impose action-count targets during rollout.
    paper_failure_hard_limit: float = 0.0
    paper_high_risk_hard_limit_days: float = 150.0
    paper_deep_derating_hard_limit_days: float = 120.0
    paper_min_reliability_hard_limit: float = 0.05

    # Training-only health-state randomization.
    # The uploaded training log showed that planned maintenance masks were
    # available in only a few percent of rollout states.  This option exposes
    # the policy to warning/severe health states during training only, while
    # evaluation still starts from the normal new-turbine initial condition.
    train_randomized_initial_health: bool = True
    train_randomized_initial_health_prob: float = 0.85
    train_randomized_bottleneck_only_prob: float = 0.7
    train_randomized_warning_prob: float = 0.45
    train_randomized_severe_prob: float = 0.4

    # Training-only operation exploration. Evaluation remains greedy.
    operation_exploration_start: float = 0.035
    operation_exploration_end: float = 0.003
    operation_exploration_decay_updates: int = 500
    operation_explore_mild_prob: float = 0.97
    operation_explore_deep_prob: float = 0.008

    # Training-only maintenance exploration, applied only when the physical
    # action mask exposes valid maintenance actions.
    maintenance_exploration_start: float = 0.28
    maintenance_exploration_end: float = 0.06
    maintenance_exploration_decay_updates: int = 500
    # When both minor and major maintenance are physically feasible, training
    # exploration should not overwhelmingly prefer minor repair.  This remains
    # exploration only; greedy evaluation is still learned policy selection.
    maintenance_explore_minor_prob_when_major_available: float = 0.3

    # Early stopping / best-policy protection.
    # v15 often reached its best OppOM policy around update 200 and then
    # degraded toward no-maintenance collapse.  Early stopping protects the
    # best learned policy while final evaluation still restores the best
    # checkpoint.
    early_stop_enabled: bool = True
    early_stop_min_update: int = 650
    early_stop_patience_evals: int = 16
    early_stop_min_delta: float = 0.0001

    # Paper-aligned OppOM action logic:
    # the Applied Energy reference defines de-rating as mutually exclusive with
    # maintenance on the same decision day.  The v50 environment still exposes
    # joint actions for experimentation; this PPO mask disables them so that DR
    # is learned as an operation-only preventive measure, while PM/CM are
    # maintenance actions under normal operation.
    paper_exclusive_derating_maintenance: bool = False

    # Conditional OppOM reward constants.  DR is rewarded mainly in the warning
    # health region and under high load.  Severe bottleneck states should be
    # resolved by maintenance, not by DR-only.
    severe_unresolved_penalty_CNY: float = 800000.0
    severe_repair_credit_CNY: float = 400000.0
    warning_repair_credit_CNY: float = 50000.0
    bottleneck_improvement_credit_CNY: float = 150000.0
    deep_derating_penalty_CNY: float = 1500000.0
    mild_derating_preference_credit_CNY: float = 30000.0
    joint_oppom_credit_CNY: float = 0.0

    # v51 pending-maintenance OppOM reward constants.
    # These terms make de-rating useful as a waiting/coordination action,
    # not merely as same-day DR+PM.  The environment logs the corresponding
    # fields, and PPO uses them in compute_learning_reward().
    pending_activation_credit_CNY: float = 20000.0
    pending_waiting_credit_CNY: float = 10000.0
    pending_pm_resolution_credit_CNY: float = 100000.0
    cross_day_oppom_credit_CNY: float = 150000.0
    pending_cm_failure_penalty_CNY: float = 0.0
    severe_continue_penalty_weight: float = 2.0
    pending_expire_penalty_weight: float = 0.0
    pm_available_severe_continue_extra_CNY: float = 1200000.0
    bottleneck_component_match_credit_CNY: float = 200000.0

    # Contextual joint-action mask: Applied Energy discusses four action
    # categories, including both action.  v19 enables DR+maintenance only when
    # it is physically/operationally meaningful.
    contextual_joint_action_mask: bool = False
    joint_mask_allow_low_revenue: bool = True
    joint_mask_load_threshold: float = 0.65
    joint_mask_wind_threshold: float = 12.0

    # Self-learning model selection:
    # No DR-day, PM-count, CM-count, or high-risk-day target is imposed.
    # The best snapshot is selected by the same evaluation utility used for
    # policy learning, averaged over eval_episodes. Cross-day OppOM indicators
    # are logged for interpretation but are not used as count constraints.


# =========================================================
# 2. General utilities
# =========================================================
def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def finite_float(x: Any, default: float = 0.0) -> float:
    try:
        y = float(x)
        if math.isfinite(y):
            return y
    except Exception:
        pass
    return float(default)


def load_env_module(env_file_path: str):
    path = Path(env_file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Environment file not found:\n{path}\n"
            f"请确认 v55 环境代码已复制到该路径。"
        )
    spec = importlib.util.spec_from_file_location("rl_oppm_env_v53", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_env(env_mod, seed: int, horizon_days: int):
    if hasattr(env_mod, "load_daily_environment"):
        env_df = env_mod.load_daily_environment(horizon_days=horizon_days, seed=seed)
    else:
        env_df = None

    component_params = getattr(env_mod, "COMPONENT_PARAMS", None)

    return env_mod.WindTurbineMaintenanceEnv(
        env_df=env_df,
        component_params=component_params,
        horizon_days=horizon_days,
        seed=seed,
    )


def _age_from_reliability_value(R: float, eta: float, beta: float) -> float:
    R = float(np.clip(R, 1.0e-6, 0.999999))
    return float(eta * ((-math.log(R)) ** (1.0 / max(beta, 1.0e-12))))


def apply_training_initial_health_randomization(env, cfg: PPOConfig, rng: np.random.Generator) -> None:
    """Randomize initial component health during PPO training only.

    This does not impose a maintenance rule.  It only solves a sampling problem:
    full-lifecycle episodes begin mostly healthy, so the policy rarely observes
    valid repair masks in short rollouts.  Evaluation is never randomized.
    """
    if not getattr(cfg, "train_randomized_initial_health", False):
        return
    if float(rng.random()) > float(cfg.train_randomized_initial_health_prob):
        return
    if not hasattr(env, "components") or not hasattr(env, "component_params"):
        return
    if not hasattr(env, "age_irr") or not hasattr(env, "age_rep"):
        return

    comps = list(env.components)
    if not comps:
        return

    bottleneck = str(rng.choice(comps))
    mode_u = float(rng.random())
    if mode_u < float(cfg.train_randomized_warning_prob):
        mode = "warning"
    elif mode_u < float(cfg.train_randomized_warning_prob) + float(cfg.train_randomized_severe_prob):
        mode = "severe"
    else:
        mode = "mixed"

    bottleneck_only = float(rng.random()) < float(cfg.train_randomized_bottleneck_only_prob)

    for comp in comps:
        p = env.component_params[comp]
        if comp == bottleneck:
            if mode == "warning":
                target_R = float(rng.uniform(cfg.R_risk + 0.03, min(0.82, cfg.R_ref + 0.18)))
            elif mode == "severe":
                target_R = float(rng.uniform(max(cfg.R_failure + 0.03, 0.05), cfg.R_risk + 0.06))
            else:
                target_R = float(rng.uniform(0.35, 0.85))
        else:
            if bottleneck_only:
                target_R = float(rng.uniform(0.68, 0.98))
            else:
                target_R = float(rng.uniform(0.45, 0.95))

        age = _age_from_reliability_value(target_R, float(p["eta"]), float(p["beta"]))
        irr_share = float(rng.uniform(0.30, 0.45))
        env.age_irr[comp] = age * irr_share
        env.age_rep[comp] = age * (1.0 - irr_share)

    # Ensure reset state is operational and accounting counters remain clean.
    if hasattr(env, "downtime_remaining"):
        env.downtime_remaining = 0
    if hasattr(env, "downtime_type"):
        env.downtime_type = ""


def training_reset_env(env, cfg: PPOConfig, rng: np.random.Generator):
    obs = env.reset()
    apply_training_initial_health_randomization(env, cfg, rng)
    if hasattr(env, "_get_obs"):
        obs = env._get_obs()
    return obs


def linear_decay_value(start: float, end: float, step: int, decay_steps: int) -> float:
    if decay_steps <= 0:
        return float(end)
    frac = min(max(float(step) / float(decay_steps), 0.0), 1.0)
    return float(start + frac * (end - start))


def apply_training_action_exploration(
    actions: np.ndarray,
    masks: np.ndarray,
    cfg: PPOConfig,
    update: int,
    rngs: List[np.random.Generator],
) -> np.ndarray:
    """Structured exploration used only during PPO rollout collection."""
    acts = np.asarray(actions, dtype=np.int64).copy()
    masks = np.asarray(masks, dtype=np.float32)

    p_op = linear_decay_value(
        cfg.operation_exploration_start,
        cfg.operation_exploration_end,
        update,
        cfg.operation_exploration_decay_updates,
    )
    p_m = linear_decay_value(
        cfg.maintenance_exploration_start,
        cfg.maintenance_exploration_end,
        update,
        cfg.maintenance_exploration_decay_updates,
    )

    for i in range(len(acts)):
        if masks[i].shape[0] != 93:
            continue
        rng = rngs[i]
        mask = masks[i]

        if float(rng.random()) < p_op:
            maint_id = int(acts[i] % 31)
            op_id = 1 if float(rng.random()) < cfg.operation_explore_mild_prob else 2
            cand = op_id * 31 + maint_id
            if mask[cand] > 0.5:
                acts[i] = cand
            else:
                cand = op_id * 31
                if mask[cand] > 0.5:
                    acts[i] = cand

        if float(rng.random()) < p_m:
            # v19 allows contextual joint DR+repair.  Maintenance exploration
            # keeps the current operation branch if its repair actions are valid;
            # otherwise it falls back to normal-operation repair actions.
            op_id = int(acts[i] // 31)
            base = op_id * 31
            if mask.shape[0] == 93:
                branch_ids = np.arange(base + 1, min(base + 31, 93))
                if branch_ids.size == 0 or np.asarray(mask[branch_ids] > 0.5).sum() <= 0:
                    base = 0

            minor_ids = np.arange(base + 1, base + 16)
            major_ids = np.arange(base + 16, base + 31)
            valid_minor = minor_ids[mask[minor_ids] > 0.5]
            valid_major = major_ids[mask[major_ids] > 0.5]
            if len(valid_minor) > 0 and (
                len(valid_major) == 0
                or float(rng.random()) < float(getattr(cfg, "maintenance_explore_minor_prob_when_major_available", 0.45))
            ):
                acts[i] = int(rng.choice(valid_minor))
            elif len(valid_major) > 0:
                acts[i] = int(rng.choice(valid_major))

    return acts


def add_oppom_eval_metrics(summary: Dict[str, Any], daily_df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Add OppOM-specific operation/maintenance metrics to evaluation summary."""
    if daily_df is None or len(daily_df) == 0:
        return summary

    def s(name: str, default=0.0):
        if name in daily_df.columns:
            return pd.to_numeric(daily_df[name], errors="coerce").fillna(default)
        return pd.Series(np.full(len(daily_df), default), index=daily_df.index)

    executed = s("executed_action", 0).astype(int)
    op_id = s("operation_id", 0).astype(int)
    op_level = s("operation_level", 1.0)

    summary.update({
        "normal_operation_days": float((op_id == 0).sum()),
        "mild_derating_days": float((op_id == 1).sum()),
        "deep_derating_days": float((op_id == 2).sum()),
        "derating_days": float((op_id > 0).sum()),
        "non_action_days": float(((op_id == 0) & (executed == 0)).sum()),
        "derating_only_days": float(((op_id > 0) & (executed == 0)).sum()),
        "repair_only_days": float(((op_id == 0) & (executed > 0)).sum()),
        "both_operation_maintenance_days": float(((op_id > 0) & (executed > 0)).sum()),
        "mean_operation_level": float(op_level.mean()),
        "derating_revenue_loss_CNY": float(s("derating_revenue_loss_CNY", 0.0).sum()),
        "derating_switch_cost_CNY": float(s("derating_switch_cost_CNY", 0.0).sum()),
        "minor_selected_components": float(s("num_selected_minor", 0).sum()),
        "major_selected_components": float(s("num_selected_major", 0).sum()),
        "opportunity_minor_components": float(s("num_selected_opportunity_minor", 0).sum()),
        "internal_opportunity_minor_components": float(s("num_selected_internal_opportunity_minor", 0).sum()),
        "pending_maintenance_activation_days": float(s("pending_maintenance_activated_today", 0).sum()),
        "pending_maintenance_pm_resolution_days": float(s("pending_maintenance_resolved_by_pm_today", 0).sum()),
        "pending_maintenance_target_match_days": float(s("pending_maintenance_resolved_target_match_today", 0).sum()),
        "pending_maintenance_failed_to_cm_days": float(s("pending_maintenance_failed_to_cm_today", 0).sum()),
        "pending_maintenance_expired_days": float(s("pending_maintenance_expired_today", 0).sum()),
        "cross_day_oppom_coupling_days": float(s("cross_day_oppom_coupling_today", 0).sum()),
        "severe_continue_with_pm_available_days": float(s("severe_continue_with_pm_available", 0).sum()),
        "severe_continue_with_major_available_days": float(s("severe_continue_with_major_available", 0).sum()),
        "severe_continue_penalty_CNY": float(s("severe_continue_penalty_CNY", 0.0).sum()),
        "pending_expire_penalty_CNY": float(s("pending_expire_penalty_CNY", 0.0).sum()),
        "v51_env_extra_penalty_CNY": float(s("v51_env_extra_penalty_CNY", 0.0).sum()),
        "maintenance_frequency_penalty_CNY": float(s("maintenance_frequency_penalty_CNY", 0.0).sum()),
        "mean_maintenance_frequency_penalty_CNY": float(s("maintenance_frequency_penalty_CNY", 0.0).mean()),
        "mean_derating_to_pm_lag_days": float(s("derating_to_pm_lag_days", 0).where(s("derating_to_pm_lag_days", 0) > 0).mean()) if float((s("derating_to_pm_lag_days", 0) > 0).sum()) > 0 else 0.0,
    })
    return summary


def get_env_action_dim(env) -> int:
    for name in ("action_space_n", "action_dim", "n_actions"):
        if hasattr(env, name):
            try:
                n = int(getattr(env, name))
                if n > 0:
                    return n
            except Exception:
                pass
    return 31


def _safe_env_risk_context(env) -> Dict[str, float]:
    """Read risk/load/opportunity context from the environment without mutation."""
    ctx = {
        "Rb": 1.0,
        "warning": 0.0,
        "severe": 0.0,
        "high_load": 0.0,
        "low_revenue": 0.0,
    }
    try:
        if hasattr(env, "_all_R"):
            r_dict = env._all_R()
            vals = [float(v) for v in r_dict.values()]
            if vals:
                ctx["Rb"] = float(min(vals))
    except Exception:
        pass

    try:
        row = env._get_row() if hasattr(env, "_get_row") else {}
        load_index = float(row.get("load_index", 0.0))
        wind = float(row.get("wind_speed_mps", row.get("wind_speed", 0.0)))
        ctx["high_load"] = float(load_index >= 0.65 or wind >= 12.0)
        if hasattr(env, "_potential_revenue_from_row") and hasattr(env, "_low_revenue_threshold_cache"):
            rev = float(env._potential_revenue_from_row(row))
            ctx["low_revenue"] = float(rev <= float(env._low_revenue_threshold_cache))
    except Exception:
        pass

    ctx["warning"] = float(0.35 < ctx["Rb"] < 0.60)
    ctx["severe"] = float(ctx["Rb"] <= 0.35)
    return ctx


def apply_applied_energy_contextual_oppom_mask(mask: np.ndarray, env=None, cfg: Optional[PPOConfig] = None) -> np.ndarray:
    """Contextual action mask for Applied-Energy-style OppOM.

    v18's strict exclusion of same-day DR+maintenance made the policy collapse
    to deep-DR-only.  v19 restores the four action categories discussed in the
    Applied Energy result analysis:
        non-action,
        de-rating only,
        repair only,
        both action.

    To avoid arbitrary joint actions, DR+maintenance is enabled only in
    warning/severe/high-load/low-revenue states.  Deep DR is additionally
    restricted to high-load or severe contexts.
    """
    out = np.asarray(mask, dtype=np.float32).copy()
    if out.shape[0] != 93:
        return out
    if cfg is None or not bool(getattr(cfg, "contextual_joint_action_mask", True)):
        return out

    ctx = _safe_env_risk_context(env) if env is not None else {}
    warning = bool(ctx.get("warning", 0.0) > 0.5)
    severe = bool(ctx.get("severe", 0.0) > 0.5)
    high_load = bool(ctx.get("high_load", 0.0) > 0.5)
    low_revenue = bool(ctx.get("low_revenue", 0.0) > 0.5)

    allow_mild_dr = warning or severe or high_load or low_revenue
    allow_deep_dr = severe or high_load

    # Operation-only DR.
    if not allow_mild_dr:
        out[31] = 0.0
    if not allow_deep_dr:
        out[62] = 0.0

    # Mild DR + maintenance: allowed when operation/maintenance coordination is meaningful.
    allow_mild_joint = warning or severe or high_load or (low_revenue and bool(getattr(cfg, "joint_mask_allow_low_revenue", True)))
    if not allow_mild_joint:
        out[32:62] = 0.0

    # Deep DR + maintenance: only under severe/high-load contexts.
    allow_deep_joint = severe or high_load
    if not allow_deep_joint:
        out[63:93] = 0.0

    if out.sum() <= 0.0:
        out[:] = 0.0
        out[0] = 1.0
    return out


def get_action_mask(env, cfg: Optional[PPOConfig] = None) -> np.ndarray:
    if hasattr(env, "get_action_mask"):
        mask = np.asarray(env.get_action_mask(), dtype=np.float32)
    elif hasattr(env, "get_valid_action_mask"):
        mask = np.asarray(env.get_valid_action_mask(), dtype=np.float32)
    else:
        mask = np.ones(get_env_action_dim(env), dtype=np.float32)

    expected_dim = get_env_action_dim(env)
    if mask.shape[0] != expected_dim:
        raise ValueError(f"Action mask length must be {expected_dim}, got shape={mask.shape}, mask={mask}")

    if not np.isfinite(mask).all():
        mask = np.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0)

    mask = (mask > 0.5).astype(np.float32)
    mask = apply_applied_energy_contextual_oppom_mask(mask, env=env, cfg=cfg)

    if mask.sum() <= 0.0:
        mask = np.zeros(expected_dim, dtype=np.float32)
        mask[0] = 1.0
    return mask


def safe_action_from_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked_logits = logits.masked_fill(mask <= 0.5, -1.0e9)
    return torch.argmax(masked_logits, dim=-1)


def dual_clip_ppo_policy_loss(
    ratio: torch.Tensor,
    advantage: torch.Tensor,
    clip_coef: float,
    dual_clip_coef: float = 3.0,
) -> torch.Tensor:
    """Dual-Clip PPO surrogate for more stable negative-advantage updates.

    Standard PPO uses min(r*A, clip(r)*A).  Under rare large negative events
    such as CM, very negative advantages may produce unstable updates.
    Dual-clip bounds the negative-advantage surrogate by c*A, where c>1.
    This does not add maintenance rules; it only stabilizes policy-gradient
    optimization.
    """
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
    surrogate_1 = ratio * advantage
    surrogate_2 = clipped_ratio * advantage
    surrogate = torch.min(surrogate_1, surrogate_2)
    if dual_clip_coef is not None and dual_clip_coef > 1.0:
        surrogate = torch.where(
            advantage < 0.0,
            torch.max(surrogate, dual_clip_coef * advantage),
            surrogate,
        )
    return -surrogate.mean()


# =========================================================
# 3. Energy-and-AI-style economic-risk learning reward
# =========================================================
def reliability_utility(r_value: float, cfg: PPOConfig) -> float:
    """Logging utility only.

    The learning reward below uses CNY-equivalent nonlinear risk penalties.
    This bounded utility is retained only for diagnostics and figures.
    """
    r = float(np.clip(r_value, cfg.R_failure, 1.0))
    warn = max(0.0, cfg.R_ref - r) / max(cfg.R_ref - cfg.R_risk, 1.0e-12)
    severe = max(0.0, cfg.R_risk - r) / max(cfg.R_risk - cfg.R_failure, 1.0e-12)
    u_r = 1.0 - 0.60 * (warn ** 2) - 1.40 * (severe ** 2)
    return float(np.clip(u_r, -1.0, 1.0))


def _count_csv_items(x: Any) -> int:
    if x is None:
        return 0
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return 0
    return len([v for v in s.split(",") if v.strip()])


def near_failure_barrier_CNY(r_value: float, cfg: PPOConfig) -> float:
    """Smooth barrier for reliability approaching the corrective threshold.

    This is a health-utility term, not a rule-based action constraint.  It
    discourages keeping the bottleneck component very close to R_failure, where
    the next degradation increment can trigger CM.  The penalty remains zero
    above near_failure_threshold and increases smoothly as R_t approaches
    R_failure.
    """
    r = float(np.clip(r_value, cfg.R_failure, 1.0))
    width = max(cfg.near_failure_threshold - cfg.R_failure, 1.0e-12)
    gap = max(0.0, cfg.near_failure_threshold - r) / width
    gap = float(np.clip(gap, 0.0, 1.0))
    return float(cfg.near_failure_barrier_beta_CNY * (gap ** 4))


def reliability_penalty_CNY(r_value: float, cfg: PPOConfig) -> float:
    """Normalized reliability-risk penalty with a light near-failure term.

    The warning and severe terms use normalized zone gaps.  v25 retains a smooth
    near-failure barrier so that reliability values very close to R_failure
    carry an additional health disutility before a CM event occurs.  This keeps
    the formulation self-learning: no required number of PM/CM/DR actions is
    imposed.
    """
    r = float(np.clip(r_value, cfg.R_failure, 1.0))
    warning_gap_norm = max(0.0, cfg.R_ref - r) / max(cfg.R_ref - cfg.R_risk, 1.0e-12)
    severe_gap_norm = max(0.0, cfg.R_risk - r) / max(cfg.R_risk - cfg.R_failure, 1.0e-12)
    return float(
        cfg.reliability_warning_beta_CNY * (warning_gap_norm ** 2)
        + cfg.reliability_risk_beta_CNY * (severe_gap_norm ** 2)
        + near_failure_barrier_CNY(r, cfg)
    )


def compute_learning_reward(info: Dict[str, Any], cfg: PPOConfig) -> Tuple[float, Dict[str, float]]:
    """Applied-Energy-style OppOM reward with contextual joint coordination.

    v19 corrects v18's deep-DR-only collapse:
    - mild DR is the default load-mitigation action in warning/high-load states;
    - deep DR is restricted and penalized unless clearly justified;
    - maintenance receives explicit bottleneck and reliability-improvement credit;
    - DR+maintenance receives an OppOM coordination credit when used in
      warning/severe/high-load/low-revenue states.
    """
    actual_revenue = finite_float(info.get("actual_revenue_CNY", info.get("generation_revenue_CNY", 0.0)), default=0.0)
    base_revenue = finite_float(
        info.get("base_revenue_CNY", info.get("potential_revenue_before_maintenance_CNY", max(actual_revenue, 0.0))),
        default=max(actual_revenue, 0.0),
    )
    base_revenue = max(base_revenue, 1.0e-12)
    U_g = float(np.clip(actual_revenue / base_revenue, 0.0, 1.0))
    generation_loss = max(0.0, base_revenue - actual_revenue)

    maintenance_cost = finite_float(info.get("maintenance_cost_CNY", info.get("maintenance_total_cost_CNY", 0.0)), default=0.0)
    derating_switch_cost = finite_float(info.get("derating_switch_cost_CNY", 0.0), default=0.0)
    derating_revenue_loss = finite_float(info.get("derating_revenue_loss_CNY", 0.0), default=0.0)

    r_before = finite_float(info.get("R_bottleneck_before", info.get("R_t_before", 1.0)), default=1.0)
    r_after_action = finite_float(info.get("R_bottleneck_after_action", info.get("R_t_after_action", r_before)), default=r_before)
    r_for_risk = finite_float(
        info.get("R_bottleneck_before_corrective",
                 info.get("R_t_before_corrective", info.get("R_bottleneck_after", info.get("R_t_after", r_after_action)))),
        default=r_after_action,
    )
    r_after = finite_float(info.get("R_bottleneck_after", info.get("R_t_after", r_for_risk)), default=r_for_risk)

    warning_need = float(np.clip((cfg.R_ref - r_before) / max(cfg.R_ref - cfg.R_risk, 1.0e-12), 0.0, 1.0))
    severe_need = float(np.clip((cfg.R_risk - r_before) / max(cfg.R_risk - cfg.R_failure, 1.0e-12), 0.0, 1.0))
    warning_zone = float(1.0 if (cfg.R_risk < r_before < cfg.R_ref) else 0.0)
    severe_zone = float(1.0 if r_before <= cfg.R_risk else 0.0)

    risk_before_penalty = reliability_penalty_CNY(r_before, cfg)
    risk_after_action_penalty = reliability_penalty_CNY(r_after_action, cfg)
    reliability_penalty = reliability_penalty_CNY(r_for_risk, cfg)
    risk_reduction_credit = max(0.0, risk_before_penalty - risk_after_action_penalty)

    num_corrective = int(finite_float(info.get("num_corrective_components", 0), default=0.0))
    forced_replacement_cost = finite_float(info.get("forced_replacement_cost_CNY", 0.0), default=0.0)
    failure_penalty = finite_float(info.get("failure_penalty_CNY", info.get("failure_penalty", 0.0)), default=0.0)
    corrective_legacy = finite_float(info.get("corrective_maintenance_cost_CNY", 0.0), default=0.0)
    corrective_cost = max(0.0, forced_replacement_cost) + max(0.0, failure_penalty)
    if corrective_cost <= 0.0:
        corrective_cost = corrective_legacy
    if corrective_cost <= 0.0 and num_corrective > 0:
        corrective_cost = 2.4e6 * float(num_corrective)

    corrective_event_disutility = float(cfg.corrective_event_disutility_CNY * float(num_corrective))
    corrective_cost += corrective_event_disutility

    # v25/v53: dense hazard-based expected failure-risk cost.
    # The v53 environment computes this after the daily transition, so a
    # planned repair reduces the signal immediately.  This provides a smooth
    # DBN/POMDP-like risk propagation term instead of relying only on sparse
    # corrective-maintenance events.
    expected_failure_risk_cost = max(
        0.0,
        finite_float(info.get("expected_failure_risk_cost_CNY", 0.0), default=0.0),
    )
    expected_failure_probability_sum = max(
        0.0,
        finite_float(info.get("expected_failure_probability_sum", 0.0), default=0.0),
    )

    # v55: soft maintenance-frequency penalty supplied by the environment.
    # This discourages over-maintenance without masking or forbidding actions.
    maintenance_frequency_penalty = max(
        0.0,
        finite_float(info.get("maintenance_frequency_penalty_CNY", 0.0), default=0.0),
    )

    # v30/v56: soft de-rating penalty supplied by the environment.
    # It discourages routine long-duration DR but does not hard-disable DR.
    soft_derating_penalty = max(
        0.0,
        finite_float(info.get("soft_derating_penalty_CNY", 0.0), default=0.0),
    )

    operation_id = int(finite_float(info.get("operation_id", 0), default=0.0))
    operation_level = finite_float(info.get("operation_level_effective", info.get("operation_level", 1.0)), default=1.0)
    derating_intensity = float(np.clip(1.0 - operation_level, 0.0, 0.5))
    executed_action = int(finite_float(info.get("executed_action", 0), default=0.0))
    has_pm = bool(executed_action > 0)
    has_derating = bool(derating_intensity > 1.0e-6)
    is_mild_derating = bool(operation_id == 1)
    is_deep_derating = bool(operation_id == 2)
    is_joint_action = bool(has_derating and has_pm)

    # v51 cross-day OppOM fields supplied by the pending-maintenance environment.
    pending_before = int(finite_float(info.get("pending_maintenance_flag_before", 0), default=0.0))
    pending_after = int(finite_float(info.get("pending_maintenance_flag_after", 0), default=0.0))
    pending_age_after = float(finite_float(info.get("pending_maintenance_age_days_after", 0), default=0.0))
    pending_activated_today = int(finite_float(info.get("pending_maintenance_activated_today", 0), default=0.0))
    pending_resolved_by_pm_today = int(finite_float(info.get("pending_maintenance_resolved_by_pm_today", 0), default=0.0))
    pending_failed_to_cm_today = int(finite_float(info.get("pending_maintenance_failed_to_cm_today", 0), default=0.0))
    pending_expired_today = int(finite_float(info.get("pending_maintenance_expired_today", 0), default=0.0))
    cross_day_oppom_today = int(finite_float(info.get("cross_day_oppom_coupling_today", 0), default=0.0))
    derating_to_pm_lag_days = float(finite_float(info.get("derating_to_pm_lag_days", 0), default=0.0))
    severe_continue_with_pm_available = int(finite_float(info.get("severe_continue_with_pm_available", 0), default=0.0))
    severe_continue_with_major_available = int(finite_float(info.get("severe_continue_with_major_available", 0), default=0.0))
    severe_continue_penalty_env = float(finite_float(info.get("severe_continue_penalty_CNY", 0.0), default=0.0))
    pending_expire_penalty_env = float(finite_float(info.get("pending_expire_penalty_CNY", 0.0), default=0.0))

    wind = finite_float(info.get("wind_speed_mps", info.get("wind_speed", np.nan)), default=np.nan)
    load_index = finite_float(info.get("load_index", np.nan), default=np.nan)
    if math.isfinite(load_index):
        load_score = float(np.clip(load_index / 0.70, 0.0, 2.0))
    elif math.isfinite(wind):
        load_score = float(np.clip((wind / 12.0) ** 2, 0.0, 2.0))
    else:
        load_score = 1.0
    high_load_need = float(np.clip((load_score - 0.75) / 0.75, 0.0, 1.0))

    # Mild DR should dominate warning/high-load mitigation.
    mild_dr_credit = 0.0
    deep_dr_credit = 0.0
    if is_mild_derating:
        mild_dr_credit = cfg.derating_load_credit_CNY * load_score * (0.90 * warning_need * max(warning_zone, 0.50) + 0.20 * severe_need)
        mild_dr_credit += cfg.mild_derating_preference_credit_CNY * max(warning_need, high_load_need)
    elif is_deep_derating:
        # Deep DR is a temporary severe/high-load control, not a routine action.
        deep_dr_credit = 0.35 * cfg.derating_load_credit_CNY * load_score * (0.50 * severe_need + 0.35 * high_load_need)

    derating_load_credit = mild_dr_credit + deep_dr_credit

    # Penalize deep DR unless severe/high-load justification is strong.
    deep_derating_penalty = 0.0
    if is_deep_derating:
        justification = float(np.clip(0.65 * severe_need + 0.35 * high_load_need, 0.0, 1.0))
        deep_derating_penalty = cfg.deep_derating_penalty_CNY * (1.0 - justification)

    bottleneck_improvement = max(0.0, r_after_action - r_before)
    bottleneck_action_credit = cfg.bottleneck_improvement_credit_CNY * bottleneck_improvement if has_pm else 0.0

    severe_repair_credit = cfg.severe_repair_credit_CNY * severe_need if has_pm else 0.0
    warning_repair_credit = cfg.warning_repair_credit_CNY * warning_need * max(warning_zone, 0.50) if has_pm else 0.0

    # Approximate bottleneck match from selected component strings if available.
    bottleneck_component_match_credit = 0.0
    if has_pm:
        selected_text = str(info.get("selected_minor_components", "")) + "|" + str(info.get("selected_major_components", "")) + "|" + str(info.get("action_component_subset", ""))
        bottleneck = str(info.get("bottleneck_component", ""))
        if bottleneck and bottleneck in selected_text:
            bottleneck_component_match_credit = cfg.bottleneck_component_match_credit_CNY * max(warning_need, severe_need)

    # OppOM coordination credit: both action is valuable only under meaningful
    # risk/load/opportunity contexts.
    joint_oppom_credit = 0.0
    if is_joint_action:
        low_revenue_flag = float(finite_float(info.get("low_revenue_flag", 0.0), default=0.0))
        context_need = float(np.clip(0.45 * warning_need + 0.45 * severe_need + 0.25 * high_load_need + 0.20 * low_revenue_flag, 0.0, 1.0))
        joint_oppom_credit = cfg.joint_oppom_credit_CNY * context_need

    if not has_pm:
        severe_unresolved_penalty = cfg.severe_unresolved_penalty_CNY * severe_need * (0.65 if has_derating else 1.0)
    else:
        severe_unresolved_penalty = 0.0

    healthy_lowload_derating_penalty = 0.0
    if has_derating and warning_need < 0.10 and severe_need < 0.05:
        healthy_lowload_derating_penalty = 1.2e5 * derating_intensity * max(0.0, 1.0 - min(load_score, 1.0))

    # v58: suppress non-severe deep de-rating. Deep DR is treated as a
    # short-duration emergency/load-protection action, not a routine substitute
    # for planned maintenance. The penalty is active in healthy and warning
    # states and becomes small only when severe reliability or high-load
    # conditions justify temporary protection.
    healthy_deep_derating_penalty = 0.0
    if is_deep_derating:
        if r_before > cfg.R_ref:
            healthy_deep_derating_penalty = 1.2e6 * min(1.0, (r_before - cfg.R_ref) / max(1.0 - cfg.R_ref, 1.0e-12))
        elif r_before > cfg.R_risk and high_load_need < 0.50:
            healthy_deep_derating_penalty = 6.0e5 * (r_before - cfg.R_risk) / max(cfg.R_ref - cfg.R_risk, 1.0e-12)

    # v51 pending-maintenance rewards/penalties.  Activation credit is modest;
    # the main positive signal is successful cross-day resolution by PM.
    pending_context_need = float(np.clip(0.55 * warning_need + 0.45 * severe_need + 0.20 * high_load_need, 0.0, 1.0))
    pending_activation_credit = cfg.pending_activation_credit_CNY * pending_context_need if pending_activated_today else 0.0
    pending_waiting_credit = 0.0
    if pending_after and has_derating and not has_pm and not pending_activated_today:
        # Small credit for keeping a risky component protected while waiting;
        # decays with age to prevent indefinite de-rating-only policies.
        age_factor = float(max(0.0, 1.0 - pending_age_after / 45.0))
        pending_waiting_credit = cfg.pending_waiting_credit_CNY * pending_context_need * age_factor

    pending_pm_resolution_credit = cfg.pending_pm_resolution_credit_CNY * max(0.50, pending_context_need) if pending_resolved_by_pm_today else 0.0
    cross_day_oppom_credit = 0.0
    if cross_day_oppom_today:
        lag_bonus = float(np.clip(derating_to_pm_lag_days / 30.0, 0.0, 1.0))
        cross_day_oppom_credit = cfg.cross_day_oppom_credit_CNY * (1.0 + 0.15 * lag_bonus)

    pending_cm_failure_penalty = cfg.pending_cm_failure_penalty_CNY * float(pending_failed_to_cm_today)
    severe_continue_penalty = cfg.severe_continue_penalty_weight * severe_continue_penalty_env
    pending_expire_penalty = cfg.pending_expire_penalty_weight * pending_expire_penalty_env
    if severe_continue_with_pm_available:
        # v58: if maintenance is physically available in a severe state, a
        # continue/de-rating-only decision should be expensive even when the
        # environment diagnostic field is zero.
        sev_extra_base = cfg.pm_available_severe_continue_extra_CNY * (1.50 if severe_continue_with_major_available else 1.00)
        severe_continue_penalty += sev_extra_base * max(severe_need, 0.25)

    invalid_action_penalty = finite_float(info.get("invalid_action_penalty_CNY", info.get("invalid_action_penalty", 0.0)), default=0.0)

    reward_raw_CNY = (
        cfg.reward_weight_generation * actual_revenue
        - cfg.reward_weight_maintenance * maintenance_cost
        - cfg.reward_weight_reliability * reliability_penalty
        - cfg.reward_weight_corrective * corrective_cost
        - cfg.reward_weight_expected_failure * expected_failure_risk_cost
        - cfg.reward_weight_maintenance_frequency * maintenance_frequency_penalty
        - cfg.reward_weight_derating_soft_penalty * soft_derating_penalty
        - cfg.reward_weight_derating_switch * derating_switch_cost
        + cfg.reward_weight_risk_reduction_credit * risk_reduction_credit
        + cfg.reward_weight_derating_load_credit * derating_load_credit
        + bottleneck_action_credit
        + bottleneck_component_match_credit
        + severe_repair_credit
        + warning_repair_credit
        + joint_oppom_credit
        + pending_activation_credit
        + pending_waiting_credit
        + pending_pm_resolution_credit
        + cross_day_oppom_credit
        - severe_unresolved_penalty
        - severe_continue_penalty
        - pending_expire_penalty
        - pending_cm_failure_penalty
        - deep_derating_penalty
        - healthy_lowload_derating_penalty
        - healthy_deep_derating_penalty
        - invalid_action_penalty
    )
    reward = reward_raw_CNY / max(cfg.reward_scale_CNY, 1.0)
    reward = float(np.clip(reward, cfg.reward_clip_low, cfg.reward_clip_high))

    U_m = float(1.0 - np.clip(maintenance_cost / max(cfg.maintenance_cost_norm_CNY, 1.0), 0.0, 1.0))
    U_r = float(reliability_utility(r_after, cfg))

    terms = {
        "U_generation": float(U_g),
        "U_maintenance": float(U_m),
        "U_reliability": float(U_r),
        "generation_loss_for_reward_CNY": float(generation_loss),
        "R_after_for_reward": float(r_after),
        "R_bottleneck_for_risk_reward": float(r_for_risk),
        "warning_need_for_reward": float(warning_need),
        "severe_need_for_reward": float(severe_need),
        "load_score_for_reward": float(load_score),
        "high_load_need_for_reward": float(high_load_need),
        "normalized_reliability_penalty_model": 1.0,
        "risk_before_penalty_for_reward_CNY": float(risk_before_penalty),
        "risk_after_action_penalty_for_reward_CNY": float(risk_after_action_penalty),
        "near_failure_barrier_for_reward_CNY": float(near_failure_barrier_CNY(r_for_risk, cfg)),
        "corrective_event_disutility_for_reward_CNY": float(corrective_event_disutility),
        "expected_failure_risk_cost_for_reward_CNY": float(expected_failure_risk_cost),
        "maintenance_frequency_penalty_for_reward_CNY": float(maintenance_frequency_penalty),
        "soft_derating_penalty_for_reward_CNY": float(soft_derating_penalty),
        "maintenance_frequency_weight_for_reward": float(cfg.reward_weight_maintenance_frequency),
        "expected_failure_probability_sum_for_reward": float(expected_failure_probability_sum),
        "risk_reduction_credit_for_reward_CNY": float(risk_reduction_credit),
        "bottleneck_action_credit_for_reward_CNY": float(bottleneck_action_credit),
        "bottleneck_component_match_credit_for_reward_CNY": float(bottleneck_component_match_credit),
        "joint_oppom_credit_for_reward_CNY": float(joint_oppom_credit),
        "pending_activation_credit_for_reward_CNY": float(pending_activation_credit),
        "pending_waiting_credit_for_reward_CNY": float(pending_waiting_credit),
        "pending_pm_resolution_credit_for_reward_CNY": float(pending_pm_resolution_credit),
        "cross_day_oppom_credit_for_reward_CNY": float(cross_day_oppom_credit),
        "pending_cm_failure_penalty_for_reward_CNY": float(pending_cm_failure_penalty),
        "severe_continue_penalty_for_reward_CNY": float(severe_continue_penalty),
        "pending_expire_penalty_for_reward_CNY": float(pending_expire_penalty),
        "pending_activated_today_for_reward": float(pending_activated_today),
        "pending_resolved_by_pm_today_for_reward": float(pending_resolved_by_pm_today),
        "pending_failed_to_cm_today_for_reward": float(pending_failed_to_cm_today),
        "pending_expired_today_for_reward": float(pending_expired_today),
        "cross_day_oppom_today_for_reward": float(cross_day_oppom_today),
        "derating_to_pm_lag_days_for_reward": float(derating_to_pm_lag_days),
        "severe_continue_with_pm_available_for_reward": float(severe_continue_with_pm_available),
        "severe_continue_with_major_available_for_reward": float(severe_continue_with_major_available),
        "severe_repair_credit_for_reward_CNY": float(severe_repair_credit),
        "warning_repair_credit_for_reward_CNY": float(warning_repair_credit),
        "severe_unresolved_penalty_for_reward_CNY": float(severe_unresolved_penalty),
        "deep_derating_penalty_for_reward_CNY": float(deep_derating_penalty),
        "healthy_lowload_derating_penalty_for_reward_CNY": float(healthy_lowload_derating_penalty),
        "healthy_deep_derating_penalty_for_reward_CNY": float(healthy_deep_derating_penalty),
        "derating_load_credit_for_reward_CNY": float(derating_load_credit),
        "mild_dr_credit_for_reward_CNY": float(mild_dr_credit),
        "deep_dr_credit_for_reward_CNY": float(deep_dr_credit),
        "mild_derating_preference_credit_for_reward_CNY": float(mild_dr_credit),
        "warning_dr_credit_for_reward_CNY": float(mild_dr_credit),
        "severe_dr_credit_for_reward_CNY": float(deep_dr_credit),
        "operation_level_for_reward": float(operation_level),
        "learning_reward": float(reward),
        "learning_reward_raw_CNY": float(reward_raw_CNY),
        "actual_revenue_for_reward_CNY": float(actual_revenue),
        "maintenance_cost_for_reward_CNY": float(maintenance_cost),
        "reliability_penalty_for_reward_CNY": float(reliability_penalty),
        "corrective_penalty_for_reward_CNY": float(corrective_cost),
        "expected_failure_weight_for_reward": float(cfg.reward_weight_expected_failure),
        "forced_replacement_cost_for_reward_CNY": float(forced_replacement_cost),
        "failure_penalty_for_reward_CNY": float(failure_penalty),
        "derating_switch_cost_for_reward_CNY": float(derating_switch_cost),
        "derating_revenue_loss_for_logging_CNY": float(derating_revenue_loss),
        "invalid_action_penalty_for_reward_CNY": float(invalid_action_penalty),
        "num_corrective_components_for_reward": float(num_corrective),
    }
    return reward, terms


# =========================================================
# 4. Actor-Critic model
# =========================================================


class MaskedActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int = 3, hidden1: int = 256, hidden2: int = 128):
        super().__init__()
        self.action_dim = int(action_dim)
        # v26: LayerNorm encoder improves PPO stability when observations mix
        # reliability, costs, wind/load, opportunity and risk-probability terms
        # with very different scales.
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.Tanh(),
            nn.Linear(hidden1, hidden2),
            nn.LayerNorm(hidden2),
            nn.Tanh(),
        )

        # For v50 RL-OppOM, factorize the policy into operation and
        # maintenance logits.  The final distribution is still a 93-action
        # masked categorical distribution, so the rest of PPO remains unchanged.
        if self.action_dim == 93:
            self.operation_head = nn.Linear(hidden2, 3)
            self.maintenance_head = nn.Linear(hidden2, 31)
            self.policy_head = None
        else:
            self.operation_head = None
            self.maintenance_head = None
            self.policy_head = nn.Linear(hidden2, self.action_dim)

        self.value_head = nn.Linear(hidden2, 1)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2.0))
                nn.init.constant_(module.bias, 0.0)

        if self.policy_head is not None:
            nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        if self.operation_head is not None:
            nn.init.orthogonal_(self.operation_head.weight, gain=0.01)
            # Conservative operation prior: normal operation is the default.
            # This prevents purely random de-rating at the beginning of training,
            # while the policy can still learn to use de-rating from reward.
            with torch.no_grad():
                self.operation_head.bias.copy_(torch.tensor([1.10, -0.10, -1.20], dtype=self.operation_head.bias.dtype))
        if self.maintenance_head is not None:
            nn.init.orthogonal_(self.maintenance_head.weight, gain=0.01)
            # v27: autonomous-learning initialization.  Start from a conservative
            # continue-biased maintenance policy so the early policy is inefficient
            # and improvement must be learned from risk/cost feedback, rather than
            # appearing as a random high-frequency-minor strategy.
            with torch.no_grad():
                self.maintenance_head.bias.fill_(-0.15)
                self.maintenance_head.bias[0] = 0.35

        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def _group_balance_logits(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Remove maintenance-subset cardinality bias without imposing rules."""
        action_dim = int(logits.shape[-1])
        balanced = logits.clone()
        eps = 1.0e-8

        if action_dim == 31:
            groups = [
                torch.arange(0, 1, device=logits.device),
                torch.arange(1, 16, device=logits.device),
                torch.arange(16, 31, device=logits.device),
            ]
        elif action_dim == 93:
            groups = []
            for op in range(3):
                base = 31 * op
                groups.append(torch.arange(base, base + 1, device=logits.device))
                groups.append(torch.arange(base + 1, base + 16, device=logits.device))
                groups.append(torch.arange(base + 16, base + 31, device=logits.device))
        else:
            return logits

        for idx in groups:
            valid_count = mask[:, idx].sum(dim=1, keepdim=True).clamp_min(1.0)
            balanced[:, idx] = balanced[:, idx] - torch.log(valid_count + eps)
        return balanced

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        z = self.encoder(obs)

        if self.action_dim == 93:
            op_logits = self.operation_head(z)                 # [B, 3]
            maint_logits = self.maintenance_head(z)            # [B, 31]
            joint_logits = op_logits.unsqueeze(-1) + maint_logits.unsqueeze(1)
            logits = joint_logits.reshape(-1, 93)
        else:
            logits = self.policy_head(z)

        logits = self._group_balance_logits(logits, mask)
        logits = logits.masked_fill(mask <= 0.5, -1.0e9)
        value = self.value_head(z).squeeze(-1)
        return logits, value

    def get_dist_value(self, obs: torch.Tensor, mask: torch.Tensor):
        logits, value = self.forward(obs, mask)
        dist = Categorical(logits=logits)
        return dist, value


class RunningMeanStd:
    """Running mean and variance normalizer for observations.

    This class is intentionally lightweight and NumPy-based.  It is saved into
    the PPO checkpoint through mean/var/count and restored for deterministic
    evaluation.
    """
    def __init__(self, shape, epsilon: float = 1.0e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return
        if x.ndim == 1:
            x = x.reshape(1, -1)

        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = float(x.shape[0])
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count: float) -> None:
        batch_mean = np.asarray(batch_mean, dtype=np.float64)
        batch_var = np.asarray(batch_var, dtype=np.float64)

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        if total_count <= 0:
            return

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        new_var = m_2 / total_count

        self.mean = new_mean
        self.var = np.maximum(new_var, 1.0e-12)
        self.count = float(total_count)

    def normalize(self, x, clip: float = 10.0):
        x = np.asarray(x, dtype=np.float32)
        y = (x - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1.0e-8)
        return np.clip(y, -clip, clip).astype(np.float32)



# =========================================================
# 6. Evaluation and summary
# =========================================================

def _to_numeric_col(df: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype="float64")


def _component_count_from_text(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        return pd.Series(0.0, index=df.index, dtype="float64")
    def _count(x: Any) -> float:
        if x is None:
            return 0.0
        try:
            if isinstance(x, float) and not math.isfinite(float(x)):
                return 0.0
        except Exception:
            pass
        s = str(x).strip()
        if s == "" or s.lower() in {"nan", "none", "null", "[]", "{}"}:
            return 0.0
        return float(len([v for v in s.split(",") if v.strip()]))
    return df[name].apply(_count).astype(float)


def standardize_ae_daily_interface(daily_df: pd.DataFrame, cfg: PPOConfig, strategy_name: str = "RL-OppOM") -> pd.DataFrame:
    """Normalize PPO daily trajectories to the same interface used by AE plotting code.

    This function does not change the simulation result.  It only adds robust
    aliases and cumulative fields so that Fig.4--Fig.10 plotting scripts can read
    the PPO output together with CBM and Rule-based OppM baselines.
    """
    out = daily_df.copy()
    if out.empty:
        return out

    out["policy"] = strategy_name
    out["policy_label"] = strategy_name
    out["strategy"] = strategy_name

    if "sim_day" not in out.columns:
        if "current_day" in out.columns:
            out["sim_day"] = _to_numeric_col(out, "current_day", 0.0)
        elif "current_step" in out.columns:
            out["sim_day"] = _to_numeric_col(out, "current_step", 0.0)
        else:
            out["sim_day"] = np.arange(len(out), dtype=float)
    out["sim_day"] = pd.to_numeric(out["sim_day"], errors="coerce")
    out["sim_day"] = out["sim_day"].fillna(pd.Series(np.arange(len(out), dtype=float), index=out.index)).astype(float)
    if "time_year" not in out.columns:
        out["time_year"] = out["sim_day"] / 365.0

    # Joint action aliases: v56 action_id = operation_id * 31 + maintenance_action_id.
    if "action_id" not in out.columns:
        if "policy_action" in out.columns:
            out["action_id"] = _to_numeric_col(out, "policy_action", 0.0).astype(int)
        elif "attempted_action" in out.columns:
            out["action_id"] = _to_numeric_col(out, "attempted_action", 0.0).astype(int)
        else:
            out["action_id"] = _to_numeric_col(out, "executed_action", 0.0).astype(int)
    out["action_id"] = pd.to_numeric(out["action_id"], errors="coerce").fillna(0).astype(int)
    if "operation_id" not in out.columns:
        out["operation_id"] = (out["action_id"] // 31).astype(int)
    else:
        out["operation_id"] = pd.to_numeric(out["operation_id"], errors="coerce").fillna(out["action_id"] // 31).astype(int)
    if "maintenance_action_id" not in out.columns:
        out["maintenance_action_id"] = (out["action_id"] % 31).astype(int)
    else:
        out["maintenance_action_id"] = pd.to_numeric(out["maintenance_action_id"], errors="coerce").fillna(out["action_id"] % 31).astype(int)

    if "is_derating_action" not in out.columns:
        out["is_derating_action"] = (out["operation_id"] > 0).astype(int)
    if "is_mild_derating_action" not in out.columns:
        out["is_mild_derating_action"] = (out["operation_id"] == 1).astype(int)
    if "is_deep_derating_action" not in out.columns:
        out["is_deep_derating_action"] = (out["operation_id"] == 2).astype(int)
    if "operation_level" not in out.columns:
        out["operation_level"] = np.select(
            [out["operation_id"] == 1, out["operation_id"] == 2],
            [0.9, 0.8],
            default=1.0,
        )

    # Component-selection counts for mechanism and reliability plots.
    if "num_selected_minor" not in out.columns:
        out["num_selected_minor"] = _component_count_from_text(out, "selected_minor_components")
    if "num_selected_major" not in out.columns:
        out["num_selected_major"] = _component_count_from_text(out, "selected_major_components")
    if "num_selected_opportunity_minor" not in out.columns:
        out["num_selected_opportunity_minor"] = _component_count_from_text(out, "selected_opportunity_minor_components")
    if "num_selected_internal_opportunity_minor" not in out.columns:
        out["num_selected_internal_opportunity_minor"] = _component_count_from_text(out, "selected_internal_opportunity_minor_components")
    if "num_selected_total" not in out.columns:
        out["num_selected_total"] = (
            _to_numeric_col(out, "num_selected_minor", 0.0)
            + _to_numeric_col(out, "num_selected_major", 0.0)
            + _to_numeric_col(out, "num_selected_opportunity_minor", 0.0)
            + _to_numeric_col(out, "num_selected_internal_opportunity_minor", 0.0)
        )

    # Reliability aliases.
    if "R_t" not in out.columns:
        for c in ["R_bottleneck", "R_min_component_after", "R_system_after", "R_system"]:
            if c in out.columns:
                out["R_t"] = pd.to_numeric(out[c], errors="coerce")
                break
    if "R_t" not in out.columns:
        out["R_t"] = np.nan
    if "R_t_before" not in out.columns:
        for c in ["R_bottleneck_before", "R_min_component_before", "R_system_before"]:
            if c in out.columns:
                out["R_t_before"] = pd.to_numeric(out[c], errors="coerce")
                break
    if "R_t_before" not in out.columns:
        out["R_t_before"] = out["R_t"]

    # Economic and energy aliases required by comparison plots.
    for c in [
        "base_energy_kWh", "actual_energy_kWh", "potential_energy_before_maintenance_kWh",
        "generation_revenue_CNY", "actual_revenue_CNY", "economic_profit_CNY",
        "planned_maintenance_cost_CNY", "forced_replacement_cost_CNY",
        "corrective_maintenance_cost_CNY", "maintenance_cost_CNY",
        "derating_revenue_loss_CNY", "downtime_revenue_loss_CNY", "health_revenue_loss_CNY",
        "derating_energy_loss_kWh", "downtime_energy_loss_kWh", "health_energy_loss_kWh",
        "expected_failure_risk_cost_CNY", "maintenance_frequency_penalty_CNY", "health_penalty_CNY",
    ]:
        if c not in out.columns:
            out[c] = 0.0
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)

    if out["actual_revenue_CNY"].abs().sum() <= 1.0e-9 and out["generation_revenue_CNY"].abs().sum() > 0:
        out["actual_revenue_CNY"] = out["generation_revenue_CNY"]
    if out["generation_revenue_CNY"].abs().sum() <= 1.0e-9 and out["actual_revenue_CNY"].abs().sum() > 0:
        out["generation_revenue_CNY"] = out["actual_revenue_CNY"]
    if out["base_energy_kWh"].abs().sum() <= 1.0e-9 and out["potential_energy_before_maintenance_kWh"].abs().sum() > 0:
        out["base_energy_kWh"] = out["potential_energy_before_maintenance_kWh"]

    # v57 plotting-interface safety: reconcile energy-loss components.
    # This keeps old logs and new v57 logs consistent for Fig.8/Fig.9.
    total_loss_e = (out["base_energy_kWh"] - out["actual_energy_kWh"]).clip(lower=0.0)
    downtime_flag = pd.Series(False, index=out.index)
    if "in_downtime_today" in out.columns:
        downtime_flag = downtime_flag | (pd.to_numeric(out["in_downtime_today"], errors="coerce").fillna(0) > 0.5)
    if "fault_outage_today" in out.columns:
        downtime_flag = downtime_flag | (pd.to_numeric(out["fault_outage_today"], errors="coerce").fillna(0) > 0.5)

    corrected_downtime_e = total_loss_e.where(downtime_flag, 0.0)
    corrected_derating_e = out["derating_energy_loss_kWh"].where(~downtime_flag, 0.0).clip(lower=0.0)
    corrected_derating_e = np.minimum(corrected_derating_e, (total_loss_e - corrected_downtime_e).clip(lower=0.0))
    corrected_health_e = (total_loss_e - corrected_downtime_e - corrected_derating_e).clip(lower=0.0)

    out["total_energy_loss_kWh"] = total_loss_e
    out["downtime_energy_loss_kWh"] = corrected_downtime_e
    out["derating_energy_loss_kWh"] = corrected_derating_e
    out["health_energy_loss_kWh"] = corrected_health_e
    out["energy_loss_accounting_check_error_kWh"] = (
        out["total_energy_loss_kWh"]
        - out["downtime_energy_loss_kWh"]
        - out["derating_energy_loss_kWh"]
        - out["health_energy_loss_kWh"]
    )

    # Reconcile revenue losses with the same mutually exclusive structure.
    # Use logged base/actual revenue when available; otherwise infer a robust
    # CNY/kWh factor from operating days.
    if "base_revenue_CNY" not in out.columns:
        out["base_revenue_CNY"] = 0.0
    out["base_revenue_CNY"] = pd.to_numeric(out["base_revenue_CNY"], errors="coerce").fillna(0.0)
    if out["base_revenue_CNY"].abs().sum() <= 1.0e-9:
        valid_price = out.loc[out["actual_energy_kWh"] > 1e-9, "generation_revenue_CNY"] / out.loc[out["actual_energy_kWh"] > 1e-9, "actual_energy_kWh"]
        price_eff = float(valid_price.replace([np.inf, -np.inf], np.nan).dropna().median()) if not valid_price.dropna().empty else 0.5
        out["base_revenue_CNY"] = out["base_energy_kWh"] * price_eff
    actual_rev_for_loss = out["generation_revenue_CNY"].fillna(0.0)
    total_loss_rev = (out["base_revenue_CNY"] - actual_rev_for_loss).clip(lower=0.0)
    corrected_downtime_rev = total_loss_rev.where(downtime_flag, 0.0)
    corrected_derating_rev = out["derating_revenue_loss_CNY"].where(~downtime_flag, 0.0).clip(lower=0.0)
    corrected_derating_rev = np.minimum(corrected_derating_rev, (total_loss_rev - corrected_downtime_rev).clip(lower=0.0))
    corrected_health_rev = (total_loss_rev - corrected_downtime_rev - corrected_derating_rev).clip(lower=0.0)

    out["total_revenue_loss_CNY"] = total_loss_rev
    out["downtime_revenue_loss_CNY"] = corrected_downtime_rev
    out["derating_revenue_loss_CNY"] = corrected_derating_rev
    out["health_revenue_loss_CNY"] = corrected_health_rev
    # Plotter expects forced_replacement_cost_CNY for CM and planned_maintenance_cost_CNY for PM.
    if out["forced_replacement_cost_CNY"].abs().sum() <= 1.0e-9 and out["corrective_maintenance_cost_CNY"].abs().sum() > 0:
        out["forced_replacement_cost_CNY"] = out["corrective_maintenance_cost_CNY"]
    if out["maintenance_cost_CNY"].abs().sum() <= 1.0e-9:
        out["maintenance_cost_CNY"] = out["planned_maintenance_cost_CNY"] + out["forced_replacement_cost_CNY"]
    if out["economic_profit_CNY"].abs().sum() <= 1.0e-9:
        out["economic_profit_CNY"] = out["generation_revenue_CNY"] - out["maintenance_cost_CNY"]

    # Cumulative windows; generate if the environment did not log them.
    minor_event = (_to_numeric_col(out, "num_selected_minor", 0.0) > 0).astype(float)
    major_event = (_to_numeric_col(out, "num_selected_major", 0.0) > 0).astype(float)
    corr_event = (_to_numeric_col(out, "num_corrective_components", 0.0) > 0).astype(float)
    if "minor_window_count" not in out.columns:
        out["minor_window_count"] = minor_event.cumsum()
    if "major_window_count" not in out.columns:
        out["major_window_count"] = major_event.cumsum()
    if "corrective_window_count" not in out.columns:
        out["corrective_window_count"] = corr_event.cumsum()
    if "failure_event_count" not in out.columns:
        out["failure_event_count"] = corr_event.cumsum()

    # Availability and risk exposure fields for tables/radar.
    downtime = _to_numeric_col(out, "in_downtime_today", 0.0).clip(lower=0.0)
    out["availability"] = 1.0 - downtime.cumsum() / (np.arange(len(out), dtype=float) + 1.0)
    r = pd.to_numeric(out["R_t"], errors="coerce")
    out["high_risk_day"] = ((r <= float(cfg.R_risk)) & r.notna()).astype(int)
    out["high_risk_exposure_days"] = out["high_risk_day"].astype(float)
    out["cumulative_high_risk_days"] = out["high_risk_exposure_days"].cumsum()

    # Cumulative economics for Fig.8--Fig.10 and external summaries.
    out["cum_generation_revenue_CNY"] = out["generation_revenue_CNY"].cumsum()
    out["cum_actual_revenue_CNY"] = out["actual_revenue_CNY"].cumsum()
    out["cum_economic_profit_CNY"] = out["economic_profit_CNY"].cumsum()
    out["cum_planned_maintenance_cost_CNY"] = out["planned_maintenance_cost_CNY"].cumsum()
    out["cum_forced_replacement_cost_CNY"] = out["forced_replacement_cost_CNY"].cumsum()
    out["cum_derating_revenue_loss_CNY"] = out["derating_revenue_loss_CNY"].cumsum()
    out["cum_downtime_revenue_loss_CNY"] = out["downtime_revenue_loss_CNY"].cumsum()
    out["cum_health_revenue_loss_CNY"] = out["health_revenue_loss_CNY"].cumsum()
    out["cum_expected_failure_risk_cost_CNY"] = out["expected_failure_risk_cost_CNY"].cumsum()
    out["cum_maintenance_frequency_penalty_CNY"] = out["maintenance_frequency_penalty_CNY"].cumsum()
    out["cum_actual_energy_kWh"] = out["actual_energy_kWh"].cumsum()
    out["cum_energy_loss_kWh"] = (out["base_energy_kWh"] - out["actual_energy_kWh"]).clip(lower=0.0).cumsum()

    return out


def save_plot_interface_files(save_dir: Path, cfg: PPOConfig, best_daily_path: Optional[Path] = None) -> None:
    """Write paths and a ready-to-run plotting command after PPO training."""
    snapshot = save_dir / "table_Masked_PPO_snapshot_eval_log.csv"
    daily = best_daily_path if best_daily_path is not None else save_dir / "table_Masked_PPO_best_daily_log.csv"
    final_daily = save_dir / "table_Masked_PPO_final_daily_log.csv"
    if not daily.exists() and final_daily.exists():
        daily = final_daily

    rows = [
        {"role": "snapshot", "path": str(snapshot)},
        {"role": "best_daily", "path": str(daily)},
        {"role": "final_daily", "path": str(final_daily)},
        {"role": "cbm_daily", "path": str(cfg.cbm_daily_path)},
        {"role": "oppm_daily", "path": str(cfg.oppm_daily_path)},
        {"role": "plot_script", "path": str(cfg.plot_script_path)},
        {"role": "plot_outdir", "path": str(cfg.plot_outdir)},
    ]
    pd.DataFrame(rows).to_csv(save_dir / "table_AE_plot_interface_paths.csv", index=False, encoding="utf-8-sig")

    cmd = (
        f'python "{cfg.plot_script_path}" ^\n'
        f'  --snapshot "{snapshot}" ^\n'
        f'  --daily "{daily}" ^\n'
        f'  --cbm_daily "{cfg.cbm_daily_path}" ^\n'
        f'  --oppm_daily "{cfg.oppm_daily_path}" ^\n'
        f'  --outdir "{cfg.plot_outdir}" ^\n'
        f'  --zip\n'
    )
    (save_dir / "RUN_PLOT_COMMAND_AE_INTERFACE.txt").write_text(cmd, encoding="utf-8")


def summarize_daily_df(daily_df: pd.DataFrame, cfg: PPOConfig) -> Dict[str, float]:
    if daily_df.empty:
        return {}

    def col(name: str, default: float = 0.0) -> pd.Series:
        if name in daily_df.columns:
            return pd.to_numeric(daily_df[name], errors="coerce").fillna(default)
        return pd.Series(default, index=daily_df.index, dtype=float)

    revenue = float(col("actual_revenue_CNY").sum())
    maintenance_cost = float(col("maintenance_cost_CNY").sum())
    derating_switch_cost = float(col("derating_switch_cost_CNY").sum())
    derating_revenue_loss = float(col("derating_revenue_loss_CNY").sum())
    expected_failure_risk_cost = float(col("expected_failure_risk_cost_CNY").sum())
    expected_failure_probability_mean = float(col("expected_failure_probability_sum").mean())
    pending_prepared_savings = float(col("cum_pending_prepared_window_savings_CNY").max())
    planned_replacement_candidate_days = float((col("num_planned_replacement_candidates_after") > 0).astype(float).sum())
    urgent_replacement_candidate_days = float((col("num_urgent_replacement_candidates_after") > 0).astype(float).sum())
    net_profit = revenue - maintenance_cost - derating_switch_cost
    learning_reward_raw_sum_CNY = float(col("learning_reward_raw_CNY", 0.0).sum()) if "learning_reward_raw_CNY" in daily_df.columns else float("nan")
    learning_reward_sum = float(col("learning_reward", 0.0).sum()) if "learning_reward" in daily_df.columns else float("nan")
    downtime_days = float(col("in_downtime_today").sum())
    availability = float(1.0 - downtime_days / max(len(daily_df), 1))

    R_t = col("R_t", default=np.nan)
    mean_R = float(R_t.mean())
    min_R = float(R_t.min())
    high_risk_days = float((R_t <= cfg.R_risk).sum())

    executed = col("executed_action").astype(int)
    minor_count = float((executed == 1).sum())
    major_count = float((executed == 2).sum())
    failure_count = float(col("failure_event_count").max()) if "failure_event_count" in daily_df.columns else float(col("fault_outage_today").sum())

    total_minor_components = float(col("num_selected_minor").sum()) if "num_selected_minor" in daily_df.columns else minor_count
    total_major_components = float(col("num_selected_major").sum()) if "num_selected_major" in daily_df.columns else major_count
    agg_eff = (total_minor_components + total_major_components) / max(minor_count + major_count, 1.0)

    ext_opp_components = float(col("num_selected_opportunity_minor").sum()) if "num_selected_opportunity_minor" in daily_df.columns else 0.0
    int_opp_components = float(col("num_selected_internal_opportunity_minor").sum()) if "num_selected_internal_opportunity_minor" in daily_df.columns else 0.0
    combined_windows = float(col("is_combined_major_minor_window").sum()) if "is_combined_major_minor_window" in daily_df.columns else 0.0
    external_opp_windows = float(((col("num_selected_opportunity_minor") > 0).astype(float)).sum()) if "num_selected_opportunity_minor" in daily_df.columns else 0.0
    mean_ext_opp_score = float(col("external_opportunity_score").mean()) if "external_opportunity_score" in daily_df.columns else 0.0

    pending_activation_days = float(col("pending_maintenance_activated_today").sum())
    pending_pm_resolution_days = float(col("pending_maintenance_resolved_by_pm_today").sum())
    pending_failed_to_cm_days = float(col("pending_maintenance_failed_to_cm_today").sum())
    pending_expired_days = float(col("pending_maintenance_expired_today").sum())
    cross_day_oppom_days = float(col("cross_day_oppom_coupling_today").sum())
    severe_continue_pm_days = float(col("severe_continue_with_pm_available").sum())
    severe_continue_major_days = float(col("severe_continue_with_major_available").sum())
    severe_continue_penalty_total = float(col("severe_continue_penalty_CNY").sum())
    pending_expire_penalty_total = float(col("pending_expire_penalty_CNY").sum())
    lag_series = col("derating_to_pm_lag_days")
    mean_derating_to_pm_lag_days = float(lag_series[lag_series > 0].mean()) if float((lag_series > 0).sum()) > 0 else 0.0

    # Normalized composite selection score.  This is only for choosing a trained
    # snapshot, not for economic accounting.
    U_profit = float(np.clip((net_profit - 4.0e7) / max(5.2e7 - 4.0e7, 1.0), 0.0, 1.0))
    U_cost = float(1.0 - np.clip((maintenance_cost - 4.5e6) / max(8.5e6 - 4.5e6, 1.0), 0.0, 1.0))
    U_avail = float(np.clip((availability - 0.95) / max(0.995 - 0.95, 1.0e-8), 0.0, 1.0))
    U_rel = float(np.clip((mean_R - 0.45) / max(0.70 - 0.45, 1.0e-8), 0.0, 1.0))
    # v48 self-learning snapshot score.
    # No manual minor/major-count constraint is used.  Net profit already
    # accounts for maintenance cost, while failure and high-risk exposure are
    # included as reliability-safety diagnostics.
    U_risk = float(1.0 - np.clip(high_risk_days / 2500.0, 0.0, 1.0))
    U_fail = float(1.0 - np.clip(failure_count / 10.0, 0.0, 1.0))
    U_pm_sparsity = float(1.0 - np.clip((minor_count + major_count) / 120.0, 0.0, 1.0))
    U_major_reasonable = float(1.0 - np.clip(major_count / 12.0, 0.0, 1.0))
    U_minor_reasonable = float(1.0 - np.clip(minor_count / 120.0, 0.0, 1.0))
    U_opportunity_use = float(np.clip((ext_opp_components + int_opp_components) / 10.0, 0.0, 1.0))
    U_aggregation = float(np.clip(agg_eff / 2.0, 0.0, 1.0))
    U_cross_day_oppom = float(np.clip(cross_day_oppom_days / max(pending_activation_days, 1.0), 0.0, 1.0))
    U_pending_resolution = float(np.clip(pending_pm_resolution_days / max(pending_activation_days, 1.0), 0.0, 1.0))
    U_severe_continue_control = float(1.0 - np.clip(severe_continue_pm_days / max(high_risk_days, 1.0), 0.0, 1.0))
    U_pending_expire_control = float(1.0 - np.clip(pending_expired_days / max(pending_activation_days, 1.0), 0.0, 1.0))

    profit_score = net_profit / 1.0e7
    balanced_score = float(
        profit_score
        + 0.12 * U_fail
        + 0.08 * U_risk
        + 0.06 * U_cost
        + 0.04 * U_rel
        + 0.02 * U_pm_sparsity
        + 0.02 * U_aggregation
        + 0.03 * U_cross_day_oppom
        + 0.03 * U_severe_continue_control
    )
    risk_first_score = float(
        0.30 * U_fail
        + 0.25 * U_risk
        + 0.20 * U_rel
        + 0.15 * U_cost
        + 0.10 * U_pm_sparsity
    )

    minor_violation = 0.0
    major_violation = 0.0
    cm_violation = 0.0
    risk_violation = 0.0
    normalized_constraint_violation = 0.0
    feasible_lifecycle = 1.0

    return {
        "cumulative_net_profit_CNY": float(net_profit),
        "eval_objective_raw_CNY": float(learning_reward_raw_sum_CNY),
        "eval_objective_learning_reward_sum": float(learning_reward_sum),
        "total_revenue_CNY": float(revenue),
        "maintenance_cost_CNY": float(maintenance_cost),
        "expected_failure_risk_cost_CNY": float(expected_failure_risk_cost),
        "mean_expected_failure_risk_cost_CNY": float(expected_failure_risk_cost / max(len(daily_df), 1)),
        "mean_expected_failure_probability_sum": float(expected_failure_probability_mean),
        "pending_prepared_window_savings_CNY": float(pending_prepared_savings),
        "planned_replacement_candidate_days": float(planned_replacement_candidate_days),
        "urgent_replacement_candidate_days": float(urgent_replacement_candidate_days),
        "availability": float(availability),
        "mean_R_t": float(mean_R),
        "min_R_t": float(min_R),
        "high_risk_days": float(high_risk_days),
        "minor_count": float(minor_count),
        "major_count": float(major_count),
        "pm_count": float(minor_count + major_count),
        "failure_count": float(failure_count),
        "total_minor_components": float(total_minor_components),
        "total_major_components": float(total_major_components),
        "aggregation_efficiency_components_per_window": float(agg_eff),
        "external_opportunity_minor_components": float(ext_opp_components),
        "internal_opportunity_minor_components": float(int_opp_components),
        "combined_major_minor_window_count": float(combined_windows),
        "external_opportunity_window_count": float(external_opp_windows),
        "mean_external_opportunity_score": float(mean_ext_opp_score),
        "pending_maintenance_activation_days": float(pending_activation_days),
        "pending_maintenance_pm_resolution_days": float(pending_pm_resolution_days),
        "pending_maintenance_failed_to_cm_days": float(pending_failed_to_cm_days),
        "pending_maintenance_expired_days": float(pending_expired_days),
        "cross_day_oppom_coupling_days": float(cross_day_oppom_days),
        "severe_continue_with_pm_available_days": float(severe_continue_pm_days),
        "severe_continue_with_major_available_days": float(severe_continue_major_days),
        "severe_continue_penalty_CNY": float(severe_continue_penalty_total),
        "pending_expire_penalty_CNY": float(pending_expire_penalty_total),
        "mean_derating_to_pm_lag_days": float(mean_derating_to_pm_lag_days),
        "balanced_score": float(balanced_score),
        "risk_first_score": float(risk_first_score),
        "U_profit": float(U_profit),
        "U_cost": float(U_cost),
        "U_availability": float(U_avail),
        "U_reliability": float(U_rel),
        "U_highrisk_avoidance": float(U_risk),
        "U_failure_avoidance": float(U_fail),
        "U_major_reasonable": float(U_major_reasonable),
        "U_minor_reasonable": float(U_minor_reasonable),
        "U_pm_sparsity": float(U_pm_sparsity),
        "U_opportunity_use": float(U_opportunity_use),
        "U_aggregation": float(U_aggregation),
        "U_cross_day_oppom": float(U_cross_day_oppom),
        "U_pending_resolution": float(U_pending_resolution),
        "U_severe_continue_control": float(U_severe_continue_control),
        "U_pending_expire_control": float(U_pending_expire_control),
        "minor_budget_violation": float(minor_violation),
        "major_budget_violation": float(major_violation),
        "corrective_budget_violation": float(cm_violation),
        "high_risk_budget_violation": float(risk_violation),
        "normalized_constraint_violation": float(normalized_constraint_violation),
        "feasible_lifecycle_constraints": float(feasible_lifecycle),
    }


@torch.no_grad()
def evaluate_policy(
    model: MaskedActorCritic,
    env_mod,
    cfg: PPOConfig,
    obs_rms: RunningMeanStd,
    seed: int,
    save_daily: bool = False,
):
    device = torch.device(cfg.device)
    env = make_env(env_mod, seed=seed, horizon_days=cfg.horizon_days)
    obs = env.reset()

    rows = []
    done = False
    reward_sum = 0.0

    while not done:
        mask = get_action_mask(env, cfg)
        obs_norm = obs_rms.normalize(obs)

        obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=device).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.float32, device=device).unsqueeze(0)

        logits, value = model(obs_t, mask_t)
        action = int(torch.argmax(logits, dim=-1).item())

        next_obs, env_reward, done, info = env.step(action)
        learning_reward, terms = compute_learning_reward(info, cfg)
        reward_sum += learning_reward

        row = dict(info)
        row.update(terms)
        row["policy_action"] = int(action)
        row["eval_value_estimate"] = float(value.item())
        row["learning_reward"] = float(learning_reward)
        rows.append(row)

        obs = next_obs

    daily_df = standardize_ae_daily_interface(pd.DataFrame(rows), cfg, strategy_name="RL-OppOM")
    summary = summarize_daily_df(daily_df, cfg)
    summary["eval_learning_reward_sum"] = float(reward_sum)
    summary["seed"] = int(seed)

    summary = add_oppom_eval_metrics(summary, daily_df)
    return summary, daily_df if save_daily else None


def get_snapshot_score(summary: Dict[str, float], cfg: PPOConfig) -> float:
    """Hard-safe paper-facing snapshot selection.

    v58 keeps PPO learning self-driven but prevents unsafe policies from being
    saved as the paper-facing best checkpoint. A snapshot with failures, very
    high risk exposure, excessive deep de-rating, or reliability collapsing near
    the failure threshold is rejected during model selection. Among feasible
    snapshots, the score favors high lifecycle net profit while penalizing
    over-maintenance, over-de-rating and residual risk exposure.
    """
    profit = finite_float(summary.get("cumulative_net_profit_CNY", -1.0e18), default=-1.0e18)

    if cfg.best_score_mode == "net_profit":
        return float(profit)

    if cfg.best_score_mode in {"paper_balanced", "paper_hard_safe"}:
        failure = finite_float(summary.get("failure_count", 0.0), default=0.0)
        high_risk = finite_float(summary.get("high_risk_days", 0.0), default=0.0)
        min_R = finite_float(summary.get("min_R_t", 1.0), default=1.0)
        minor_n = finite_float(summary.get("minor_count", summary.get("minor_window_count", 0.0)), default=0.0)
        major_n = finite_float(summary.get("major_count", summary.get("major_window_count", 0.0)), default=0.0)
        pm_windows = minor_n + major_n
        derating_days = finite_float(summary.get("derating_days", 0.0), default=0.0)
        deep_days = finite_float(summary.get("deep_derating_days", 0.0), default=0.0)
        availability = finite_float(summary.get("availability", 0.0), default=0.0)
        mean_R = finite_float(summary.get("mean_R_t", 0.0), default=0.0)
        expected_risk = finite_float(summary.get("expected_failure_risk_cost_CNY", 0.0), default=0.0)

        if cfg.best_score_mode == "paper_hard_safe":
            if failure > float(cfg.paper_failure_hard_limit):
                return -1.0e18
            if high_risk > float(cfg.paper_high_risk_hard_limit_days):
                return -1.0e18
            if deep_days > float(cfg.paper_deep_derating_hard_limit_days):
                return -1.0e18
            if min_R < float(cfg.paper_min_reliability_hard_limit):
                return -1.0e18

        score_CNY = (
            profit
            + 1.0e6 * availability
            + 7.5e5 * mean_R
            - 0.08 * expected_risk
            - cfg.paper_failure_penalty_CNY * failure
            - cfg.paper_high_risk_excess_penalty_CNY_per_day * max(0.0, high_risk - cfg.paper_high_risk_soft_limit_days)
            - cfg.paper_pm_excess_penalty_CNY_per_window * max(0.0, pm_windows - cfg.paper_pm_soft_limit_windows)
            - cfg.paper_derating_excess_penalty_CNY_per_day * max(0.0, derating_days - cfg.paper_derating_soft_limit_days)
            - cfg.paper_deep_derating_excess_penalty_CNY_per_day * max(0.0, deep_days - cfg.paper_deep_derating_soft_limit_days)
        )
        return float(score_CNY / max(cfg.reward_scale_CNY, 1.0))

    raw = finite_float(summary.get("eval_objective_raw_CNY", float("nan")), default=float("nan"))
    if math.isfinite(raw) and abs(raw) > 1.0e-12:
        return float(raw / max(cfg.reward_scale_CNY, 1.0))

    clipped = finite_float(summary.get("eval_learning_reward_sum", float("nan")), default=float("nan"))
    if math.isfinite(clipped):
        return float(clipped)

    return float(profit / max(cfg.reward_scale_CNY, 1.0))



# =========================================================
# 7. Algorithm-section figure generation
# =========================================================
def setup_topjournal_matplotlib_style() -> None:
    """Applied-Energy-style clean plotting defaults.

    The palette is deliberately restrained and colorblind-friendly.  Every
    figure is saved as both high-resolution PNG and vector PDF.
    """
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.45,
        "lines.linewidth": 1.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 120,
        "savefig.dpi": 600,
    })


def _palette() -> Dict[str, str]:
    return {
        "blue": "#1f77b4",
        "orange": "#ff7f0e",
        "green": "#2ca02c",
        "red": "#d62728",
        "purple": "#9467bd",
        "brown": "#8c564b",
        "grey": "#7f7f7f",
        "dark": "#222222",
        "lightgrey": "#d9d9d9",
        "teal": "#17becf",
    }


def _figure_dir(save_dir: str | Path) -> Path:
    fig_dir = Path(save_dir) / "figures_algorithm"
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


def _numeric_series(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(default, index=df.index, dtype=float)


def _year_axis(df: pd.DataFrame) -> np.ndarray:
    if "time_year" in df.columns:
        return _numeric_series(df, "time_year").to_numpy(dtype=float)
    if "sim_day" in df.columns:
        return _numeric_series(df, "sim_day").to_numpy(dtype=float) / 365.0
    if "current_day" in df.columns:
        return _numeric_series(df, "current_day").to_numpy(dtype=float) / 365.0
    return np.arange(len(df), dtype=float) / 365.0


def _save_fig(fig, fig_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(fig_dir / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _rolling_mean(y: pd.Series, window: int = 15) -> pd.Series:
    y = pd.to_numeric(y, errors="coerce")
    if len(y) < 3:
        return y
    w = max(3, min(window, max(3, len(y) // 8)))
    return y.rolling(window=w, min_periods=max(1, w // 3)).mean()


def _load_final_daily(save_dir: str | Path) -> Optional[pd.DataFrame]:
    path = Path(save_dir) / "table_Masked_PPO_final_daily_log.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def _maintenance_mask(df: pd.DataFrame) -> np.ndarray:
    return _numeric_series(df, "executed_action", default=0).fillna(0).astype(int).to_numpy() > 0


def plot_fig4_training_and_evaluation(save_dir: str | Path) -> None:
    """Fig. 4: PPO training dynamics and greedy evaluation evolution."""
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    train_path = save_dir / "table_Masked_PPO_training_log.csv"
    eval_path = save_dir / "table_Masked_PPO_snapshot_eval_log.csv"

    if not train_path.exists() or not eval_path.exists():
        print("[Figure] Fig.4 skipped: training/evaluation log not found.")
        return

    train_df = pd.read_csv(train_path)
    eval_df = pd.read_csv(eval_path)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    x = _numeric_series(train_df, "update")
    y = _numeric_series(train_df, "mean_learning_reward")
    ax.plot(x, y, linewidth=0.7, alpha=0.25, color=c["grey"], label="Raw update reward")
    ax.plot(x, _rolling_mean(y, window=25), linewidth=1.8, color=c["blue"], label="Rolling mean")
    ax.set_xlabel("Training update")
    ax.set_ylabel("Mean utility reward")
    ax.set_title("PPO training reward evolution")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(frameon=False)
    _save_fig(fig, fig_dir, "fig_4a_ppo_training_reward")

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    x = _numeric_series(eval_df, "update")
    y = _numeric_series(eval_df, "eval_mean_cumulative_net_profit_CNY") / 1.0e6
    ax.plot(x, y, marker="o", markersize=3.2, linewidth=1.5, color=c["blue"])
    ax.set_xlabel("Training update")
    ax.set_ylabel("Net profit (million CNY)")
    ax.set_title("Greedy evaluation net profit")
    ax.grid(True, linestyle="--", alpha=0.45)
    _save_fig(fig, fig_dir, "fig_4b_eval_net_profit")

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    x = _numeric_series(eval_df, "update")
    y = _numeric_series(eval_df, "eval_mean_high_risk_days")
    ax.plot(x, y, marker="o", markersize=3.2, linewidth=1.5, color=c["red"])
    ax.set_xlabel("Training update")
    ax.set_ylabel("High-risk days")
    ax.set_title("Greedy evaluation high-risk exposure")
    ax.grid(True, linestyle="--", alpha=0.45)
    _save_fig(fig, fig_dir, "fig_4c_eval_high_risk_days")

    if "eval_mean_balanced_score" in eval_df.columns:
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        y = _numeric_series(eval_df, "eval_mean_balanced_score")
        ax.plot(x, y, marker="o", markersize=3.2, linewidth=1.5, color=c["green"])
        ax.set_xlabel("Training update")
        ax.set_ylabel("Balanced score")
        ax.set_title("Greedy evaluation composite performance")
        ax.grid(True, linestyle="--", alpha=0.45)
        _save_fig(fig, fig_dir, "fig_4d_eval_balanced_score")


def plot_fig5_lifecycle_economics(save_dir: str | Path) -> None:
    """Fig. 5: lifecycle economic trajectory and cost decomposition.

    If baseline comparison files are not available, this figure is still useful
    for the PPO policy alone.
    """
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    df = _load_final_daily(save_dir)
    if df is None:
        print("[Figure] Fig.5 skipped: final daily log not found.")
        return

    x = _year_axis(df)
    revenue = _numeric_series(df, "actual_revenue_CNY", 0.0).fillna(0.0)
    cost = _numeric_series(df, "maintenance_cost_CNY", 0.0).fillna(0.0)
    net = (revenue - cost).cumsum() / 1.0e6

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(x, net, color=c["blue"], linewidth=1.7)
    ax.set_xlabel("Time (year)")
    ax.set_ylabel("Cumulative net profit (million CNY)")
    ax.set_title("Lifecycle cumulative net profit under RL-OppM")
    ax.grid(True, linestyle="--", alpha=0.45)
    _save_fig(fig, fig_dir, "fig_5a_lifecycle_cumulative_net_profit")

    # Cost/revenue decomposition
    planned_cost = float(_numeric_series(df, "planned_maintenance_cost_CNY", 0.0).sum())
    corrective_cost = float(_numeric_series(df, "corrective_maintenance_cost_CNY", 0.0).sum())
    downtime_loss = float(_numeric_series(df, "downtime_revenue_loss_CNY", 0.0).sum())
    health_loss = float(_numeric_series(df, "health_revenue_loss_CNY", 0.0).sum())

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    labels = ["Planned\nmaintenance", "Corrective\nmaintenance", "Downtime\nloss", "Health\nloss"]
    values = np.asarray([planned_cost, corrective_cost, downtime_loss, health_loss], dtype=float) / 1.0e6
    colors = [c["blue"], c["red"], c["orange"], c["purple"]]
    ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Cost/loss (million CNY)")
    ax.set_title("Lifecycle cost and loss decomposition")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    _save_fig(fig, fig_dir, "fig_5b_cost_loss_decomposition")

    # Daily net cash-flow distribution
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    daily_net = (revenue - cost) / 1000.0
    ax.hist(daily_net.dropna(), bins=40, color=c["grey"], edgecolor="black", alpha=0.72)
    ax.axvline(float(daily_net.mean()), color=c["red"], linestyle="--", linewidth=1.2, label="Mean")
    ax.set_xlabel("Daily net cash flow (thousand CNY)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of daily economic performance")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=False)
    _save_fig(fig, fig_dir, "fig_5c_daily_net_cashflow_distribution")


def plot_fig6_reliability_and_actions(save_dir: str | Path, cfg: PPOConfig) -> None:
    """Fig. 6: reliability trajectories and maintenance actions."""
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    df = _load_final_daily(save_dir)
    if df is None:
        print("[Figure] Fig.6 skipped: final daily log not found.")
        return

    x = _year_axis(df)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    if "R_t" in df.columns:
        ax.plot(x, _numeric_series(df, "R_t"), linewidth=1.7, color=c["dark"], label=r"$R_t$")

    comp_colors = {
        "Generator": c["blue"],
        "Gearbox": c["orange"],
        "Bearing": c["green"],
        "Pitch": c["purple"],
    }
    for comp in ["Generator", "Gearbox", "Bearing", "Pitch"]:
        col = f"{comp}_R"
        if col in df.columns:
            ax.plot(x, _numeric_series(df, col), linewidth=0.85, alpha=0.75, color=comp_colors[comp], label=comp)

    ax.axhline(cfg.R_ref, linestyle="--", linewidth=1.0, color=c["grey"], label=r"$R_{\mathrm{minor}}$")
    ax.axhline(cfg.R_risk, linestyle=":", linewidth=1.3, color=c["red"], label=r"$R_{\mathrm{risk}}$")
    ax.axhline(cfg.R_failure, linestyle="-.", linewidth=1.0, color=c["brown"], label=r"$R_{\mathrm{failure}}$")

    exec_action = _numeric_series(df, "executed_action", default=0).fillna(0).astype(int)
    y_r = _numeric_series(df, "R_t", default=np.nan)
    minor_idx = np.where(exec_action.to_numpy() == 1)[0]
    major_idx = np.where(exec_action.to_numpy() == 2)[0]
    if len(minor_idx) > 0:
        ax.scatter(x[minor_idx], y_r.iloc[minor_idx], marker="o", s=28, color=c["teal"], label="Minor window", zorder=5)
    if len(major_idx) > 0:
        ax.scatter(x[major_idx], y_r.iloc[major_idx], marker="s", s=38, color=c["red"], label="Major/combined window", zorder=6)

    ext_idx = np.where(_numeric_series(df, "num_selected_opportunity_minor", 0).fillna(0).to_numpy() > 0)[0]
    if len(ext_idx) > 0:
        ax.scatter(x[ext_idx], y_r.iloc[ext_idx], marker="^", s=44, color=c["green"], label="External opportunity minor", zorder=7)

    int_idx = np.where(_numeric_series(df, "num_selected_internal_opportunity_minor", 0).fillna(0).to_numpy() > 0)[0]
    if len(int_idx) > 0:
        ax.scatter(x[int_idx], y_r.iloc[int_idx], marker="D", s=44, color=c["orange"], label="Internal opportunity minor", zorder=8)

    ax.set_xlabel("Time (year)")
    ax.set_ylabel("Reliability")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Reliability evolution and maintenance actions under RL-OppM")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(frameon=False, ncol=2, fontsize=7.8)
    _save_fig(fig, fig_dir, "fig_6_reliability_and_maintenance_actions")


def plot_fig7_opportunity_utilization(save_dir: str | Path) -> None:
    """Fig. 7: opportunity-window utilization and aggregation behavior."""
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    df = _load_final_daily(save_dir)
    if df is None:
        print("[Figure] Fig.7 skipped: final daily log not found.")
        return

    x = _year_axis(df)
    exec_action = _numeric_series(df, "executed_action", default=0).fillna(0).astype(int)
    opp = _numeric_series(df, "external_opportunity_score", default=0.0).fillna(0.0)

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.plot(x, opp, linewidth=1.0, color=c["grey"], label="External opportunity score")
    minor_idx = np.where(exec_action.to_numpy() == 1)[0]
    major_idx = np.where(exec_action.to_numpy() == 2)[0]
    if len(minor_idx) > 0:
        ax.scatter(x[minor_idx], opp.iloc[minor_idx], marker="o", s=28, color=c["teal"], label="Minor window", zorder=5)
    if len(major_idx) > 0:
        ax.scatter(x[major_idx], opp.iloc[major_idx], marker="s", s=36, color=c["red"], label="Major/combined window", zorder=6)
    ax.set_xlabel("Time (year)")
    ax.set_ylabel("Opportunity score")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("External opportunity score and maintenance timing")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(frameon=False)
    _save_fig(fig, fig_dir, "fig_7a_external_opportunity_score_and_actions")

    potential = _numeric_series(df, "potential_revenue_before_maintenance_CNY", default=np.nan)
    if potential.notna().sum() > 0:
        ranks = potential.rank(pct=True)
        maintenance_idx = np.where(exec_action.to_numpy() > 0)[0]
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        if len(maintenance_idx) > 0:
            ax.hist(ranks.iloc[maintenance_idx].dropna(), bins=np.linspace(0, 1, 11), color=c["blue"], edgecolor="black", alpha=0.75)
        ax.axvline(0.30, linestyle="--", linewidth=1.2, color=c["red"], label="Low-revenue threshold")
        ax.set_xlabel("Potential revenue quantile")
        ax.set_ylabel("Number of maintenance windows")
        ax.set_title("Revenue quantile at maintenance windows")
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)
        ax.legend(frameon=False)
        _save_fig(fig, fig_dir, "fig_7b_revenue_quantile_at_maintenance")

    triggered_minor = float(_numeric_series(df, "num_selected_minor", 0).fillna(0).sum())
    external_minor = float(_numeric_series(df, "num_selected_opportunity_minor", 0).fillna(0).sum())
    internal_minor = float(_numeric_series(df, "num_selected_internal_opportunity_minor", 0).fillna(0).sum())
    major_components = float(_numeric_series(df, "num_selected_major", 0).fillna(0).sum())
    triggered_only_minor = max(0.0, triggered_minor - external_minor - internal_minor)

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    categories = ["Triggered\nminor", "External\nopportunity", "Internal\nopportunity", "Major\nreplacement"]
    values = [triggered_only_minor, external_minor, internal_minor, major_components]
    colors = [c["blue"], c["green"], c["orange"], c["red"]]
    ax.bar(categories, values, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Repaired components")
    ax.set_title("Component-level composition of maintenance windows")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    _save_fig(fig, fig_dir, "fig_7c_opportunity_component_composition")

    # New: cumulative opportunity aggregation
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ext_cum = _numeric_series(df, "num_selected_opportunity_minor", 0).fillna(0).cumsum()
    int_cum = _numeric_series(df, "num_selected_internal_opportunity_minor", 0).fillna(0).cumsum()
    major_cum = _numeric_series(df, "num_selected_major", 0).fillna(0).cumsum()
    ax.plot(x, ext_cum, color=c["green"], label="External opportunity minor")
    ax.plot(x, int_cum, color=c["orange"], label="Internal opportunity minor")
    ax.plot(x, major_cum, color=c["red"], label="Major replacement")
    ax.set_xlabel("Time (year)")
    ax.set_ylabel("Cumulative repaired components")
    ax.set_title("Cumulative utilization of opportunity maintenance")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(frameon=False)
    _save_fig(fig, fig_dir, "fig_7d_cumulative_opportunity_components")


def plot_fig8_state_action_policy_landscape(save_dir: str | Path, cfg: PPOConfig) -> None:
    """Fig. 8: state-action landscape learned by PPO."""
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    df = _load_final_daily(save_dir)
    if df is None:
        print("[Figure] Fig.8 skipped: final daily log not found.")
        return

    R = _numeric_series(df, "R_t", default=np.nan)
    opp = _numeric_series(df, "external_opportunity_score", default=0.0).fillna(0.0)
    act = _numeric_series(df, "policy_action", default=_numeric_series(df, "executed_action", 0)).fillna(0).astype(int)

    # Fig. 8(a): action proportions by reliability bins
    bins = [0.0, cfg.R_failure, cfg.R_risk, cfg.R_ref, 1.01]
    labels = ["Failure\nzone", "High-risk", "Warning", "Healthy"]
    valid = R.notna()
    categories = pd.cut(R[valid], bins=bins, labels=labels, include_lowest=True, duplicates="drop")
    tmp = pd.DataFrame({"zone": categories, "action": act[valid].values})
    prop_rows = []
    for zone in labels:
        sub = tmp[tmp["zone"] == zone]
        n = max(len(sub), 1)
        prop_rows.append([
            (sub["action"] == 0).sum() / n,
            (sub["action"] == 1).sum() / n,
            (sub["action"] == 2).sum() / n,
        ])
    prop = np.asarray(prop_rows)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    bottom = np.zeros(len(labels))
    action_labels = ["Continue", "Minor", "Major"]
    colors = [c["grey"], c["teal"], c["red"]]
    for j in range(3):
        ax.bar(labels, prop[:, j], bottom=bottom, label=action_labels[j], color=colors[j], edgecolor="black", linewidth=0.3)
        bottom += prop[:, j]
    ax.set_ylabel("Action proportion")
    ax.set_ylim(0, 1.05)
    ax.set_title("Policy action composition across reliability zones")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=False, ncol=3)
    _save_fig(fig, fig_dir, "fig_8a_action_proportion_by_reliability_zone")

    # Fig. 8(b): state-action scatter R vs external opportunity
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    color_map = {0: c["grey"], 1: c["teal"], 2: c["red"]}
    label_map = {0: "Continue", 1: "Minor", 2: "Major"}
    for a in [0, 1, 2]:
        idx = np.where((act.to_numpy() == a) & valid.to_numpy())[0]
        if len(idx) > 0:
            # Downsample continue points for readability
            if a == 0 and len(idx) > 1800:
                idx = idx[::max(1, len(idx) // 1800)]
            ax.scatter(R.iloc[idx], opp.iloc[idx], s=10 if a == 0 else 24, alpha=0.35 if a == 0 else 0.85,
                       color=color_map[a], label=label_map[a], edgecolors="none")
    ax.axvline(cfg.R_risk, linestyle="--", linewidth=1.0, color=c["red"])
    ax.axvline(cfg.R_ref, linestyle=":", linewidth=1.0, color=c["grey"])
    ax.set_xlabel(r"Reliability $R_t$")
    ax.set_ylabel("External opportunity score")
    ax.set_title("Empirical state-action landscape")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(frameon=False)
    _save_fig(fig, fig_dir, "fig_8b_state_action_scatter_reliability_opportunity")

    # Fig. 8(c): physical action availability by reliability zone
    mask_cols = ["physical_action_mask_continue", "physical_action_mask_minor", "physical_action_mask_major"]
    if all(col in df.columns for col in mask_cols):
        tmp = pd.DataFrame({"zone": categories})
        for col in mask_cols:
            tmp[col] = _numeric_series(df.loc[valid], col, default=0.0).to_numpy()
        means = tmp.groupby("zone", observed=False)[mask_cols].mean().reindex(labels).fillna(0.0)
        fig, ax = plt.subplots(figsize=(6.8, 4.0))
        width = 0.25
        xloc = np.arange(len(labels))
        ax.bar(xloc - width, means[mask_cols[0]], width=width, color=c["grey"], label="Continue feasible", edgecolor="black", linewidth=0.3)
        ax.bar(xloc, means[mask_cols[1]], width=width, color=c["teal"], label="Minor feasible", edgecolor="black", linewidth=0.3)
        ax.bar(xloc + width, means[mask_cols[2]], width=width, color=c["red"], label="Major feasible", edgecolor="black", linewidth=0.3)
        ax.set_xticks(xloc)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Feasibility ratio")
        ax.set_ylim(0, 1.05)
        ax.set_title("Physical action feasibility across reliability zones")
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)
        ax.legend(frameon=False, ncol=3)
        _save_fig(fig, fig_dir, "fig_8c_physical_action_mask_by_reliability_zone")


def plot_fig9_window_aggregation_and_cost(save_dir: str | Path) -> None:
    """Fig. 9: maintenance window aggregation and cost-effectiveness."""
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    df = _load_final_daily(save_dir)
    if df is None:
        print("[Figure] Fig.9 skipped: final daily log not found.")
        return

    exec_action = _numeric_series(df, "executed_action", 0).fillna(0).astype(int)
    mdf = df[exec_action > 0].copy()
    if mdf.empty:
        print("[Figure] Fig.9 skipped: no maintenance windows in final daily log.")
        return

    comp_count = (
        _numeric_series(mdf, "num_selected_minor", 0).fillna(0)
        + _numeric_series(mdf, "num_selected_major", 0).fillna(0)
        + _numeric_series(mdf, "num_corrective_components", 0).fillna(0)
    )
    cost = _numeric_series(mdf, "maintenance_cost_CNY", 0).fillna(0.0) / 1.0e6

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    combined = _numeric_series(mdf, "is_combined_major_minor_window", 0).fillna(0).astype(int)
    colors = np.where(combined.to_numpy() > 0, c["orange"], c["blue"])
    ax.scatter(comp_count, cost, s=42, c=colors, alpha=0.85, edgecolors="black", linewidths=0.3)
    ax.set_xlabel("Repaired components per window")
    ax.set_ylabel("Window maintenance cost (million CNY)")
    ax.set_title("Maintenance-window aggregation and cost")
    ax.grid(True, linestyle="--", alpha=0.45)
    _save_fig(fig, fig_dir, "fig_9a_window_cost_vs_repaired_components")

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    labels = ["Single-component\nwindow", "Multi-component\nwindow", "Combined\nmajor-minor"]
    values = [
        float((comp_count <= 1).sum()),
        float((comp_count > 1).sum()),
        float((combined > 0).sum()),
    ]
    colors = [c["grey"], c["blue"], c["orange"]]
    ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Number of windows")
    ax.set_title("Window aggregation categories")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    _save_fig(fig, fig_dir, "fig_9b_window_aggregation_categories")

    # Opportunity score for different window types
    if "external_opportunity_score" in mdf.columns:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        data = [
            _numeric_series(mdf[exec_action[exec_action > 0] == 1], "external_opportunity_score", 0).dropna(),
            _numeric_series(mdf[exec_action[exec_action > 0] == 2], "external_opportunity_score", 0).dropna(),
        ]
        ax.boxplot(data, labels=["Minor", "Major/combined"], showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=c["lightgrey"], color=c["dark"]),
                   medianprops=dict(color=c["red"]))
        ax.set_ylabel("External opportunity score")
        ax.set_title("Opportunity score distribution by window type")
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)
        _save_fig(fig, fig_dir, "fig_9c_opportunity_score_by_window_type")


def plot_fig10_high_risk_exposure_distribution(save_dir: str | Path, cfg: PPOConfig) -> None:
    """Fig. 10: reliability state distribution and high-risk exposure."""
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    df = _load_final_daily(save_dir)
    if df is None:
        print("[Figure] Fig.10 skipped: final daily log not found.")
        return

    R = _numeric_series(df, "R_t", default=np.nan).dropna()
    if R.empty:
        return

    bins = [0.0, cfg.R_failure, cfg.R_risk, cfg.R_ref, 1.0]
    labels = ["Failure zone", "High-risk", "Warning", "Healthy"]
    counts = pd.cut(R, bins=bins, labels=labels, include_lowest=True).value_counts().reindex(labels).fillna(0.0)

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    values = counts.to_numpy(dtype=float)
    colors = [c["brown"], c["red"], c["orange"], c["green"]]
    ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Exposure days")
    ax.set_title("Reliability-state exposure under RL-OppM")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.tick_params(axis="x", rotation=15)
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    _save_fig(fig, fig_dir, "fig_10a_reliability_state_exposure_days")

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.hist(R, bins=40, color=c["blue"], edgecolor="black", alpha=0.72)
    ax.axvline(cfg.R_risk, color=c["red"], linestyle="--", linewidth=1.2, label=r"$R_{\mathrm{risk}}$")
    ax.axvline(cfg.R_ref, color=c["grey"], linestyle=":", linewidth=1.2, label=r"$R_{\mathrm{minor}}$")
    ax.set_xlabel(r"Reliability $R_t$")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of turbine bottleneck reliability")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=False)
    _save_fig(fig, fig_dir, "fig_10b_reliability_distribution_histogram")


def plot_fig11_component_event_raster(save_dir: str | Path) -> None:
    """Fig. 11: component-level maintenance event raster."""
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    df = _load_final_daily(save_dir)
    if df is None:
        print("[Figure] Fig.11 skipped: final daily log not found.")
        return

    components = ["Generator", "Gearbox", "Bearing", "Pitch"]
    x = _year_axis(df)
    fig, ax = plt.subplots(figsize=(8.0, 3.6))

    y_positions = {comp: i for i, comp in enumerate(components)}
    marker_specs = [
        ("selected_minor_components", "o", c["teal"], "Minor"),
        ("selected_major_components", "s", c["red"], "Major"),
        ("selected_opportunity_minor_components", "^", c["green"], "External opp."),
        ("selected_internal_opportunity_minor_components", "D", c["orange"], "Internal opp."),
        ("corrective_components", "x", c["brown"], "Corrective"),
    ]

    used_labels = set()
    for col, marker, color, label in marker_specs:
        if col not in df.columns:
            continue
        for idx, value in enumerate(df[col].fillna("").astype(str)):
            if not value.strip():
                continue
            selected = [v.strip() for v in value.split(",") if v.strip()]
            for comp in selected:
                if comp in y_positions:
                    lab = label if label not in used_labels else None
                    ax.scatter(x[idx], y_positions[comp], marker=marker, s=34, color=color, label=lab, zorder=5)
                    used_labels.add(label)

    ax.set_yticks(list(y_positions.values()))
    ax.set_yticklabels(components)
    ax.set_xlabel("Time (year)")
    ax.set_title("Component-level maintenance event raster")
    ax.grid(True, axis="x", linestyle="--", alpha=0.45)
    ax.set_ylim(-0.5, len(components) - 0.5)
    if used_labels:
        ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    _save_fig(fig, fig_dir, "fig_11_component_event_raster")


def plot_fig12_optional_strategy_comparison(save_dir: str | Path) -> None:
    """Optional Fig. 12: final strategy comparison if a summary table exists.

    Accepted filenames:
        table_strategy_comparison_summary.csv
        table_comparison_summary.csv

    Required columns:
        policy, cumulative_net_profit_CNY, maintenance_cost_CNY,
        availability, mean_R_t, high_risk_days
    """
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    candidates = [
        save_dir / "table_strategy_comparison_summary.csv",
        save_dir / "table_comparison_summary.csv",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        print("[Figure] Fig.12 optional strategy comparison skipped: comparison summary table not found.")
        return
    df = pd.read_csv(path)
    if "policy" not in df.columns:
        print("[Figure] Fig.12 skipped: 'policy' column missing.")
        return

    metrics = [
        ("cumulative_net_profit_CNY", "Net profit (million CNY)", 1.0e6, "fig_12a_strategy_net_profit"),
        ("maintenance_cost_CNY", "Maintenance cost (million CNY)", 1.0e6, "fig_12b_strategy_maintenance_cost"),
        ("mean_R_t", "Mean reliability", 1.0, "fig_12c_strategy_mean_reliability"),
        ("high_risk_days", "High-risk days", 1.0, "fig_12d_strategy_high_risk_days"),
    ]
    for col, ylabel, scale, name in metrics:
        if col not in df.columns:
            continue
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        y = pd.to_numeric(df[col], errors="coerce") / scale
        ax.bar(df["policy"].astype(str), y, color=[c["grey"], c["orange"], c["blue"], c["green"]][:len(df)],
               edgecolor="black", linewidth=0.4)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " comparison")
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)
        ax.tick_params(axis="x", rotation=15)
        _save_fig(fig, fig_dir, name)


def plot_fig13_optional_ablation(save_dir: str | Path) -> None:
    """Optional Fig. 13: opportunity mechanism ablation.

    Requires:
        table_opportunity_ablation_summary.csv
    """
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    path = save_dir / "table_opportunity_ablation_summary.csv"
    if not path.exists():
        print("[Figure] Fig.13 optional ablation skipped: table_opportunity_ablation_summary.csv not found.")
        return

    df = pd.read_csv(path)
    if "policy" not in df.columns:
        print("[Figure] Fig.13 skipped: 'policy' column not found.")
        return

    metrics = [
        ("cumulative_net_profit_CNY", "Net profit (million CNY)", 1.0e6, "fig_13a_ablation_net_profit"),
        ("high_risk_days", "High-risk days", 1.0, "fig_13b_ablation_high_risk_days"),
        ("maintenance_cost_CNY", "Maintenance cost (million CNY)", 1.0e6, "fig_13c_ablation_maintenance_cost"),
        ("aggregation_efficiency_components_per_window", "Aggregation efficiency", 1.0, "fig_13d_ablation_aggregation_efficiency"),
    ]
    for col, ylabel, scale, name in metrics:
        if col not in df.columns:
            continue
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        y = pd.to_numeric(df[col], errors="coerce") / scale
        ax.bar(df["policy"].astype(str), y, color=c["blue"], edgecolor="black", linewidth=0.4)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " under opportunity-mechanism ablation")
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)
        ax.tick_params(axis="x", rotation=20)
        _save_fig(fig, fig_dir, name)



def _oppom_action_categories(df: pd.DataFrame) -> pd.DataFrame:
    exec_action = _numeric_series(df, "executed_action", 0).fillna(0).astype(int)
    op_id = _numeric_series(df, "operation_id", 0).fillna(0).astype(int)
    out = pd.DataFrame(index=df.index)
    out["Non-action"] = ((op_id == 0) & (exec_action == 0)).astype(int)
    out["De-rating only"] = ((op_id > 0) & (exec_action == 0)).astype(int)
    out["Repair only"] = ((op_id == 0) & (exec_action > 0)).astype(int)
    out["De-rating + repair"] = ((op_id > 0) & (exec_action > 0)).astype(int)
    return out


def plot_fig5_oppom_action_state_composition(save_dir: str | Path) -> None:
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    df = _load_final_daily(save_dir)
    if df is None:
        print("[Figure] Fig.5 skipped: final daily log not found.")
        return
    cats = _oppom_action_categories(df)
    counts = cats.sum()
    colors = [c["grey"], c["green"], c["blue"], c["orange"]]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Days")
    ax.set_title("Operation-maintenance action-state composition")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height(), f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=8)
    _save_fig(fig, fig_dir, "fig_5a_oppom_action_state_composition")

    x = _year_axis(df)
    window = max(30, min(365, len(df)//10))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for name, color in zip(cats.columns, colors):
        ax.plot(x, cats[name].rolling(window=window, min_periods=1).mean(), label=name, color=color, linewidth=1.4)
    ax.set_xlabel("Time (year)")
    ax.set_ylabel(f"Rolling action frequency ({window}-day)")
    ax.set_title("Temporal evolution of operation-maintenance actions")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(frameon=False, ncol=2)
    _save_fig(fig, fig_dir, "fig_5b_oppom_action_state_temporal_evolution")


def plot_fig6_oppom_derating_reliability(save_dir: str | Path, cfg: PPOConfig) -> None:
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    df = _load_final_daily(save_dir)
    if df is None:
        print("[Figure] Fig.6 skipped: final daily log not found.")
        return
    x = _year_axis(df)
    R = _numeric_series(df, "R_t", np.nan)
    op = _numeric_series(df, "operation_level", 1.0).fillna(1.0)
    exec_action = _numeric_series(df, "executed_action", 0).fillna(0).astype(int)
    fig, ax1 = plt.subplots(figsize=(8.2, 4.8))
    ax1.plot(x, R, color=c["dark"], linewidth=1.5, label=r"Bottleneck reliability $R_t$")
    ax1.axhline(cfg.R_ref, color=c["grey"], linestyle="--", linewidth=1.0, label=r"$R_{\mathrm{minor}}$")
    ax1.axhline(cfg.R_risk, color=c["red"], linestyle=":", linewidth=1.2, label=r"$R_{\mathrm{risk}}$")
    ax1.set_xlabel("Time (year)")
    ax1.set_ylabel("Reliability")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax2 = ax1.twinx()
    ax2.step(x, op, where="post", color=c["green"], linewidth=0.8, alpha=0.45, label="Operation level")
    ax2.set_ylabel("Operation level $u_t$")
    ax2.set_ylim(0.75, 1.03)
    minor_idx = np.where(exec_action.to_numpy() == 1)[0]
    major_idx = np.where(exec_action.to_numpy() == 2)[0]
    if len(minor_idx):
        ax1.scatter(x[minor_idx], R.iloc[minor_idx], s=26, marker="o", color=c["teal"], label="Minor repair", zorder=5)
    if len(major_idx):
        ax1.scatter(x[major_idx], R.iloc[major_idx], s=36, marker="s", color=c["red"], label="Major replacement", zorder=6)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, ncol=2, loc="lower left")
    ax1.set_title("Bottleneck reliability, de-rating and maintenance timing")
    _save_fig(fig, fig_dir, "fig_6_oppom_reliability_derating_maintenance")


def plot_fig7_oppom_economic_decomposition(save_dir: str | Path) -> None:
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    df = _load_final_daily(save_dir)
    if df is None:
        print("[Figure] Fig.7 skipped: final daily log not found.")
        return
    x = _year_axis(df)
    revenue = _numeric_series(df, "actual_revenue_CNY", 0.0).fillna(0.0)
    cost = _numeric_series(df, "maintenance_cost_CNY", 0.0).fillna(0.0)
    switch = _numeric_series(df, "derating_switch_cost_CNY", 0.0).fillna(0.0)
    net = (revenue - cost - switch).cumsum() / 1.0e6
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(x, net, color=c["blue"], linewidth=1.7)
    ax.set_xlabel("Time (year)")
    ax.set_ylabel("Cumulative net profit (million CNY)")
    ax.set_title("Lifecycle cumulative net profit under RL-OppOM")
    ax.grid(True, linestyle="--", alpha=0.45)
    _save_fig(fig, fig_dir, "fig_7a_oppom_cumulative_net_profit")

    planned_cost = float(_numeric_series(df, "planned_maintenance_cost_CNY", 0.0).sum())
    corrective_cost = float(_numeric_series(df, "corrective_maintenance_cost_CNY", 0.0).sum() + _numeric_series(df, "failure_penalty_CNY", 0.0).sum())
    derating_loss = float(_numeric_series(df, "derating_revenue_loss_CNY", 0.0).sum())
    switch_cost = float(_numeric_series(df, "derating_switch_cost_CNY", 0.0).sum())
    downtime_loss = float(_numeric_series(df, "downtime_revenue_loss_CNY", 0.0).sum())
    health_loss = float(_numeric_series(df, "health_revenue_loss_CNY", 0.0).sum())
    labels = ["Planned\nmaintenance", "Corrective\nmaintenance", "De-rating\nloss", "Switching\ncost", "Downtime\nloss", "Health\nloss"]
    values = np.asarray([planned_cost, corrective_cost, derating_loss, switch_cost, downtime_loss, health_loss]) / 1.0e6
    colors = [c["blue"], c["red"], c["green"], c["brown"], c["orange"], c["purple"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Cost/loss (million CNY)")
    ax.set_title("Lifecycle cost and loss decomposition")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height(), f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    _save_fig(fig, fig_dir, "fig_7b_oppom_cost_loss_decomposition")


def plot_fig8_oppom_state_action_landscape(save_dir: str | Path, cfg: PPOConfig) -> None:
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    df = _load_final_daily(save_dir)
    if df is None:
        print("[Figure] Fig.8 skipped: final daily log not found.")
        return
    R = _numeric_series(df, "R_t", np.nan)
    opp = _numeric_series(df, "external_opportunity_score", 0.0).fillna(0.0)
    op_id = _numeric_series(df, "operation_id", 0).fillna(0).astype(int)
    exec_action = _numeric_series(df, "executed_action", 0).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    categories = {
        "Non-action": ((op_id == 0) & (exec_action == 0), c["grey"], 10, 0.28),
        "De-rating only": ((op_id > 0) & (exec_action == 0), c["green"], 12, 0.40),
        "Repair only": ((op_id == 0) & (exec_action > 0), c["blue"], 26, 0.80),
        "De-rating + repair": ((op_id > 0) & (exec_action > 0), c["orange"], 32, 0.88),
    }
    valid = R.notna()
    for name, (mask, color, size, alpha) in categories.items():
        idx = np.where((mask & valid).to_numpy())[0]
        if len(idx) > 2000 and name == "Non-action":
            idx = idx[::max(1, len(idx)//2000)]
        if len(idx):
            ax.scatter(R.iloc[idx], opp.iloc[idx], s=size, alpha=alpha, color=color, label=name, edgecolors="none")
    ax.axvline(cfg.R_ref, color=c["grey"], linestyle="--", linewidth=1.0)
    ax.axvline(cfg.R_risk, color=c["red"], linestyle=":", linewidth=1.2)
    ax.set_xlabel(r"Bottleneck reliability $R_t$")
    ax.set_ylabel("External opportunity score")
    ax.set_title("Empirical OppOM state-action landscape")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(frameon=False)
    _save_fig(fig, fig_dir, "fig_8_oppom_state_action_landscape")


def plot_fig9_oppom_component_and_opportunity(save_dir: str | Path) -> None:
    setup_topjournal_matplotlib_style()
    c = _palette()
    save_dir = Path(save_dir)
    fig_dir = _figure_dir(save_dir)
    df = _load_final_daily(save_dir)
    if df is None:
        print("[Figure] Fig.9 skipped: final daily log not found.")
        return
    triggered_minor = float(_numeric_series(df, "num_selected_minor", 0).fillna(0).sum())
    external_minor = float(_numeric_series(df, "num_selected_opportunity_minor", 0).fillna(0).sum())
    internal_minor = float(_numeric_series(df, "num_selected_internal_opportunity_minor", 0).fillna(0).sum())
    major_components = float(_numeric_series(df, "num_selected_major", 0).fillna(0).sum())
    triggered_only_minor = max(0.0, triggered_minor - external_minor - internal_minor)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    labels = ["Triggered\nminor", "External\nopportunity", "Internal\nopportunity", "Major\nreplacement"]
    values = [triggered_only_minor, external_minor, internal_minor, major_components]
    colors = [c["blue"], c["green"], c["orange"], c["red"]]
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Repaired components")
    ax.set_title("Component-level maintenance composition")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height(), f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=8)
    _save_fig(fig, fig_dir, "fig_9a_oppom_component_maintenance_composition")
    x = _year_axis(df)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(x, _numeric_series(df, "num_selected_opportunity_minor", 0).fillna(0).cumsum(), color=c["green"], label="External opportunity minor")
    ax.plot(x, _numeric_series(df, "num_selected_internal_opportunity_minor", 0).fillna(0).cumsum(), color=c["orange"], label="Internal opportunity minor")
    ax.plot(x, _numeric_series(df, "num_selected_major", 0).fillna(0).cumsum(), color=c["red"], label="Major replacement")
    ax.set_xlabel("Time (year)")
    ax.set_ylabel("Cumulative repaired components")
    ax.set_title("Cumulative opportunity and replacement utilization")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(frameon=False)
    _save_fig(fig, fig_dir, "fig_9b_oppom_cumulative_component_actions")


def generate_algorithm_figures(save_dir: str | Path, cfg: PPOConfig) -> None:
    """Generate Applied-Energy-style RL-OppOM figures."""
    plot_fig4_training_and_evaluation(save_dir)
    plot_fig5_oppom_action_state_composition(save_dir)
    plot_fig6_oppom_derating_reliability(save_dir, cfg)
    plot_fig7_oppom_economic_decomposition(save_dir)
    plot_fig8_oppom_state_action_landscape(save_dir, cfg)
    plot_fig9_oppom_component_and_opportunity(save_dir)
    plot_fig10_high_risk_exposure_distribution(save_dir, cfg)
    plot_fig11_component_event_raster(save_dir)
    plot_fig12_optional_strategy_comparison(save_dir)
    plot_fig13_optional_ablation(save_dir)


# =========================================================
# 7. PPO training
# =========================================================
def train(cfg: PPOConfig):
    set_global_seed(cfg.seed)
    save_dir = ensure_dir(cfg.save_dir)

    env_mod = load_env_module(cfg.env_file_path)
    envs = [make_env(env_mod, seed=cfg.seed + 1000 * i, horizon_days=cfg.horizon_days) for i in range(cfg.num_envs)]
    train_rngs = [np.random.default_rng(cfg.seed + 7919 * (i + 1)) for i in range(cfg.num_envs)]
    obs_list = [training_reset_env(env, cfg, train_rngs[i]) for i, env in enumerate(envs)]
    mask_list = [get_action_mask(env, cfg) for env in envs]

    obs_dim = int(len(obs_list[0]))
    action_dim = int(get_env_action_dim(envs[0]))
    if any(len(m) != action_dim for m in mask_list):
        raise RuntimeError(f"Inconsistent action mask length for v47 PPO: action_dim={action_dim}, mask_lengths={[len(m) for m in mask_list]}")

    if action_dim == 93:
        normal_operation_action_ids = list(range(0, 31))
        mild_derating_action_ids = list(range(31, 62))
        deep_derating_action_ids = list(range(62, 93))
        no_maintenance_action_ids = [0, 31, 62]
        minor_action_ids = []
        major_action_ids = []
        for op_base in [0, 31, 62]:
            minor_action_ids.extend(range(op_base + 1, op_base + 16))
            major_action_ids.extend(range(op_base + 16, op_base + 31))
    else:
        normal_operation_action_ids = list(range(0, min(31, action_dim)))
        mild_derating_action_ids = []
        deep_derating_action_ids = []
        no_maintenance_action_ids = [0]
        minor_action_ids = list(getattr(envs[0], "minor_action_ids", range(1, min(16, action_dim))))
        major_action_ids = list(getattr(envs[0], "major_action_ids", range(16, action_dim)))

    minor_action_ids = [int(a) for a in minor_action_ids if 0 <= int(a) < action_dim]
    major_action_ids = [int(a) for a in major_action_ids if 0 <= int(a) < action_dim]
    no_maintenance_action_ids = [int(a) for a in no_maintenance_action_ids if 0 <= int(a) < action_dim]
    normal_operation_action_ids = [int(a) for a in normal_operation_action_ids if 0 <= int(a) < action_dim]
    mild_derating_action_ids = [int(a) for a in mild_derating_action_ids if 0 <= int(a) < action_dim]
    deep_derating_action_ids = [int(a) for a in deep_derating_action_ids if 0 <= int(a) < action_dim]

    device = torch.device(cfg.device)
    model = MaskedActorCritic(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden1=cfg.hidden_dim_1,
        hidden2=cfg.hidden_dim_2,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1.0e-5)

    obs_rms = RunningMeanStd(shape=(obs_dim,))
    obs_rms.update(np.asarray(obs_list, dtype=np.float32))

    training_rows: List[Dict[str, Any]] = []
    eval_rows: List[Dict[str, Any]] = []

    best_score = -1.0e18
    best_update = -1
    best_checkpoint_path = save_dir / "best_masked_ppo_actor_critic.pt"
    no_improve_eval_count = 0
    early_stop_triggered = False

    print("=" * 96)
    print("Applied-Energy-style Improved Factorized Dual-Clip Masked PPO for RL-OppOM")
    print("=" * 96)
    print(f"Environment: {cfg.env_file_path}")
    print(f"Output:      {cfg.save_dir}")
    print(f"Device:      {cfg.device}")
    print(f"Obs dim:     {obs_dim}")
    print(f"Action dim:  {action_dim}")
    print(f"num_envs={cfg.num_envs}, rollout_steps={cfg.rollout_steps}, total_updates={cfg.total_updates}")
    print(f"ppo_epochs={cfg.ppo_epochs}, minibatch_size={cfg.minibatch_size}, gamma={cfg.gamma}, lambda={cfg.gae_lambda}")
    print(f"PPO improvements v30: DR-regularized factorized op-maint heads=True, LayerNorm=True, dual_clip={cfg.use_dual_clip_ppo}, dual_clip_coef={cfg.dual_clip_coef}, Huber_value={cfg.use_huber_value_loss}")
    print(f"Reward weights: G={cfg.reward_weight_generation}, M={cfg.reward_weight_maintenance}, R_bottleneck={cfg.reward_weight_reliability}, CM_full={cfg.reward_weight_corrective}, CM_event={cfg.corrective_event_disutility_CNY:.1e}, EFail={cfg.reward_weight_expected_failure}, Switch={cfg.reward_weight_derating_switch}, SoftDerate={cfg.reward_weight_derating_soft_penalty}, RiskCredit={cfg.reward_weight_risk_reduction_credit}, DerateCredit={cfg.reward_weight_derating_load_credit}")
    print(f"Reward scale: {cfg.reward_scale_CNY:.1e}; warning_beta={cfg.reliability_warning_beta_CNY:.1e}; risk_beta={cfg.reliability_risk_beta_CNY:.1e}; near_fail_beta={cfg.near_failure_barrier_beta_CNY:.1e}; expected_failure_weight={cfg.reward_weight_expected_failure}; maint_freq_weight={cfg.reward_weight_maintenance_frequency}; soft_derate_weight={cfg.reward_weight_derating_soft_penalty}; deep_DR_penalty={cfg.deep_derating_penalty_CNY:.1e}; best_start={cfg.best_selection_start_update}")
    print("Reliability penalty: normalized two-zone gap + smooth near-failure risk; no behavior-count targets")
    print(f"Thresholds: R_minor={cfg.R_ref}, R_risk={cfg.R_risk}, R_failure={cfg.R_failure}")
    print(f"v58 hard-safe RL-OppOM: physical masks only; soft frequency regularization + dense expected failure risk; eval_episodes={cfg.eval_episodes}; best_score_mode={cfg.best_score_mode}")
    print(f"Training random initial health: {cfg.train_randomized_initial_health}, prob={cfg.train_randomized_initial_health_prob}")
    print(f"Training operation exploration: start={cfg.operation_exploration_start}, end={cfg.operation_exploration_end}")
    print(f"Training maintenance exploration: start={cfg.maintenance_exploration_start}, end={cfg.maintenance_exploration_end}, minor_prob_if_major_available={cfg.maintenance_explore_minor_prob_when_major_available}")
    print(f"Early stop: enabled={cfg.early_stop_enabled}, min_update={cfg.early_stop_min_update}, patience_evals={cfg.early_stop_patience_evals}")
    print(f"Paper-exclusive DR/maintenance mask: {cfg.paper_exclusive_derating_maintenance}")
    print(f"Contextual joint-action mask: {cfg.contextual_joint_action_mask}")
    print("-" * 96)

    start_time = time.time()

    for update in range(1, cfg.total_updates + 1):
        frac = (update - 1) / max(cfg.total_updates - 1, 1)
        entropy_coef = cfg.entropy_coef_start + frac * (cfg.entropy_coef_end - cfg.entropy_coef_start)

        mb_obs = np.zeros((cfg.rollout_steps, cfg.num_envs, obs_dim), dtype=np.float32)
        mb_masks = np.zeros((cfg.rollout_steps, cfg.num_envs, action_dim), dtype=np.float32)
        mb_actions = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.int64)
        mb_logprobs = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
        mb_rewards = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
        mb_dones = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
        mb_values = np.zeros((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)

        step_Ug, step_Um, step_Ur = [], [], []
        step_R, step_cost = [], []
        step_rel_penalty = []
        step_cm_penalty = []
        step_risk_reduction_credit = []
        step_derating_load_credit = []
        step_bottleneck_action_credit = []
        step_severe_repair_credit = []
        step_warning_repair_credit = []
        step_severe_unresolved_penalty = []
        step_deep_derating_penalty = []
        step_mild_derating_preference_credit = []
        step_joint_oppom_credit = []
        step_bottleneck_match_credit = []
        step_pending_activation_credit = []
        step_pending_waiting_credit = []
        step_pending_pm_resolution_credit = []
        step_cross_day_oppom_credit = []
        step_severe_continue_penalty = []
        step_pending_expire_penalty = []
        step_pending_cm_failure_penalty = []
        step_derating_revenue_loss = []
        step_reward_raw_cny = []

        for t in range(cfg.rollout_steps):
            obs_rms.update(np.asarray(obs_list, dtype=np.float32))
            obs_norm = np.asarray([obs_rms.normalize(o) for o in obs_list], dtype=np.float32)
            masks = np.asarray(mask_list, dtype=np.float32)

            obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=device)
            masks_t = torch.as_tensor(masks, dtype=torch.float32, device=device)

            with torch.no_grad():
                dist, values_t = model.get_dist_value(obs_t, masks_t)
                actions_t = dist.sample()
                logprobs_t = dist.log_prob(actions_t)

            actions = actions_t.cpu().numpy().astype(np.int64)
            actions = apply_training_action_exploration(actions, masks, cfg, update, train_rngs)
            actions_t = torch.as_tensor(actions, dtype=torch.long, device=device)
            logprobs_t = dist.log_prob(actions_t)

            logprobs = logprobs_t.cpu().numpy().astype(np.float32)
            values = values_t.cpu().numpy().astype(np.float32)

            mb_obs[t] = obs_norm
            mb_masks[t] = masks
            mb_actions[t] = actions
            mb_logprobs[t] = logprobs
            mb_values[t] = values

            next_obs_list = []
            next_mask_list = []

            for i, env in enumerate(envs):
                next_obs, env_reward, done, info = env.step(int(actions[i]))
                learning_reward, terms = compute_learning_reward(info, cfg)

                mb_rewards[t, i] = float(learning_reward)
                mb_dones[t, i] = float(done)

                step_Ug.append(terms["U_generation"])
                step_Um.append(terms["U_maintenance"])
                step_Ur.append(terms["U_reliability"])
                step_R.append(terms["R_after_for_reward"])
                step_cost.append(terms["maintenance_cost_for_reward_CNY"])
                step_rel_penalty.append(terms.get("reliability_penalty_for_reward_CNY", 0.0))
                step_cm_penalty.append(terms.get("corrective_penalty_for_reward_CNY", 0.0))
                step_risk_reduction_credit.append(terms.get("risk_reduction_credit_for_reward_CNY", 0.0))
                step_derating_load_credit.append(terms.get("derating_load_credit_for_reward_CNY", 0.0))
                step_bottleneck_action_credit.append(terms.get("bottleneck_action_credit_for_reward_CNY", 0.0))
                step_severe_repair_credit.append(terms.get("severe_repair_credit_for_reward_CNY", 0.0))
                step_warning_repair_credit.append(terms.get("warning_repair_credit_for_reward_CNY", 0.0))
                step_severe_unresolved_penalty.append(terms.get("severe_unresolved_penalty_for_reward_CNY", 0.0))
                step_deep_derating_penalty.append(terms.get("deep_derating_penalty_for_reward_CNY", 0.0))
                step_mild_derating_preference_credit.append(terms.get("mild_derating_preference_credit_for_reward_CNY", 0.0))
                step_joint_oppom_credit.append(terms.get("joint_oppom_credit_for_reward_CNY", 0.0))
                step_bottleneck_match_credit.append(terms.get("bottleneck_component_match_credit_for_reward_CNY", 0.0))
                step_pending_activation_credit.append(terms.get("pending_activation_credit_for_reward_CNY", 0.0))
                step_pending_waiting_credit.append(terms.get("pending_waiting_credit_for_reward_CNY", 0.0))
                step_pending_pm_resolution_credit.append(terms.get("pending_pm_resolution_credit_for_reward_CNY", 0.0))
                step_cross_day_oppom_credit.append(terms.get("cross_day_oppom_credit_for_reward_CNY", 0.0))
                step_severe_continue_penalty.append(terms.get("severe_continue_penalty_for_reward_CNY", 0.0))
                step_pending_expire_penalty.append(terms.get("pending_expire_penalty_for_reward_CNY", 0.0))
                step_pending_cm_failure_penalty.append(terms.get("pending_cm_failure_penalty_for_reward_CNY", 0.0))
                step_derating_revenue_loss.append(terms.get("derating_revenue_loss_for_logging_CNY", 0.0))
                step_reward_raw_cny.append(terms.get("learning_reward_raw_CNY", 0.0))

                if done:
                    envs[i] = make_env(env_mod, seed=cfg.seed + 1000 * i + update, horizon_days=cfg.horizon_days)
                    next_obs = training_reset_env(envs[i], cfg, train_rngs[i])

                next_obs_list.append(next_obs)
                next_mask_list.append(get_action_mask(envs[i], cfg))

            obs_list = next_obs_list
            mask_list = next_mask_list

        # Bootstrap values
        obs_rms.update(np.asarray(obs_list, dtype=np.float32))
        next_obs_norm = np.asarray([obs_rms.normalize(o) for o in obs_list], dtype=np.float32)
        next_masks = np.asarray(mask_list, dtype=np.float32)
        with torch.no_grad():
            _, next_values_t = model.get_dist_value(
                torch.as_tensor(next_obs_norm, dtype=torch.float32, device=device),
                torch.as_tensor(next_masks, dtype=torch.float32, device=device),
            )
        next_values = next_values_t.cpu().numpy().astype(np.float32)

        # GAE(lambda)
        advantages = np.zeros_like(mb_rewards, dtype=np.float32)
        last_gae = np.zeros(cfg.num_envs, dtype=np.float32)
        for t in reversed(range(cfg.rollout_steps)):
            if t == cfg.rollout_steps - 1:
                next_nonterminal = 1.0 - mb_dones[t]
                next_value = next_values
            else:
                next_nonterminal = 1.0 - mb_dones[t]
                next_value = mb_values[t + 1]

            delta = mb_rewards[t] + cfg.gamma * next_value * next_nonterminal - mb_values[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
            advantages[t] = last_gae

        returns = advantages + mb_values

        # Flatten rollout
        b_obs = mb_obs.reshape(-1, obs_dim)
        b_masks = mb_masks.reshape(-1, action_dim)
        b_actions = mb_actions.reshape(-1)
        b_logprobs = mb_logprobs.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = mb_values.reshape(-1)

        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1.0e-8)

        batch_size = b_obs.shape[0]
        indices = np.arange(batch_size)

        clipfracs = []
        approx_kls = []
        policy_losses = []
        value_losses = []
        entropy_losses = []
        total_losses = []

        for epoch in range(cfg.ppo_epochs):
            np.random.shuffle(indices)

            for start in range(0, batch_size, cfg.minibatch_size):
                end = start + cfg.minibatch_size
                mb_idx = indices[start:end]

                obs_t = torch.as_tensor(b_obs[mb_idx], dtype=torch.float32, device=device)
                mask_t = torch.as_tensor(b_masks[mb_idx], dtype=torch.float32, device=device)
                action_t = torch.as_tensor(b_actions[mb_idx], dtype=torch.long, device=device)
                old_logprob_t = torch.as_tensor(b_logprobs[mb_idx], dtype=torch.float32, device=device)
                advantage_t = torch.as_tensor(b_advantages[mb_idx], dtype=torch.float32, device=device)
                return_t = torch.as_tensor(b_returns[mb_idx], dtype=torch.float32, device=device)
                old_value_t = torch.as_tensor(b_values[mb_idx], dtype=torch.float32, device=device)

                dist, value_t = model.get_dist_value(obs_t, mask_t)
                new_logprob_t = dist.log_prob(action_t)
                entropy_t = dist.entropy().mean()

                logratio = new_logprob_t - old_logprob_t
                ratio = torch.exp(logratio)

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()

                if bool(getattr(cfg, "use_dual_clip_ppo", True)):
                    policy_loss = dual_clip_ppo_policy_loss(
                        ratio=ratio,
                        advantage=advantage_t,
                        clip_coef=cfg.clip_coef,
                        dual_clip_coef=cfg.dual_clip_coef,
                    )
                else:
                    pg_loss_unclipped = -advantage_t * ratio
                    pg_loss_clipped = -advantage_t * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    policy_loss = torch.max(pg_loss_unclipped, pg_loss_clipped).mean()

                value_pred_clipped = old_value_t + torch.clamp(value_t - old_value_t, -cfg.value_clip_coef, cfg.value_clip_coef)
                if bool(getattr(cfg, "use_huber_value_loss", True)):
                    value_loss_unclipped = F.huber_loss(value_t, return_t, delta=cfg.value_huber_delta, reduction="none")
                    value_loss_clipped = F.huber_loss(value_pred_clipped, return_t, delta=cfg.value_huber_delta, reduction="none")
                    value_loss = torch.max(value_loss_unclipped, value_loss_clipped).mean()
                else:
                    value_loss_unclipped = (value_t - return_t).pow(2)
                    value_loss_clipped = (value_pred_clipped - return_t).pow(2)
                    value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

                loss = policy_loss + cfg.value_loss_coef * value_loss - entropy_coef * entropy_t

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                clipfracs.append(float(clipfrac.item()))
                approx_kls.append(float(approx_kl.item()))
                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropy_losses.append(float(entropy_t.item()))
                total_losses.append(float(loss.item()))

            if np.mean(approx_kls[-max(1, math.ceil(batch_size / cfg.minibatch_size)):]) > cfg.target_kl:
                break

        action_counts = np.bincount(b_actions, minlength=action_dim)
        mask_avail = b_masks.mean(axis=0)
        continue_action_count = int(action_counts[no_maintenance_action_ids].sum()) if no_maintenance_action_ids else 0
        minor_group_action_count = int(action_counts[minor_action_ids].sum()) if minor_action_ids else 0
        major_group_action_count = int(action_counts[major_action_ids].sum()) if major_action_ids else 0
        normal_operation_action_count = int(action_counts[normal_operation_action_ids].sum()) if normal_operation_action_ids else 0
        mild_derating_action_count = int(action_counts[mild_derating_action_ids].sum()) if mild_derating_action_ids else 0
        deep_derating_action_count = int(action_counts[deep_derating_action_ids].sum()) if deep_derating_action_ids else 0
        mask_continue_availability = float(mask_avail[no_maintenance_action_ids].sum()) if no_maintenance_action_ids else 0.0
        mask_minor_availability = float(mask_avail[minor_action_ids].sum()) if minor_action_ids else 0.0
        mask_major_availability = float(mask_avail[major_action_ids].sum()) if major_action_ids else 0.0
        mask_minor_any_availability = float(np.mean(b_masks[:, minor_action_ids].sum(axis=1) > 0.5)) if minor_action_ids else 0.0
        mask_major_any_availability = float(np.mean(b_masks[:, major_action_ids].sum(axis=1) > 0.5)) if major_action_ids else 0.0

        train_row = {
            "update": int(update),
            "global_steps": int(update * cfg.rollout_steps * cfg.num_envs),
            "mean_learning_reward": float(np.mean(mb_rewards)),
            "sum_rollout_reward": float(np.sum(mb_rewards)),
            "mean_U_generation": float(np.mean(step_Ug)) if step_Ug else np.nan,
            "mean_U_maintenance": float(np.mean(step_Um)) if step_Um else np.nan,
            "mean_U_reliability": float(np.mean(step_Ur)) if step_Ur else np.nan,
            "mean_R_after_for_reward": float(np.mean(step_R)) if step_R else np.nan,
            "mean_maintenance_cost_for_reward_CNY": float(np.mean(step_cost)) if step_cost else np.nan,
            "mean_reliability_penalty_for_reward_CNY": float(np.mean(step_rel_penalty)) if step_rel_penalty else np.nan,
            "mean_corrective_penalty_for_reward_CNY": float(np.mean(step_cm_penalty)) if step_cm_penalty else np.nan,
            "mean_risk_reduction_credit_for_reward_CNY": float(np.mean(step_risk_reduction_credit)) if step_risk_reduction_credit else np.nan,
            "mean_derating_load_credit_for_reward_CNY": float(np.mean(step_derating_load_credit)) if step_derating_load_credit else np.nan,
            "mean_bottleneck_action_credit_for_reward_CNY": float(np.mean(step_bottleneck_action_credit)) if step_bottleneck_action_credit else np.nan,
            "mean_severe_repair_credit_for_reward_CNY": float(np.mean(step_severe_repair_credit)) if step_severe_repair_credit else np.nan,
            "mean_warning_repair_credit_for_reward_CNY": float(np.mean(step_warning_repair_credit)) if step_warning_repair_credit else np.nan,
            "mean_severe_unresolved_penalty_for_reward_CNY": float(np.mean(step_severe_unresolved_penalty)) if step_severe_unresolved_penalty else np.nan,
            "mean_deep_derating_penalty_for_reward_CNY": float(np.mean(step_deep_derating_penalty)) if step_deep_derating_penalty else np.nan,
            "mean_mild_derating_preference_credit_for_reward_CNY": float(np.mean(step_mild_derating_preference_credit)) if step_mild_derating_preference_credit else np.nan,
            "mean_joint_oppom_credit_for_reward_CNY": float(np.mean(step_joint_oppom_credit)) if step_joint_oppom_credit else np.nan,
            "mean_bottleneck_match_credit_for_reward_CNY": float(np.mean(step_bottleneck_match_credit)) if step_bottleneck_match_credit else np.nan,
            "mean_pending_activation_credit_for_reward_CNY": float(np.mean(step_pending_activation_credit)) if step_pending_activation_credit else np.nan,
            "mean_pending_waiting_credit_for_reward_CNY": float(np.mean(step_pending_waiting_credit)) if step_pending_waiting_credit else np.nan,
            "mean_pending_pm_resolution_credit_for_reward_CNY": float(np.mean(step_pending_pm_resolution_credit)) if step_pending_pm_resolution_credit else np.nan,
            "mean_cross_day_oppom_credit_for_reward_CNY": float(np.mean(step_cross_day_oppom_credit)) if step_cross_day_oppom_credit else np.nan,
            "mean_severe_continue_penalty_for_reward_CNY": float(np.mean(step_severe_continue_penalty)) if step_severe_continue_penalty else np.nan,
            "mean_pending_expire_penalty_for_reward_CNY": float(np.mean(step_pending_expire_penalty)) if step_pending_expire_penalty else np.nan,
            "mean_pending_cm_failure_penalty_for_reward_CNY": float(np.mean(step_pending_cm_failure_penalty)) if step_pending_cm_failure_penalty else np.nan,
            "mean_derating_revenue_loss_CNY": float(np.mean(step_derating_revenue_loss)) if step_derating_revenue_loss else np.nan,
            "mean_learning_reward_raw_CNY": float(np.mean(step_reward_raw_cny)) if step_reward_raw_cny else np.nan,
            "loss": float(np.mean(total_losses)) if total_losses else np.nan,
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else np.nan,
            "value_loss": float(np.mean(value_losses)) if value_losses else np.nan,
            "entropy": float(np.mean(entropy_losses)) if entropy_losses else np.nan,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else np.nan,
            "clipfrac": float(np.mean(clipfracs)) if clipfracs else np.nan,
            "entropy_coef": float(entropy_coef),
            "continue_action_count": int(continue_action_count),
            "minor_group_action_count": int(minor_group_action_count),
            "major_group_action_count": int(major_group_action_count),
            "normal_operation_action_count": int(normal_operation_action_count),
            "mild_derating_action_count": int(mild_derating_action_count),
            "deep_derating_action_count": int(deep_derating_action_count),
            "mask_continue_availability": float(mask_continue_availability),
            "mask_minor_action_count_mean": float(mask_minor_availability),
            "mask_major_action_count_mean": float(mask_major_availability),
            "mask_minor_any_availability": float(mask_minor_any_availability),
            "mask_major_any_availability": float(mask_major_any_availability),
            "elapsed_min": float((time.time() - start_time) / 60.0),
        }
        training_rows.append(train_row)

        if update == 1 or update % cfg.eval_interval_updates == 0:
            eval_summaries = []
            first_daily = None
            for k in range(cfg.eval_episodes):
                summary, daily_df = evaluate_policy(
                    model=model,
                    env_mod=env_mod,
                    cfg=cfg,
                    obs_rms=obs_rms,
                    seed=cfg.seed + 90000 + k,
                    save_daily=(k == 0),
                )
                eval_summaries.append(summary)
                if k == 0:
                    first_daily = daily_df

            eval_df = pd.DataFrame(eval_summaries)
            eval_mean = eval_df.mean(numeric_only=True).to_dict()
            eval_row = {"update": int(update)}
            eval_row.update({f"eval_mean_{k}": v for k, v in eval_mean.items()})
            eval_rows.append(eval_row)

            mean_summary_for_score = {
                "cumulative_net_profit_CNY": eval_mean.get("cumulative_net_profit_CNY", -1.0e18),
                "balanced_score": eval_mean.get("balanced_score", -1.0e18),
                "risk_first_score": eval_mean.get("risk_first_score", -1.0e18),
            }
            # Use the full evaluation mean for v16 risk-aware snapshot selection.
            mean_summary_for_score.update(eval_mean)
            score = get_snapshot_score(mean_summary_for_score, cfg)

            improved = False
            if update >= int(cfg.best_selection_start_update) and score > best_score + float(cfg.early_stop_min_delta):
                improved = True
                no_improve_eval_count = 0
                best_score = score
                best_update = update
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "obs_rms_mean": obs_rms.mean,
                        "obs_rms_var": obs_rms.var,
                        "obs_rms_count": obs_rms.count,
                        "config": asdict(cfg),
                        "best_update": best_update,
                        "best_score": best_score,
                        "obs_dim": obs_dim,
                        "action_dim": action_dim,
                    },
                    save_dir / "best_masked_ppo_actor_critic.pt",
                )
                # Save both the first deterministic daily trace and the mean
                # evaluation summary used for snapshot selection.  This avoids
                # confusing the best daily log with the final re-evaluation
                # summary under a different seed.
                if first_daily is not None:
                    first_daily.to_csv(save_dir / "table_Masked_PPO_best_daily_log.csv", index=False, encoding="utf-8-sig")
                    first_best_summary = summarize_daily_df(first_daily, cfg)
                    pd.DataFrame([first_best_summary]).to_csv(
                        save_dir / "table_Masked_PPO_best_summary_from_best_daily.csv",
                        index=False,
                        encoding="utf-8-sig",
                    )
                best_mean_summary = dict(eval_mean)
                best_mean_summary["best_update"] = int(best_update)
                best_mean_summary["best_score"] = float(best_score)
                pd.DataFrame([best_mean_summary]).to_csv(
                    save_dir / "table_Masked_PPO_best_eval_mean_summary.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

            elif update >= int(cfg.best_selection_start_update):
                no_improve_eval_count += 1

            print(
                f"[Update {update:04d}] "
                f"loss={train_row['loss']:.4f}, "
                f"rew={train_row['mean_learning_reward']:.4f}, "
                f"eval_profit={eval_mean.get('cumulative_net_profit_CNY', np.nan):.3e}, "
                f"risk={eval_mean.get('high_risk_days', np.nan):.1f}, "
                f"minor={eval_mean.get('minor_count', np.nan):.1f}, "
                f"major={eval_mean.get('major_count', np.nan):.1f}, "
                f"fail={eval_mean.get('failure_count', np.nan):.1f}, "
                f"best={best_update}"
            )

            if (
                bool(cfg.early_stop_enabled)
                and update >= int(cfg.early_stop_min_update)
                and no_improve_eval_count >= int(cfg.early_stop_patience_evals)
                and best_update > 0
            ):
                early_stop_triggered = True
                print(
                    f"[Early stop] No improvement for {no_improve_eval_count} evaluation rounds. "
                    f"Best update={best_update}, best score={best_score:.6f}."
                )
                pd.DataFrame(training_rows).to_csv(save_dir / "table_Masked_PPO_training_log.csv", index=False, encoding="utf-8-sig")
                pd.DataFrame(eval_rows).to_csv(save_dir / "table_Masked_PPO_snapshot_eval_log.csv", index=False, encoding="utf-8-sig")
                break

        if update % 20 == 0:
            pd.DataFrame(training_rows).to_csv(save_dir / "table_Masked_PPO_training_log.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(eval_rows).to_csv(save_dir / "table_Masked_PPO_snapshot_eval_log.csv", index=False, encoding="utf-8-sig")

    # Final evaluation with best checkpoint.
    checkpoint_path = save_dir / "best_masked_ppo_actor_critic.pt"
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        obs_rms.mean = ckpt["obs_rms_mean"]
        obs_rms.var = ckpt["obs_rms_var"]
        obs_rms.count = ckpt["obs_rms_count"]

    final_summary, final_daily = evaluate_policy(
        model=model,
        env_mod=env_mod,
        cfg=cfg,
        obs_rms=obs_rms,
        seed=cfg.seed + 777,
        save_daily=True,
    )

    final_daily.to_csv(save_dir / "table_Masked_PPO_final_daily_log.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([final_summary]).to_csv(save_dir / "table_Masked_PPO_final_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(training_rows).to_csv(save_dir / "table_Masked_PPO_training_log.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(eval_rows).to_csv(save_dir / "table_Masked_PPO_snapshot_eval_log.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([asdict(cfg)]).to_csv(save_dir / "table_Masked_PPO_config.csv", index=False, encoding="utf-8-sig")

    # Ensure the plotting interface always has the two required PPO CSV files.
    best_daily_path = save_dir / "table_Masked_PPO_best_daily_log.csv"
    if not best_daily_path.exists():
        final_daily.to_csv(best_daily_path, index=False, encoding="utf-8-sig")
        pd.DataFrame([final_summary]).to_csv(save_dir / "table_Masked_PPO_best_summary_from_best_daily.csv", index=False, encoding="utf-8-sig")
    save_plot_interface_files(save_dir, cfg, best_daily_path=best_daily_path)

    # Generate journal-style algorithm figures from saved logs.
    if bool(getattr(cfg, "generate_internal_algorithm_figures", True)):
        try:
            generate_algorithm_figures(save_dir, cfg)
        except Exception as exc:
            print(f"[Figure] Figure generation failed: {exc}")

    print("=" * 96)
    print("Improved Factorized Dual-Clip Masked PPO training finished.")
    print(f"Best update: {best_update}, best score: {best_score:.6f}, early_stop={early_stop_triggered}")
    print(pd.DataFrame([final_summary]).to_string(index=False))
    print(f"Outputs saved to: {save_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--out", type=Path, default=Path("results/training"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = args.out if not args.smoke else args.out / "smoke"
    out.mkdir(parents=True, exist_ok=False)
    cfg = PPOConfig(env_file_path=str(Path(__file__).resolve().with_name("rl_env.py")),
                    save_dir=str(out.resolve()), device=args.device,
                    generate_internal_algorithm_figures=False)
    torch.set_num_threads(1)
    if args.smoke:
        cfg.horizon_days = 128
        cfg.num_envs = 2
        cfg.total_updates = cfg.eval_episodes = cfg.best_selection_start_update = 1
        cfg.rollout_steps = cfg.minibatch_size = 32
        cfg.early_stop_enabled = False
        cfg.best_score_mode = "balanced"
    train(cfg)
