"""Reference CBM and rule-based opportunistic maintenance."""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# =============================================================================
def finite_float(x: Any, default: float = 0.0) -> float:
    try:
        y = float(x)
        return y if math.isfinite(y) else default
    except Exception:
        return default


def numeric_series(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").fillna(default)


def split_components(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, float) and not math.isfinite(x):
        return []
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return []
    return [v.strip() for v in s.replace(";", ",").split(",") if v.strip()]


def join_components(comps: Iterable[str]) -> str:
    return ",".join([str(c) for c in comps if str(c).strip()])


def load_env_module(env_path: Optional[str] = None):
    candidates: List[str] = []
    if env_path:
        explicit = str(Path(env_path).expanduser())
        if not os.path.isfile(explicit):
            raise FileNotFoundError(f"Explicit environment file not found: {explicit}")
        candidates.append(explicit)
    cwd = os.getcwd()
    if not env_path:
        candidates.extend([
        os.path.join(cwd, "rl_env.py"),
        os.path.join(cwd, "rl_env_final_RL_OppOM_v57_soft_derating_control.py"),
        ])
    for p in candidates:
        if p and os.path.exists(p):
            spec = importlib.util.spec_from_file_location("rl_env_for_v57_baselines", p)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules["rl_env_for_v57_baselines"] = module
            spec.loader.exec_module(module)
            print(f"[baseline] Loaded environment: {p}")
            return module, p
    raise FileNotFoundError("Cannot locate v57 rl_env.py. Pass --env explicitly.")

# =============================================================================
# Shared evaluation environment
# =============================================================================
def _first_existing_column(df: pd.DataFrame, names: Sequence[str]) -> Optional[str]:
    for name in names:
        if name in df.columns:
            return name
    return None


def _numeric_column(df: pd.DataFrame, names: Sequence[str], default: Optional[float] = None) -> pd.Series:
    col = _first_existing_column(df, names)
    if col is None:
        if default is None:
            raise KeyError(f"None of the required columns exists: {list(names)}")
        return pd.Series(float(default), index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce")


def prepare_shared_environment(
    env_mod,
    reference_daily_path: Optional[str],
    daily_environment_path: Optional[str],
    horizon_days: int,
    seed: int,
) -> Tuple[pd.DataFrame, str]:
    """Create one immutable daily environment shared by all comparison strategies.

    Priority:
      1. PPO best/final daily log supplied through --reference_daily. This exactly
         reproduces the wind and base-energy sequence used by that PPO evaluation.
      2. Explicit daily_environment.csv supplied through --daily_environment.
      3. The environment module's default loader. This last option is retained only
         for backward compatibility and may fall back to a seed-generated sequence.
    """
    horizon_days = int(horizon_days)
    rated_power_kw = float(getattr(env_mod, "RATED_POWER_KW", 1800.0))
    days_per_year = float(getattr(env_mod, "DAYS_PER_YEAR", 365.0))

    if reference_daily_path and daily_environment_path:
        raise ValueError("Use only one of --reference_daily and --daily_environment.")

    if reference_daily_path:
        p = Path(reference_daily_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"PPO reference daily log not found: {p}")
        raw = pd.read_csv(p)
        if len(raw) < horizon_days:
            raise ValueError(
                f"PPO reference daily log has only {len(raw)} rows, "
                f"but {horizon_days} rows are required."
            )
        raw = raw.iloc[:horizon_days].copy().reset_index(drop=True)

        day = _numeric_column(raw, ["day", "sim_day", "current_day"], default=0.0)
        if _first_existing_column(raw, ["day", "sim_day", "current_day"]) is None:
            day = pd.Series(np.arange(horizon_days), dtype="float64")
        day = day.interpolate().bfill().ffill().fillna(pd.Series(np.arange(horizon_days), index=raw.index))

        if _first_existing_column(raw, ["time_year"]) is not None:
            time_year = _numeric_column(raw, ["time_year"]).interpolate().bfill().ffill()
        else:
            time_year = day / days_per_year

        wind = _numeric_column(raw, ["wind_speed", "wind_speed_mps", "WindSpeed", "wind", "v"])
        wind = wind.interpolate().bfill().ffill()
        if wind.isna().any():
            raise ValueError("The PPO reference daily log contains unresolved wind-speed values.")
        wind = wind.clip(0.0, 25.0)

        base_energy_col = _first_existing_column(
            raw,
            ["base_energy_kWh", "potential_energy_before_maintenance_kWh"],
        )
        base_power_col = _first_existing_column(raw, ["base_power_kw", "base_power_kW"])

        if base_energy_col is not None:
            base_energy = pd.to_numeric(raw[base_energy_col], errors="coerce").interpolate().bfill().ffill()
            base_power = base_energy / 24.0
        elif base_power_col is not None:
            base_power = pd.to_numeric(raw[base_power_col], errors="coerce").interpolate().bfill().ffill()
            base_energy = base_power * 24.0
        elif hasattr(env_mod, "_power_curve_kw"):
            base_power = pd.Series(env_mod._power_curve_kw(wind.to_numpy()), index=raw.index, dtype="float64")
            base_energy = base_power * 24.0
        else:
            raise KeyError(
                "The PPO reference log contains neither base_energy_kWh nor base_power_kw, "
                "and the environment module does not expose _power_curve_kw()."
            )

        base_power = base_power.clip(0.0, rated_power_kw)
        base_energy = base_energy.clip(lower=0.0)

        if _first_existing_column(raw, ["load_index"]) is not None:
            load_index = _numeric_column(raw, ["load_index"]).interpolate().bfill().ffill()
        else:
            load_index = base_power / max(rated_power_kw, 1.0e-12)
        load_index = load_index.clip(0.0, 1.0)

        if _first_existing_column(raw, ["load_factor"]) is not None:
            load_factor = _numeric_column(raw, ["load_factor"]).interpolate().bfill().ffill()
        else:
            load_factor = (wind / 12.0) ** 2
        load_factor = load_factor.clip(0.25, 2.5)

        env_df = pd.DataFrame({
            "day": day.astype(int),
            "time_year": time_year.astype(float),
            "wind_speed": wind.astype(float),
            "wind_speed_mps": wind.astype(float),
            "base_power_kw": base_power.astype(float),
            "base_power_kW": base_power.astype(float),
            "base_energy_kWh": base_energy.astype(float),
            "load_index": load_index.astype(float),
            "load_factor": load_factor.astype(float),
        })
        source = f"ppo_reference_daily:{p.resolve()}"

    elif daily_environment_path:
        p = Path(daily_environment_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Shared daily environment file not found: {p}")
        env_df = env_mod.load_daily_environment(
            path=str(p),
            horizon_days=horizon_days,
            seed=int(seed),
        ).copy()
        source = f"daily_environment_csv:{p.resolve()}"

    else:
        env_df = env_mod.load_daily_environment(
            horizon_days=horizon_days,
            seed=int(seed),
        ).copy()
        source = f"environment_default_loader:seed={int(seed)}"
        print(
            "[WARNING] Neither --reference_daily nor --daily_environment was supplied. "
            "The environment loader may silently fall back to a synthetic sequence."
        )

    if len(env_df) != horizon_days:
        raise ValueError(f"Shared environment length mismatch: {len(env_df)} != {horizon_days}")

    required = ["wind_speed", "base_energy_kWh"]
    missing = [c for c in required if c not in env_df.columns]
    if missing:
        raise KeyError(f"Shared environment is missing required columns: {missing}")

    for col in ["wind_speed", "base_energy_kWh"]:
        env_df[col] = pd.to_numeric(env_df[col], errors="coerce")
        if env_df[col].isna().any():
            raise ValueError(f"Shared environment column contains NaN values: {col}")

    return env_df.reset_index(drop=True), source


def verify_strategy_environment(
    strategy_daily: pd.DataFrame,
    shared_env_df: pd.DataFrame,
    strategy_name: str,
    atol_kwh: float = 1.0e-6,
) -> None:
    """Fail immediately if a strategy did not use the prescribed common environment."""
    if len(strategy_daily) != len(shared_env_df):
        raise RuntimeError(
            f"[{strategy_name}] daily length mismatch: "
            f"{len(strategy_daily)} != {len(shared_env_df)}"
        )

    actual_base = pd.to_numeric(strategy_daily["base_energy_kWh"], errors="coerce").to_numpy(float)
    expected_base = pd.to_numeric(shared_env_df["base_energy_kWh"], errors="coerce").to_numpy(float)
    max_base_error = float(np.max(np.abs(actual_base - expected_base)))
    if not np.isfinite(max_base_error) or max_base_error > atol_kwh:
        raise RuntimeError(
            f"[{strategy_name}] base-energy sequence differs from the shared environment; "
            f"maximum absolute error = {max_base_error:.9f} kWh."
        )

    if "wind_speed" in strategy_daily.columns:
        actual_wind = pd.to_numeric(strategy_daily["wind_speed"], errors="coerce").to_numpy(float)
        expected_wind = pd.to_numeric(shared_env_df["wind_speed"], errors="coerce").to_numpy(float)
        max_wind_error = float(np.max(np.abs(actual_wind - expected_wind)))
        if not np.isfinite(max_wind_error) or max_wind_error > 1.0e-9:
            raise RuntimeError(
                f"[{strategy_name}] wind sequence differs from the shared environment; "
                f"maximum absolute error = {max_wind_error:.12f} m/s."
            )


def save_shared_environment_manifest(
    outdir: str,
    shared_env_df: pd.DataFrame,
    source: str,
    seed: int,
) -> None:
    os.makedirs(outdir, exist_ok=True)
    env_path = Path(outdir) / "shared_environment_used.csv"
    shared_env_df.to_csv(env_path, index=False, encoding="utf-8-sig")
    manifest = pd.DataFrame([{
        "environment_source": source,
        "evaluation_seed": int(seed),
        "horizon_days": int(len(shared_env_df)),
        "potential_energy_kWh": float(pd.to_numeric(shared_env_df["base_energy_kWh"], errors="coerce").sum()),
        "mean_wind_speed_mps": float(pd.to_numeric(shared_env_df["wind_speed"], errors="coerce").mean()),
        "shared_environment_file": str(env_path),
    }])
    manifest.to_csv(Path(outdir) / "shared_environment_manifest.csv", index=False, encoding="utf-8-sig")


# =============================================================================
# Environment subclasses
# =============================================================================

def make_env_classes(env_mod, cfg):
    """Build transparent CBM and practical Rule-based OppM environments.

    The baseline subclasses override only decision-facing candidate logic.  The
    physical degradation, repair effects, costs, weather constraints and power
    model remain exactly those of the shared RL environment.
    """
    R_FAILURE = float(getattr(env_mod, "R_FAILURE_THRESHOLD", 0.01))
    PRICE = float(getattr(env_mod, "ELECTRICITY_PRICE_CNY_PER_KWH", 0.50))
    REVENUE_SCALE = float(getattr(env_mod, "POWER_REVENUE_SCALE", 1.0))

    class ReliabilityCBMEnv(env_mod.WindTurbineMaintenanceEnv):
        """Conventional inspection-based CBM: no opportunity timing and no DR."""

        def _minor_opportunity_candidates(self, r_dict=None, low_revenue: Optional[bool] = None) -> List[str]:
            return []

        def _internal_opportunity_minor_candidates(self, r_dict=None) -> List[str]:
            return []

        def _replacement_candidates(self, r_dict=None) -> List[str]:
            r_dict = self._all_R() if r_dict is None else r_dict
            out = [
                c for c, rv in r_dict.items()
                if R_FAILURE < finite_float(rv, 1.0) <= float(cfg.cbm_major_trigger_R)
            ]
            out.sort(key=lambda c: finite_float(r_dict.get(c, 1.0), 1.0))
            return out

        def _minor_trigger_candidates(self, r_dict=None) -> List[str]:
            r_dict = self._all_R() if r_dict is None else r_dict
            out: List[str] = []
            for comp, rv in r_dict.items():
                r = finite_float(rv, 1.0)
                if float(cfg.cbm_major_trigger_R) < r <= float(cfg.cbm_minor_trigger_R):
                    try:
                        effective = bool(self._minor_effective(comp, r))
                    except Exception:
                        effective = True
                    if effective:
                        out.append(comp)
            out.sort(key=lambda c: finite_float(r_dict.get(c, 1.0), 1.0))
            return out

        def _minor_candidates(self, r_dict=None) -> List[str]:
            return self._minor_trigger_candidates(r_dict)

    class RuleBasedOppMEnv(env_mod.WindTurbineMaintenanceEnv):
        """Practical OppM without DR and without full-horizon weather foresight.

        Key restrictions:
        1. The same 0.60/0.35 minor/major thresholds as conventional CBM.
        2. A low-revenue opportunity is determined only from past observations
           using a rolling quantile; the full 19-year test trajectory is never
           used to set the threshold.
        3. Opportunity add-on repair is restricted to a narrow reliability band.
        4. At most one additional component may share a window; the runner adds
           explicit incremental downtime for that additional task.
        """

        def __init__(self, *args, **kwargs):
            # Base construction calls reset() and therefore the overridden
            # opportunity methods before subclass initialization is complete.
            self._oppm_past_threshold_series = np.asarray([np.nan], dtype=float)
            super().__init__(*args, **kwargs)
            revenue = (
                pd.to_numeric(self.env_df.get("base_energy_kWh", 0.0), errors="coerce")
                .fillna(0.0)
                .clip(lower=0.0)
                * PRICE
                * REVENUE_SCALE
            )
            lookback = max(1, int(cfg.oppm_opportunity_lookback_days))
            min_history = max(1, min(int(cfg.oppm_opportunity_min_history_days), lookback))
            quantile = float(np.clip(cfg.oppm_opportunity_quantile, 0.01, 0.50))
            # shift(1) is essential: today's decision can use only previous days.
            self._oppm_past_threshold_series = (
                revenue.shift(1)
                .rolling(window=lookback, min_periods=min_history)
                .quantile(quantile)
                .to_numpy(dtype=float)
            )

        def _oppm_threshold_today(self) -> float:
            idx = min(max(int(self.current_day), 0), len(self._oppm_past_threshold_series) - 1)
            value = float(self._oppm_past_threshold_series[idx])
            return value if math.isfinite(value) else float("nan")

        def _is_external_opportunity_window(self, row: Optional[pd.Series] = None) -> bool:
            threshold = self._oppm_threshold_today()
            if not math.isfinite(threshold):
                return False
            row = self._get_row() if row is None else row
            return bool(self._potential_revenue_from_row(row) <= threshold)

        def _external_opportunity_score(self, row: Optional[pd.Series] = None) -> float:
            threshold = self._oppm_threshold_today()
            if not math.isfinite(threshold) or threshold <= 1.0e-12:
                return 0.0
            row = self._get_row() if row is None else row
            potential = float(self._potential_revenue_from_row(row))
            return float(np.clip((threshold - potential) / threshold, 0.0, 1.0))

        def _replacement_candidates(self, r_dict=None) -> List[str]:
            r_dict = self._all_R() if r_dict is None else r_dict
            out = [
                c for c, rv in r_dict.items()
                if R_FAILURE < finite_float(rv, 1.0) <= float(cfg.oppm_major_trigger_R)
            ]
            out.sort(key=lambda c: finite_float(r_dict.get(c, 1.0), 1.0))
            return out

        def _minor_trigger_candidates(self, r_dict=None) -> List[str]:
            r_dict = self._all_R() if r_dict is None else r_dict
            out: List[str] = []
            for comp, rv in r_dict.items():
                r = finite_float(rv, 1.0)
                if float(cfg.oppm_major_trigger_R) < r <= float(cfg.oppm_minor_trigger_R):
                    try:
                        effective = bool(self._minor_effective(comp, r))
                    except Exception:
                        effective = True
                    if effective:
                        out.append(comp)
            out.sort(key=lambda c: finite_float(r_dict.get(c, 1.0), 1.0))
            return out

        def _minor_opportunity_candidates(self, r_dict=None, low_revenue: Optional[bool] = None) -> List[str]:
            # Ignore the base environment's full-horizon low-revenue flag.  The
            # practical baseline always uses its own past-only rolling threshold,
            # including during the environment's action-feasibility check.
            low_revenue = self._is_external_opportunity_window()
            if not low_revenue:
                return []
            r_dict = self._all_R() if r_dict is None else r_dict
            out: List[str] = []
            for comp, rv in r_dict.items():
                r = finite_float(rv, 1.0)
                if float(cfg.oppm_minor_trigger_R) < r <= float(cfg.oppm_opportunity_upper_R):
                    try:
                        effective = bool(self._minor_effective(comp, r))
                    except Exception:
                        effective = True
                    if effective:
                        out.append(comp)
            out.sort(key=lambda c: finite_float(r_dict.get(c, 1.0), 1.0))
            return out

        def _internal_opportunity_minor_candidates(self, r_dict=None) -> List[str]:
            r_dict = self._all_R() if r_dict is None else r_dict
            out: List[str] = []
            for comp, rv in r_dict.items():
                r = finite_float(rv, 1.0)
                if float(cfg.oppm_major_trigger_R) < r <= float(cfg.oppm_internal_upper_R):
                    try:
                        effective = bool(self._minor_effective(comp, r))
                    except Exception:
                        effective = True
                    if effective:
                        out.append(comp)
            out.sort(key=lambda c: finite_float(r_dict.get(c, 1.0), 1.0))
            return out

        def _minor_candidates(self, r_dict=None) -> List[str]:
            r_dict = self._all_R() if r_dict is None else r_dict
            trigger = self._minor_trigger_candidates(r_dict)
            opportunity = self._minor_opportunity_candidates(
                r_dict,
                low_revenue=self._is_external_opportunity_window(),
            )
            return list(dict.fromkeys(trigger + opportunity))

    return ReliabilityCBMEnv, RuleBasedOppMEnv


# =============================================================================
# Action utilities for v57 93-dimensional joint action interface
# =============================================================================
def get_env_day(env) -> int:
    for attr in ["current_day", "current_sim_day", "day", "t", "step_count"]:
        if hasattr(env, attr):
            try:
                return int(getattr(env, attr))
            except Exception:
                pass
    return 0


def maintenance_desc(env, maintenance_action_id: int) -> Dict[str, Any]:
    if hasattr(env, "_decode_component_action"):
        return dict(env._decode_component_action(int(maintenance_action_id)))
    # fallback for 31-action maintenance map: 0 continue, 1-15 minor, 16-30 major
    return {"action_id": int(maintenance_action_id), "window_type": 0, "components": tuple(), "label": "continue"}


def joint_action_id(maintenance_action_id: int, operation_id: int = 0, maintenance_action_n: int = 31) -> int:
    return int(operation_id) * int(maintenance_action_n) + int(maintenance_action_id)


def exact_or_subset_action(
    env,
    window_type: int,
    target_components: Sequence[str],
    operation_id: int = 0,
    max_components: int = 2,
) -> int:
    """Return a valid v57 joint action id for selected components.

    Preference order:
    1. exact target subset, capped by max_components;
    2. smaller subsets containing the worst target component;
    3. any valid action intersecting target components.
    """
    target = [c for c in target_components if c]
    if not target:
        return 0
    target = target[:max(1, int(max_components))]
    mask = np.asarray(env.get_action_mask(), dtype=float)
    maint_n = int(getattr(env, "maintenance_action_n", 31))

    def valid_mid(mid: int) -> bool:
        aid = joint_action_id(mid, operation_id=operation_id, maintenance_action_n=maint_n)
        return 0 <= aid < len(mask) and mask[aid] > 0.5

    def comps_of(mid: int) -> Tuple[str, ...]:
        d = maintenance_desc(env, mid)
        return tuple(d.get("components", tuple()))

    candidates_by_size: List[Tuple[str, ...]] = []
    for k in range(min(len(target), int(max_components)), 0, -1):
        candidates_by_size.extend(tuple(x) for x in itertools.combinations(target, k))

    # Exact set preference.
    for wanted in candidates_by_size:
        wanted_set = set(wanted)
        for mid in range(1, maint_n):
            d = maintenance_desc(env, mid)
            if int(d.get("window_type", 0)) != int(window_type):
                continue
            if set(d.get("components", tuple())) == wanted_set and valid_mid(mid):
                return joint_action_id(mid, operation_id=operation_id, maintenance_action_n=maint_n)

    # Fallback: any valid action intersecting target; choose fewer components first to avoid over-repair.
    valid_options: List[Tuple[int, int, int]] = []  # (n_components, negative_overlap, mid)
    target_set = set(target)
    for mid in range(1, maint_n):
        d = maintenance_desc(env, mid)
        if int(d.get("window_type", 0)) != int(window_type):
            continue
        comps = set(d.get("components", tuple()))
        if not comps.intersection(target_set):
            continue
        if not valid_mid(mid):
            continue
        valid_options.append((len(comps), -len(comps.intersection(target_set)), mid))
    if valid_options:
        valid_options.sort()
        return joint_action_id(valid_options[0][2], operation_id=operation_id, maintenance_action_n=maint_n)
    return 0


def choose_major_action(env, major_candidates: Sequence[str], internal_minor: Sequence[str] = (), max_components: int = 2) -> int:
    r = env._all_R()
    major = sorted(list(dict.fromkeys(major_candidates)), key=lambda c: finite_float(r.get(c, 1.0), 1.0))
    internal = sorted([c for c in dict.fromkeys(internal_minor) if c not in major], key=lambda c: finite_float(r.get(c, 1.0), 1.0))
    targets = (major[:1] + internal)[:max_components]
    return exact_or_subset_action(env, 2, targets, operation_id=0, max_components=max_components)


def choose_minor_action(env, minor_candidates: Sequence[str], max_components: int = 2) -> int:
    r = env._all_R()
    targets = sorted(list(dict.fromkeys(minor_candidates)), key=lambda c: finite_float(r.get(c, 1.0), 1.0))[:max_components]
    return exact_or_subset_action(env, 1, targets, operation_id=0, max_components=max_components)


# =============================================================================
# Policies
# =============================================================================
def empty_pending() -> Dict[str, Any]:
    return {"action": 0, "due_day": -1, "source_day": -1, "reason": ""}


def cbm_is_inspection_day(day: int, cfg) -> bool:
    if day == 0:
        return bool(cfg.cbm_initial_inspection)
    return (int(day) % int(cfg.cbm_inspection_interval_days)) == 0


def pending_still_valid(env, pending_action: int) -> bool:
    try:
        r_dict = env._all_R()
        if int(pending_action) == 2:
            return len(env._replacement_candidates(r_dict)) > 0
        if int(pending_action) == 1:
            return len(env._minor_trigger_candidates(r_dict)) > 0
        return False
    except Exception:
        return False


def select_cbm_action(env, pending: Dict[str, Any], cfg) -> Tuple[int, Dict[str, Any]]:
    day = get_env_day(env)
    action_type = int(pending.get("action", 0) or 0)
    due = int(pending.get("due_day", -1) or -1)

    if action_type > 0 and day >= due:
        if pending_still_valid(env, action_type):
            if action_type == 2:
                aid = choose_major_action(env, env._replacement_candidates(), max_components=1)
            else:
                aid = choose_minor_action(env, env._minor_trigger_candidates(), max_components=1)
            if aid > 0:
                return aid, pending
        pending.clear(); pending.update(empty_pending())

    if not cbm_is_inspection_day(day, cfg):
        return 0, pending

    r = env._all_R()
    major = env._replacement_candidates(r)
    minor = env._minor_trigger_candidates(r)
    if major:
        pending.clear(); pending.update({"action": 2, "due_day": day + int(cfg.cbm_lead_days), "source_day": day, "reason": "major_candidate"})
    elif minor:
        pending.clear(); pending.update({"action": 1, "due_day": day + int(cfg.cbm_lead_days), "source_day": day, "reason": "minor_candidate"})
    else:
        return 0, pending

    if int(cfg.cbm_lead_days) <= 0:
        return select_cbm_action(env, pending, cfg)
    return 0, pending


def oppm_is_inspection_day(day: int, cfg) -> bool:
    if day == 0:
        return bool(cfg.oppm_initial_inspection)
    return (int(day) % int(cfg.oppm_inspection_interval_days)) == 0


def get_oppm_candidates(env, cfg) -> Dict[str, Any]:
    """Return practical OppM candidates using a past-only opportunity threshold."""
    r = env._all_R()
    row = env._get_row()
    potential_revenue = float(env._potential_revenue_from_row(row))
    threshold = float(env._oppm_threshold_today()) if hasattr(env, "_oppm_threshold_today") else float("nan")
    low_revenue = bool(env._is_external_opportunity_window(row)) if hasattr(env, "_is_external_opportunity_window") else False
    opportunity_score = float(env._external_opportunity_score(row)) if hasattr(env, "_external_opportunity_score") else 0.0

    major = list(env._replacement_candidates(r))
    minor_trigger = list(env._minor_trigger_candidates(r))
    minor_opp = list(env._minor_opportunity_candidates(r, low_revenue=low_revenue)) if low_revenue else []
    internal = [c for c in env._internal_opportunity_minor_candidates(r) if c not in major]

    return {
        "r": r,
        "low_revenue": bool(low_revenue),
        "external_opportunity_score": float(opportunity_score),
        "opportunity_threshold_CNY": threshold,
        "potential_revenue_CNY": potential_revenue,
        "major": major,
        "minor_trigger": minor_trigger,
        "minor_opp": minor_opp,
        "internal_minor": internal,
    }


def pending_oppm_action_feasible(env, action_type: int, cand: Dict[str, Any], cfg) -> int:
    if int(action_type) == 2 and cand["major"]:
        return choose_major_action(
            env,
            cand["major"],
            internal_minor=cand["internal_minor"],
            max_components=int(cfg.oppm_max_components_per_window),
        )
    if int(action_type) == 1 and cand["minor_trigger"]:
        # Opportunity-band components may piggyback only when a trigger component opens the window.
        candidates = list(dict.fromkeys(cand["minor_trigger"] + (cand["minor_opp"] if cand["low_revenue"] else [])))
        return choose_minor_action(env, candidates, max_components=int(cfg.oppm_max_components_per_window))
    return 0


def select_practical_oppm_action(env, pending: Dict[str, Any], cfg) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
    """Practical Rule-based OppM with inspection, lead time and pending work order.

    Fairness setting:
    - no de-rating;
    - no pure opportunity-only maintenance;
    - low-revenue windows can advance existing pending work orders;
    - by default, low-revenue days do not directly create new work orders.
    """
    day = get_env_day(env)
    cand = get_oppm_candidates(env, cfg)

    p_action = int(pending.get("action", 0) or 0)
    p_due = int(pending.get("due_day", -1) or -1)
    if p_action > 0:
        due_reached = day >= p_due
        source_day = int(pending.get("source_day", day) or day)
        preparation_ready = day >= source_day + int(cfg.oppm_min_preparation_days)
        opportunity_advance = (
            bool(cfg.oppm_advance_pending_on_low_revenue)
            and bool(cand["low_revenue"])
            and preparation_ready
            and day < p_due
        )
        if due_reached or opportunity_advance:
            aid = pending_oppm_action_feasible(env, p_action, cand, cfg)
            if aid > 0:
                return aid, pending, cand
            if due_reached:
                pending.clear(); pending.update(empty_pending())

    requested_action = 2 if cand["major"] else (1 if cand["minor_trigger"] else 0)
    if requested_action == 0:
        return 0, pending, cand

    # Optional strong setting. Default False for fair practical OppM.
    if (
        not oppm_is_inspection_day(day, cfg)
        and bool(cfg.oppm_low_revenue_triggered_work_order)
        and bool(cand["low_revenue"])
    ):
        aid = pending_oppm_action_feasible(env, requested_action, cand, cfg)
        if aid > 0:
            return aid, pending, cand
        return 0, pending, cand

    if not oppm_is_inspection_day(day, cfg):
        return 0, pending, cand

    pending.clear()
    pending.update({
        "action": int(requested_action),
        "due_day": int(day + int(cfg.oppm_lead_days)),
        "source_day": int(day),
        "reason": "major_candidate" if requested_action == 2 else "minor_candidate",
    })

    if int(cfg.oppm_lead_days) <= 0 or (
        bool(cfg.oppm_execute_immediately_if_inspection_low_revenue) and bool(cand["low_revenue"])
    ):
        aid = pending_oppm_action_feasible(env, requested_action, cand, cfg)
        if aid > 0:
            return aid, pending, cand

    return 0, pending, cand


# =============================================================================
# Log standardization
# =============================================================================
def standardize_daily_log(df: pd.DataFrame, strategy_name: str, cfg, env_file: str) -> pd.DataFrame:
    out = df.copy()
    out["strategy"] = strategy_name
    out["policy"] = strategy_name
    out["policy_label"] = strategy_name
    out["environment_file"] = env_file

    if "sim_day" not in out.columns:
        if "current_day" in out.columns:
            out["sim_day"] = out["current_day"]
        else:
            out["sim_day"] = np.arange(len(out), dtype=int)
    out["sim_day"] = pd.to_numeric(out["sim_day"], errors="coerce")
    out["sim_day"] = out["sim_day"].where(out["sim_day"].notna(), pd.Series(np.arange(len(out)), index=out.index)).astype(int)
    if "time_year" not in out.columns:
        out["time_year"] = out["sim_day"] / float(cfg.days_per_year)

    # Energy and revenue aliases.
    if "actual_revenue_CNY" not in out.columns and "generation_revenue_CNY" in out.columns:
        out["actual_revenue_CNY"] = out["generation_revenue_CNY"]
    if "generation_revenue_CNY" not in out.columns and "actual_revenue_CNY" in out.columns:
        out["generation_revenue_CNY"] = out["actual_revenue_CNY"]
    if "base_energy_kWh" not in out.columns and "potential_energy_before_maintenance_kWh" in out.columns:
        out["base_energy_kWh"] = out["potential_energy_before_maintenance_kWh"]

    for col in [
        "base_energy_kWh", "actual_energy_kWh", "available_energy_kWh",
        "generation_revenue_CNY", "actual_revenue_CNY",
        "planned_maintenance_cost_CNY", "minor_repair_cost_CNY", "planned_replacement_cost_CNY",
        "forced_replacement_cost_CNY", "corrective_maintenance_cost_CNY", "failure_penalty_CNY",
        "downtime_revenue_loss_CNY", "health_revenue_loss_CNY", "derating_revenue_loss_CNY",
        "downtime_energy_loss_kWh", "health_energy_loss_kWh", "derating_energy_loss_kWh",
        "expected_failure_risk_cost_CNY", "maintenance_frequency_penalty_CNY", "health_penalty_CNY",
    ]:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    # CBM inspection is O&M cost but not downtime.
    if "condition_inspection_cost_CNY" not in out.columns:
        out["condition_inspection_cost_CNY"] = 0.0
    out["condition_inspection_cost_CNY"] = pd.to_numeric(out["condition_inspection_cost_CNY"], errors="coerce").fillna(0.0)
    out["repair_cost_excluding_inspection_CNY"] = out["planned_maintenance_cost_CNY"].copy()
    out["planned_maintenance_cost_CNY"] = out["repair_cost_excluding_inspection_CNY"] + out["condition_inspection_cost_CNY"]

    # Ensure corrective alias.
    if out["corrective_maintenance_cost_CNY"].abs().sum() <= 0 and out["forced_replacement_cost_CNY"].abs().sum() > 0:
        out["corrective_maintenance_cost_CNY"] = out["forced_replacement_cost_CNY"]

    # Main cost/revenue fields.
    out["maintenance_cost_CNY"] = out["planned_maintenance_cost_CNY"] + out["forced_replacement_cost_CNY"] + out["failure_penalty_CNY"]
    out["economic_profit_CNY"] = out["generation_revenue_CNY"] - out["maintenance_cost_CNY"]

    # Reliability aliases.
    if "R_t" not in out.columns:
        for c in ["R_min_component_after", "R_system_after", "R_system", "R_after"]:
            if c in out.columns:
                out["R_t"] = out[c]
                break
    if "R_t" not in out.columns:
        out["R_t"] = np.nan
    out["R_t"] = pd.to_numeric(out["R_t"], errors="coerce")

    # Operation interface: baselines have no DR unless the env reports otherwise.
    for col in ["operation_id", "maintenance_action_id", "is_derating_action", "is_mild_derating_action", "is_deep_derating_action", "is_joint_operation_maintenance_action"]:
        if col not in out.columns:
            out[col] = 0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)
    if "operation_label" not in out.columns:
        out["operation_label"] = np.where(out["operation_id"] == 1, "mild_derating", np.where(out["operation_id"] == 2, "deep_derating", "normal"))

    # Downtime and availability.
    if "in_downtime_today" not in out.columns:
        out["in_downtime_today"] = (pd.to_numeric(out.get("downtime_remaining", 0), errors="coerce").fillna(0) > 0).astype(int)
    out["in_downtime_today"] = pd.to_numeric(out["in_downtime_today"], errors="coerce").fillna(0).astype(int)
    out["availability"] = 1.0 - out["in_downtime_today"].cumsum() / (np.arange(len(out)) + 1.0)

    # Event counters and daily flags.
    for col in ["minor_window_count", "major_window_count", "corrective_window_count", "failure_event_count", "total_minor_components", "total_major_components", "total_corrective_components"]:
        if col not in out.columns:
            out[col] = 0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)

    # Cumulative fields required by plotting.
    cum_cols = {
        "cum_generation_revenue_CNY": "generation_revenue_CNY",
        "cum_planned_maintenance_cost_CNY": "planned_maintenance_cost_CNY",
        "cum_forced_replacement_cost_CNY": "forced_replacement_cost_CNY",
        "cum_derating_revenue_loss_CNY": "derating_revenue_loss_CNY",
        "cum_downtime_revenue_loss_CNY": "downtime_revenue_loss_CNY",
        "cum_health_revenue_loss_CNY": "health_revenue_loss_CNY",
        "cum_expected_failure_risk_cost_CNY": "expected_failure_risk_cost_CNY",
        "cum_maintenance_frequency_penalty_CNY": "maintenance_frequency_penalty_CNY",
        "cum_health_penalty_CNY": "health_penalty_CNY",
        "cum_economic_profit_CNY": "economic_profit_CNY",
    }
    for cum, base in cum_cols.items():
        out[cum] = out[base].cumsum()

    # Daily energy loss components if absent.
    if out["downtime_energy_loss_kWh"].sum() <= 0:
        out["downtime_energy_loss_kWh"] = np.where(out["in_downtime_today"] > 0, out["base_energy_kWh"], 0.0)
    if out["derating_energy_loss_kWh"].sum() <= 0:
        out["derating_energy_loss_kWh"] = 0.0
    if out["health_energy_loss_kWh"].sum() <= 0:
        out["health_energy_loss_kWh"] = (out["base_energy_kWh"] - out["actual_energy_kWh"] - out["downtime_energy_loss_kWh"] - out["derating_energy_loss_kWh"]).clip(lower=0)

    # v57 fair-interface energy/revenue-loss reconciliation.
    total_loss_e = (out["base_energy_kWh"] - out["actual_energy_kWh"]).clip(lower=0.0)
    downtime_flag = pd.to_numeric(out.get("in_downtime_today", 0), errors="coerce").fillna(0) > 0.5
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
        out["total_energy_loss_kWh"] - out["downtime_energy_loss_kWh"] - out["derating_energy_loss_kWh"] - out["health_energy_loss_kWh"]
    )

    if "base_revenue_CNY" not in out.columns:
        out["base_revenue_CNY"] = 0.0
    out["base_revenue_CNY"] = pd.to_numeric(out["base_revenue_CNY"], errors="coerce").fillna(0.0)
    if out["base_revenue_CNY"].abs().sum() <= 1.0e-9:
        valid_price = out.loc[out["actual_energy_kWh"] > 1e-9, "generation_revenue_CNY"] / out.loc[out["actual_energy_kWh"] > 1e-9, "actual_energy_kWh"]
        price_eff = float(valid_price.replace([np.inf, -np.inf], np.nan).dropna().median()) if not valid_price.dropna().empty else 0.5
        out["base_revenue_CNY"] = out["base_energy_kWh"] * price_eff
    total_loss_rev = (out["base_revenue_CNY"] - out["generation_revenue_CNY"]).clip(lower=0.0)
    corrected_downtime_rev = total_loss_rev.where(downtime_flag, 0.0)
    corrected_derating_rev = out["derating_revenue_loss_CNY"].where(~downtime_flag, 0.0).clip(lower=0.0)
    corrected_derating_rev = np.minimum(corrected_derating_rev, (total_loss_rev - corrected_downtime_rev).clip(lower=0.0))
    corrected_health_rev = (total_loss_rev - corrected_downtime_rev - corrected_derating_rev).clip(lower=0.0)
    out["total_revenue_loss_CNY"] = total_loss_rev
    out["downtime_revenue_loss_CNY"] = corrected_downtime_rev
    out["derating_revenue_loss_CNY"] = corrected_derating_rev
    out["health_revenue_loss_CNY"] = corrected_health_rev

    out["high_risk_day"] = (out["R_t"] <= float(cfg.R_risk_threshold)).astype(int)
    out["cumulative_high_risk_days"] = out["high_risk_day"].cumsum()
    out["normal_operation_days"] = (out["operation_id"] == 0).cumsum()
    out["mild_derating_days"] = (out["operation_id"] == 1).cumsum()
    out["deep_derating_days"] = (out["operation_id"] == 2).cumsum()

    return out


def make_summary(daily: pd.DataFrame, strategy: str) -> pd.DataFrame:
    n = max(len(daily), 1)
    row = {
        "strategy": strategy,
        "horizon_days": len(daily),
        "net_profit_CNY": float(numeric_series(daily, "economic_profit_CNY").sum()),
        "generation_revenue_CNY": float(numeric_series(daily, "generation_revenue_CNY").sum()),
        "planned_maintenance_cost_CNY": float(numeric_series(daily, "planned_maintenance_cost_CNY").sum()),
        "forced_replacement_cost_CNY": float(numeric_series(daily, "forced_replacement_cost_CNY").sum()),
        "condition_inspection_cost_CNY": float(numeric_series(daily, "condition_inspection_cost_CNY").sum()),
        "repair_cost_excluding_inspection_CNY": float(numeric_series(daily, "repair_cost_excluding_inspection_CNY").sum()),
        "oppm_incremental_downtime_days": float(numeric_series(daily, "oppm_incremental_downtime_days", 0).sum()),
        "production_loss_CNY": float(numeric_series(daily, "derating_revenue_loss_CNY").sum() + numeric_series(daily, "downtime_revenue_loss_CNY").sum() + numeric_series(daily, "health_revenue_loss_CNY").sum()),
        "actual_energy_kWh": float(numeric_series(daily, "actual_energy_kWh").sum()),
        "energy_loss_kWh": float((numeric_series(daily, "base_energy_kWh") - numeric_series(daily, "actual_energy_kWh")).clip(lower=0).sum()),
        "availability": float(numeric_series(daily, "availability", np.nan).dropna().iloc[-1]) if not numeric_series(daily, "availability", np.nan).dropna().empty else np.nan,
        "mean_R_t": float(numeric_series(daily, "R_t", np.nan).mean()),
        "min_R_t": float(numeric_series(daily, "R_t", np.nan).min()),
        "high_risk_days": float(numeric_series(daily, "high_risk_day", 0).sum()),
        "failure_count": float(numeric_series(daily, "failure_event_count", 0).iloc[-1]) if "failure_event_count" in daily.columns else 0.0,
        "minor_window_count": float(numeric_series(daily, "minor_window_count", 0).iloc[-1]) if "minor_window_count" in daily.columns else 0.0,
        "major_window_count": float(numeric_series(daily, "major_window_count", 0).iloc[-1]) if "major_window_count" in daily.columns else 0.0,
        "corrective_window_count": float(numeric_series(daily, "corrective_window_count", 0).iloc[-1]) if "corrective_window_count" in daily.columns else 0.0,
        "normal_days": int((numeric_series(daily, "operation_id", 0) == 0).sum()),
        "mild_derating_days": int((numeric_series(daily, "operation_id", 0) == 1).sum()),
        "deep_derating_days": int((numeric_series(daily, "operation_id", 0) == 2).sum()),
    }
    expected_risk_cost = float(numeric_series(daily, "expected_failure_risk_cost_CNY", 0).sum())
    high_risk_days = float(row.get("high_risk_days", 0.0))
    failure_count = float(row.get("failure_count", 0.0))
    risk_excess_days = max(0.0, high_risk_days - 100.0)
    risk_adjustment_cost = expected_risk_cost + 2.0e4 * risk_excess_days + 1.2e7 * failure_count
    row["expected_failure_risk_cost_CNY"] = expected_risk_cost
    row["risk_excess_days_over_100"] = risk_excess_days
    row["risk_adjustment_cost_CNY"] = risk_adjustment_cost
    row["risk_adjusted_net_profit_CNY"] = float(row["net_profit_CNY"] - risk_adjustment_cost)
    row["total_energy_loss_kWh"] = float(numeric_series(daily, "total_energy_loss_kWh", 0).sum())
    row["downtime_energy_loss_kWh"] = float(numeric_series(daily, "downtime_energy_loss_kWh", 0).sum())
    row["derating_energy_loss_kWh"] = float(numeric_series(daily, "derating_energy_loss_kWh", 0).sum())
    row["health_energy_loss_kWh"] = float(numeric_series(daily, "health_energy_loss_kWh", 0).sum())
    row["energy_loss_accounting_check_error_kWh"] = float(numeric_series(daily, "energy_loss_accounting_check_error_kWh", 0).abs().sum())
    return pd.DataFrame([row])


# =============================================================================
# Simulation runners
# =============================================================================
def build_env(env_mod, EnvClass, shared_env_df: pd.DataFrame, seed: int, horizon: int):
    component_params = getattr(env_mod, "COMPONENT_PARAMS")
    return EnvClass(
        env_df=shared_env_df.copy(deep=True),
        component_params=component_params,
        horizon_days=horizon,
        seed=seed,
    )


def run_strategy(
    env_mod,
    EnvClass,
    strategy: str,
    cfg,
    env_file: str,
    seed: int,
    horizon: int,
    shared_env_df: pd.DataFrame,
    environment_source: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    env = build_env(env_mod, EnvClass, shared_env_df, seed, horizon)
    env.reset()
    records: List[Dict[str, Any]] = []
    pending = empty_pending()

    while True:
        day = get_env_day(env)
        rec_extra: Dict[str, Any] = {}
        if strategy == "CBM":
            rec_extra["cbm_is_inspection_day"] = int(cbm_is_inspection_day(day, cfg))
            rec_extra["condition_inspection_cost_CNY"] = float(cfg.cbm_inspection_cost_CNY) if rec_extra["cbm_is_inspection_day"] else 0.0
            rec_extra["cbm_pending_action_before"] = int(pending.get("action", 0) or 0)
            rec_extra["cbm_pending_due_day_before"] = int(pending.get("due_day", -1) or -1)
            action, pending = select_cbm_action(env, pending, cfg)

        elif strategy == "Rule-based OppM":
            rec_extra["oppm_is_inspection_day"] = int(oppm_is_inspection_day(day, cfg))
            rec_extra["condition_inspection_cost_CNY"] = float(cfg.oppm_inspection_cost_CNY) if rec_extra["oppm_is_inspection_day"] else 0.0
            rec_extra["oppm_pending_action_before"] = int(pending.get("action", 0) or 0)
            rec_extra["oppm_pending_due_day_before"] = int(pending.get("due_day", -1) or -1)
            pending_before = dict(pending)
            action, pending, cand = select_practical_oppm_action(env, pending, cfg)
            rec_extra["rule_oppm_low_revenue_before"] = int(cand["low_revenue"])
            rec_extra["rule_oppm_external_opportunity_score_before"] = float(cand["external_opportunity_score"])
            rec_extra["rule_oppm_opportunity_threshold_CNY_before"] = float(cand.get("opportunity_threshold_CNY", np.nan))
            rec_extra["rule_oppm_potential_revenue_CNY_before"] = float(cand.get("potential_revenue_CNY", 0.0))
            rec_extra["rule_oppm_minor_trigger_candidates_before"] = join_components(cand["minor_trigger"])
            rec_extra["rule_oppm_opportunity_minor_candidates_before"] = join_components(cand["minor_opp"])
            rec_extra["rule_oppm_major_candidates_before"] = join_components(cand["major"])
            rec_extra["rule_oppm_internal_minor_candidates_before"] = join_components(cand["internal_minor"])
            rec_extra["rule_oppm_advanced_pending_on_low_revenue"] = int(
                int(pending_before.get("action", 0) or 0) > 0
                and bool(cand["low_revenue"])
                and day < int(pending_before.get("due_day", -1) or -1)
                and action > 0
            )
            rec_extra["rule_oppm_low_revenue_triggered_work_order"] = int(
                int(pending_before.get("action", 0) or 0) == 0
                and not oppm_is_inspection_day(day, cfg)
                and bool(cand["low_revenue"])
                and action > 0
            )
        else:
            action = 0

        obs, reward, done, info = env.step(int(action))
        rec = dict(info)

        # Practical multi-component execution: sharing mobilization does not make
        # the extra component time-free.  Each component beyond the first adds a
        # configurable amount of downtime to subsequent days.  Costs remain those
        # of the common environment: one shared fixed window cost plus component
        # execution costs.
        incremental_downtime = 0
        if strategy == "Rule-based OppM" and int(rec.get("executed_action", 0)) > 0:
            selected_total = int(finite_float(rec.get("num_selected_total", 0), 0.0))
            additional_components = max(0, selected_total - 1)
            incremental_downtime = int(additional_components * int(cfg.oppm_extra_downtime_days_per_additional_component))
            if incremental_downtime > 0:
                env.downtime_remaining = int(max(0, getattr(env, "downtime_remaining", 0)) + incremental_downtime)
                if not str(getattr(env, "downtime_type", "")):
                    env.downtime_type = "oppm_multi_component_extension"
                rec["downtime_remaining_after"] = int(env.downtime_remaining)
                rec["downtime_after"] = int(env.downtime_remaining)
        rec["oppm_incremental_downtime_days"] = int(incremental_downtime)

        rec.update(rec_extra)
        rec["baseline_selected_action_id"] = int(action)
        rec["baseline_strategy"] = str(strategy)
        rec["learning_reward"] = float(reward)

        if strategy == "CBM":
            m_id = int(rec.get("maintenance_action_id", 0))
            if int(pending.get("action", 0) or 0) > 0:
                desc = maintenance_desc(env, m_id)
                if int(desc.get("window_type", 0)) == int(pending.get("action", 0)):
                    pending.clear(); pending.update(empty_pending())
            rec["cbm_pending_action_after"] = int(pending.get("action", 0) or 0)
            rec["cbm_pending_due_day_after"] = int(pending.get("due_day", -1) or -1)

        elif strategy == "Rule-based OppM":
            m_id = int(rec.get("maintenance_action_id", 0))
            if int(pending.get("action", 0) or 0) > 0:
                desc = maintenance_desc(env, m_id)
                if int(desc.get("window_type", 0)) == int(pending.get("action", 0)):
                    pending.clear(); pending.update(empty_pending())
            if finite_float(rec.get("num_corrective_components", 0), 0) > 0:
                pending.clear(); pending.update(empty_pending())
            rec["oppm_pending_action_after"] = int(pending.get("action", 0) or 0)
            rec["oppm_pending_due_day_after"] = int(pending.get("due_day", -1) or -1)

        records.append(rec)
        if done:
            break

    daily = standardize_daily_log(pd.DataFrame(records), strategy, cfg, env_file)
    daily["environment_source"] = environment_source
    daily["evaluation_seed"] = int(seed)
    verify_strategy_environment(daily, shared_env_df, strategy)
    summary = make_summary(daily, strategy)
    summary["environment_source"] = environment_source
    summary["evaluation_seed"] = int(seed)
    summary["potential_energy_kWh"] = float(pd.to_numeric(shared_env_df["base_energy_kWh"], errors="coerce").sum())
    return daily, summary


def save_outputs(daily: pd.DataFrame, summary: pd.DataFrame, outdir: str, strategy: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    safe_name = strategy.replace(" ", "_").replace("-", "")
    if strategy == "CBM":
        daily_name = "CBM_daily_log_v58_practical_interface.csv"
        summary_name = "CBM_summary_v58_practical_interface.csv"
    elif strategy == "Rule-based OppM":
        daily_name = "RuleBased_OppM_daily_log_v58_practical_interface.csv"
        summary_name = "RuleBased_OppM_summary_v58_practical_interface.csv"
    else:
        daily_name = f"{safe_name}_daily_log_v57_AE_interface.csv"
        summary_name = f"{safe_name}_summary_v57_AE_interface.csv"
    daily.to_csv(os.path.join(outdir, daily_name), index=False, encoding="utf-8-sig")
    summary.to_csv(os.path.join(outdir, summary_name), index=False, encoding="utf-8-sig")
    print(f"[{strategy}] daily   -> {os.path.join(outdir, daily_name)}")
    print(f"[{strategy}] summary -> {os.path.join(outdir, summary_name)}")


def parse_args():
    ap = argparse.ArgumentParser(description="Run non-idealized practical CBM and Rule-based OppM baselines on one shared environment.")
    ap.add_argument("--env", type=str, default=None, help="Path to current main experiment rl_env.py / v57 env file.")
    ap.add_argument("--outdir", type=str, default="results/baselines", help="Output directory.")
    ap.add_argument("--mode", type=str, default="all", choices=["cbm", "oppm", "all"], help="Which baseline to run.")
    ap.add_argument("--seed", type=int, default=90042, help="Evaluation seed. Use 90042 to match the current PPO best-daily evaluation.")
    ap.add_argument("--horizon_days", type=int, default=None)
    ap.add_argument("--days_per_year", type=int, default=365)
    ap.add_argument(
        "--reference_daily",
        type=str,
        default=None,
        help="PPO best/final daily CSV. Its wind and base-energy sequence is reused exactly by CBM and OppM.",
    )
    ap.add_argument(
        "--daily_environment",
        type=str,
        default=None,
        help="Explicit daily_environment.csv. Use this instead of --reference_daily when all strategies were evaluated from that file.",
    )

    # CBM settings: practical condition inspection baseline.
    ap.add_argument("--cbm_inspection_interval_days", type=int, default=90)
    ap.add_argument("--cbm_lead_days", type=int, default=7)
    ap.add_argument("--cbm_inspection_cost_CNY", type=float, default=10000.0)
    ap.add_argument("--cbm_minor_trigger_R", type=float, default=0.60)
    ap.add_argument("--cbm_major_trigger_R", type=float, default=0.35)
    ap.add_argument("--cbm_initial_inspection", action="store_true")

    # Practical Rule-based OppM settings.  Defaults intentionally avoid an
    # unrealistically strong baseline while preserving genuine opportunity timing.
    ap.add_argument("--oppm_inspection_interval_days", type=int, default=90)
    ap.add_argument("--oppm_lead_days", type=int, default=7)
    ap.add_argument("--oppm_min_preparation_days", type=int, default=3,
                    help="Minimum preparation time before a pending order may be advanced to an opportunity day.")
    ap.add_argument("--oppm_inspection_cost_CNY", type=float, default=10000.0)
    ap.add_argument("--oppm_initial_inspection", action="store_true")
    ap.add_argument("--oppm_minor_trigger_R", type=float, default=0.60)
    ap.add_argument("--oppm_major_trigger_R", type=float, default=0.35)
    ap.add_argument("--oppm_opportunity_upper_R", type=float, default=0.64,
                    help="Upper reliability bound for an external opportunity add-on minor repair.")
    ap.add_argument("--oppm_internal_upper_R", type=float, default=0.55,
                    help="Upper reliability bound for a minor task piggybacked into a major window.")
    ap.add_argument("--oppm_opportunity_quantile", type=float, default=0.20,
                    help="Past-only rolling revenue quantile defining an opportunity day.")
    ap.add_argument("--oppm_opportunity_lookback_days", type=int, default=365)
    ap.add_argument("--oppm_opportunity_min_history_days", type=int, default=90)
    ap.add_argument("--oppm_max_components_per_window", type=int, default=2,
                    help="Maximum total components in one window, including the trigger component.")
    ap.add_argument("--oppm_extra_downtime_days_per_additional_component", type=int, default=1,
                    help="Incremental downtime for each component beyond the first in a shared window.")
    ap.add_argument("--oppm_advance_pending_on_low_revenue", action=argparse.BooleanOptionalAction, default=True,
                    help="Advance only an already detected work order, after the minimum preparation period.")
    ap.add_argument("--oppm_execute_immediately_if_inspection_low_revenue", action=argparse.BooleanOptionalAction, default=False,
                    help="Default False: an inspection-day opportunity does not eliminate preparation lead time.")
    ap.add_argument("--oppm_low_revenue_triggered_work_order", action=argparse.BooleanOptionalAction, default=False,
                    help="Default False: low-revenue days cannot create work orders without condition inspection.")
    cfg = ap.parse_args()
    if not (0.0 < cfg.cbm_major_trigger_R < cfg.cbm_minor_trigger_R <= 1.0):
        ap.error("CBM thresholds must satisfy 0 < major < minor <= 1.")
    if not (0.0 < cfg.oppm_major_trigger_R < cfg.oppm_minor_trigger_R < cfg.oppm_opportunity_upper_R <= 1.0):
        ap.error("OppM thresholds must satisfy 0 < major < minor < opportunity_upper <= 1.")
    if not (cfg.oppm_major_trigger_R < cfg.oppm_internal_upper_R <= cfg.oppm_minor_trigger_R):
        ap.error("oppm_internal_upper_R must lie in (major_trigger_R, minor_trigger_R].")
    if cfg.oppm_max_components_per_window not in (1, 2):
        ap.error("For the practical baseline, oppm_max_components_per_window must be 1 or 2.")
    if cfg.oppm_min_preparation_days < 0 or cfg.oppm_min_preparation_days > cfg.oppm_lead_days:
        ap.error("oppm_min_preparation_days must be between 0 and oppm_lead_days.")
    return cfg


def main():
    cfg = parse_args()
    env_mod, env_file = load_env_module(cfg.env)
    cfg.R_risk_threshold = float(getattr(env_mod, "R_RISK_THRESHOLD", getattr(env_mod, "R_REPLACE_THRESHOLD", 0.35)))
    cfg.days_per_year = int(getattr(env_mod, "DAYS_PER_YEAR", cfg.days_per_year))
    horizon = int(cfg.horizon_days or getattr(env_mod, "HORIZON_DAYS", 365 * 19))

    shared_env_df, environment_source = prepare_shared_environment(
        env_mod=env_mod,
        reference_daily_path=cfg.reference_daily,
        daily_environment_path=cfg.daily_environment,
        horizon_days=horizon,
        seed=cfg.seed,
    )
    save_shared_environment_manifest(cfg.outdir, shared_env_df, environment_source, cfg.seed)

    ReliabilityCBMEnv, RuleBasedOppMEnv = make_env_classes(env_mod, cfg)
    print("\n" + "="*88)
    print("v58 non-idealized practical baseline runner")
    print("="*88)
    print(f"mode={cfg.mode}, seed={cfg.seed}, horizon={horizon}, outdir={cfg.outdir}")
    print(f"shared environment: {environment_source}")
    print(f"shared potential energy: {shared_env_df['base_energy_kWh'].sum() / 1.0e6:.6f} GWh")
    print("Action interface: joint action_id = operation_id*31 + maintenance_action_id; baselines use operation_id=0.")
    print(
        "CBM: inspection={} d, lead={} d, thresholds minor/major={:.2f}/{:.2f}".format(
            cfg.cbm_inspection_interval_days, cfg.cbm_lead_days,
            cfg.cbm_minor_trigger_R, cfg.cbm_major_trigger_R,
        )
    )
    print(
        "OppM: inspection={} d, lead={} d, min-prep={} d, thresholds minor/major={:.2f}/{:.2f}, "
        "opportunity band=({:.2f}, {:.2f}], internal upper={:.2f}, rolling q={:.2f}, lookback={} d, "
        "max components/window={}, extra downtime/additional component={} d".format(
            cfg.oppm_inspection_interval_days, cfg.oppm_lead_days, cfg.oppm_min_preparation_days,
            cfg.oppm_minor_trigger_R, cfg.oppm_major_trigger_R,
            cfg.oppm_minor_trigger_R, cfg.oppm_opportunity_upper_R, cfg.oppm_internal_upper_R,
            cfg.oppm_opportunity_quantile, cfg.oppm_opportunity_lookback_days,
            cfg.oppm_max_components_per_window, cfg.oppm_extra_downtime_days_per_additional_component,
        )
    )

    summaries: List[pd.DataFrame] = []
    if cfg.mode in ("cbm", "all"):
        daily, summary = run_strategy(env_mod, ReliabilityCBMEnv, "CBM", cfg, env_file, cfg.seed, horizon, shared_env_df, environment_source)
        save_outputs(daily, summary, cfg.outdir, "CBM")
        summaries.append(summary)
    if cfg.mode in ("oppm", "all"):
        daily, summary = run_strategy(env_mod, RuleBasedOppMEnv, "Rule-based OppM", cfg, env_file, cfg.seed, horizon, shared_env_df, environment_source)
        save_outputs(daily, summary, cfg.outdir, "Rule-based OppM")
        summaries.append(summary)

    if summaries:
        all_summary = pd.concat(summaries, ignore_index=True)
        p = os.path.join(cfg.outdir, "baseline_summary_all_v58_practical_interface.csv")
        all_summary.to_csv(p, index=False, encoding="utf-8-sig")
        print("\nSummary:")
        print(all_summary[[
            "strategy", "net_profit_CNY", "planned_maintenance_cost_CNY",
            "condition_inspection_cost_CNY", "repair_cost_excluding_inspection_CNY",
            "availability", "mean_R_t", "min_R_t", "high_risk_days", "failure_count",
            "minor_window_count", "major_window_count", "oppm_incremental_downtime_days",
        ]].to_string(index=False))
        print(f"\nCombined summary -> {p}")


if __name__ == "__main__":
    main()
