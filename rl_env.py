"""Wind turbine environment, wind generator and maintenance dynamics."""

import os
import math
import warnings
from typing import Dict, List, Tuple, Optional, Any
import itertools

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# =========================================================
# 1. Horizon and constants
# =========================================================
DAYS_PER_YEAR = 365
HORIZON_YEARS = 19
HORIZON_DAYS = HORIZON_YEARS * DAYS_PER_YEAR
R_EPS = 1.0e-12

# Reliability zones for component reliability R_{i,t} and turbine indicator R_t=min_i R_i.
R_MINOR_THRESHOLD = 0.60          # preventive/minor candidate boundary
R_RISK_THRESHOLD = 0.35           # soft high-risk utility/evaluation boundary
R_REPLACE_THRESHOLD = R_RISK_THRESHOLD  # backward-compatible alias
R_FAILURE_THRESHOLD = 0.01        # corrective repair boundary
R_HEALTH_PENALTY_THRESHOLD = R_RISK_THRESHOLD
R_OPPORTUNITY_MINOR_THRESHOLD = 0.70
R_INTERNAL_OPPORTUNITY_MINOR_THRESHOLD = 0.70  # piggyback minor upper boundary in opened windows

# Backward-compatible aliases used by earlier RL/TBM/CBM scripts.
RELIABILITY_THRESHOLD = R_MINOR_THRESHOLD
MINOR_SELECT_R = R_MINOR_THRESHOLD
MINOR_WARNING_R = R_MINOR_THRESHOLD
HEALTH_PENALTY_R = R_HEALTH_PENALTY_THRESHOLD
PLANNED_REPLACEMENT_R = R_REPLACE_THRESHOLD
PLANNED_REPLACE_R = R_REPLACE_THRESHOLD
FAILURE_R = R_FAILURE_THRESHOLD

# Repair targets.
MINOR_REPAIR_TARGET_R = 0.80
PLANNED_REPLACEMENT_TARGET_R = 1.00
FORCED_REPLACEMENT_TARGET_R = 1.00
MINOR_MIN_COMPONENT_R_GAIN = 0.02
MINOR_MIN_AFTER_REPAIR_R = 0.62

# Wind/revenue opportunity settings.
OPPORTUNITY_LOW_REVENUE_QUANTILE = 0.30
MINOR_MAINTENANCE_WIND_LIMIT_MPS = 16.0
MAJOR_MAINTENANCE_WIND_LIMIT_MPS = 12.0

# Economics.
ELECTRICITY_PRICE_CNY_PER_KWH = 0.50
ELECTRICITY_PRICE = ELECTRICITY_PRICE_CNY_PER_KWH
RATED_POWER_KW = 1800.0
POWER_REVENUE_SCALE = 1.51
DEGRADATION_INCREMENT_SCALE = 1.5

# Event-calibrated hybrid component-cost model.
# Reference full-event costs follow the common turbine-price ratio setting:
# minor = 1%, major = 10%, corrective = 15% of a 16 million CNY turbine.
# For component-level execution, each event cost is decomposed into:
#     fixed window cost + component execution cost pool.
# The pool is allocated to selected components according to normalized
# component cost weights.  If all key components are repaired, the cost equals
# the full-event cost; if only one component is repaired, the cost is lower.
TURBINE_CAPITAL_COST_CNY = 16_000_000.0

MINOR_REPAIR_FULL_EVENT_COST_CNY = 160_000.0
PLANNED_REPLACEMENT_FULL_EVENT_COST_CNY = 1_600_000.0
FORCED_REPLACEMENT_FULL_EVENT_COST_CNY = 2_400_000.0

MINOR_WINDOW_FIXED_COST_CNY = 30_000.0
MAJOR_WINDOW_FIXED_COST_CNY = 100_000.0
FORCED_WINDOW_FIXED_COST_CNY = 150_000.0
WINDOW_FIXED_COST_CNY = MINOR_WINDOW_FIXED_COST_CNY

MINOR_REPAIR_COMPONENT_COST_POOL_CNY = MINOR_REPAIR_FULL_EVENT_COST_CNY - MINOR_WINDOW_FIXED_COST_CNY
PLANNED_REPLACEMENT_COMPONENT_COST_POOL_CNY = PLANNED_REPLACEMENT_FULL_EVENT_COST_CNY - MAJOR_WINDOW_FIXED_COST_CNY
FORCED_REPLACEMENT_COMPONENT_COST_POOL_CNY = FORCED_REPLACEMENT_FULL_EVENT_COST_CNY - FORCED_WINDOW_FIXED_COST_CNY

# Compatibility names.  In v42 these names denote the full event cost, not a
# repeated per-component cost.  Component-level costs are computed by
# _component_variable_cost().
MINOR_REPAIR_COST_CNY = MINOR_REPAIR_FULL_EVENT_COST_CNY
PLANNED_REPLACEMENT_COST_CNY = PLANNED_REPLACEMENT_FULL_EVENT_COST_CNY
FORCED_REPLACEMENT_COST_CNY = FORCED_REPLACEMENT_FULL_EVENT_COST_CNY
MINOR_REPAIR_EVENT_COST_CNY = MINOR_REPAIR_FULL_EVENT_COST_CNY
PLANNED_REPLACEMENT_EVENT_COST_CNY = PLANNED_REPLACEMENT_FULL_EVENT_COST_CNY
FORCED_REPLACEMENT_EVENT_COST_CNY = FORCED_REPLACEMENT_FULL_EVENT_COST_CNY
MAINTENANCE_SETUP_COST_CNY = MINOR_WINDOW_FIXED_COST_CNY
FORCED_REPLACEMENT_SETUP_COST_CNY = FORCED_WINDOW_FIXED_COST_CNY

# Backward-compatible aliases for scripts that inspect component-cost constants.
# They are representative one-component costs under equal weights.
MINOR_REPAIR_COMPONENT_COST_CNY = MINOR_REPAIR_COMPONENT_COST_POOL_CNY / 4.0
PLANNED_REPLACEMENT_COMPONENT_COST_CNY = PLANNED_REPLACEMENT_COMPONENT_COST_POOL_CNY / 4.0
FORCED_REPLACEMENT_COMPONENT_COST_CNY = FORCED_REPLACEMENT_COMPONENT_COST_POOL_CNY / 4.0

# Additional event-level corrective penalty.  Forced-replacement cost models
# the direct component/window expense, while this term represents non-planned
# failure risk, emergency logistics, and management/safety impact.  It is kept
# separate so that papers can report direct CM cost and failure-event penalty.
FAILURE_EVENT_PENALTY_CNY = 0.0  # CM full-event cost already represents corrective loss; no extra count target.
INVALID_ACTION_PENALTY_CNY = 20000.0
INVALID_ACTION_PENALTY = INVALID_ACTION_PENALTY_CNY

# Downtime durations.
MINOR_REPAIR_DOWNTIME_DAYS = 1
PLANNED_REPLACEMENT_DOWNTIME_DAYS = 7
FORCED_REPLACEMENT_DOWNTIME_DAYS = 15

# Health/risk penalty for the environment's economic reward.
BETA_HEALTH = 1.0e6
BETA_HIGH = BETA_HEALTH
BETA_WARNING = 0.0
REWARD_W_REVENUE = 1.0
REWARD_W_MAINTENANCE = 1.2
REWARD_W_HEALTH = 1.5
REWARD_SCALE = 1.0e-4


# =========================================================
# 2. Component parameters
# =========================================================
COMPONENT_PARAMS: Dict[str, Dict[str, float]] = {
    "Generator": {
        "eta": 3750.0,
        "beta": 3.0,
        "base_age_rate": 1.00,
        "load_sensitivity": 0.10,
        "minor_cost_multiplier": 1.00,
        "replacement_cost_multiplier": 1.00,
    },
    "Gearbox": {
        "eta": 3300.0,
        "beta": 2.4,
        "base_age_rate": 1.05,
        "load_sensitivity": 0.14,
        "minor_cost_multiplier": 1.15,
        "replacement_cost_multiplier": 1.25,
    },
    "Bearing": {
        "eta": 2400.0,
        "beta": 2.2,
        "base_age_rate": 1.10,
        "load_sensitivity": 0.12,
        "minor_cost_multiplier": 0.85,
        "replacement_cost_multiplier": 0.90,
    },
    "Pitch": {
        "eta": 1858.0,
        "beta": 3.0,
        "base_age_rate": 1.00,
        "load_sensitivity": 0.10,
        "minor_cost_multiplier": 0.75,
        "replacement_cost_multiplier": 0.75,
    },
}


# =========================================================
# 3. Daily environment data
# =========================================================
def _power_curve_kw(wind_speed: np.ndarray) -> np.ndarray:
    v = np.asarray(wind_speed, dtype=float)
    p = np.zeros_like(v, dtype=float)
    cut_in, rated, cut_out = 3.0, 12.0, 25.0
    ramp = (v >= cut_in) & (v < rated)
    p[ramp] = RATED_POWER_KW * ((v[ramp] - cut_in) / (rated - cut_in)) ** 3
    p[(v >= rated) & (v < cut_out)] = RATED_POWER_KW
    return np.clip(p, 0.0, RATED_POWER_KW)


def _make_synthetic_daily_environment(horizon_days: int = HORIZON_DAYS, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    day = np.arange(horizon_days)
    seasonal = 1.0 + 0.16 * np.sin(2.0 * np.pi * day / DAYS_PER_YEAR - 0.5)
    synoptic = 1.0 + 0.05 * np.sin(2.0 * np.pi * day / 31.0 + 1.2)
    wind = rng.weibull(2.15, size=horizon_days) * 8.2 * seasonal * synoptic
    noise = rng.normal(0.0, 0.45, size=horizon_days)
    ar = np.zeros(horizon_days)
    for k in range(1, horizon_days):
        ar[k] = 0.78 * ar[k - 1] + noise[k]
    wind = np.clip(wind + ar, 0.0, 25.0)
    base_power_kw = _power_curve_kw(wind)
    base_energy_kwh = base_power_kw * 24.0
    load_index = np.clip(base_power_kw / RATED_POWER_KW, 0.0, 1.0)
    return pd.DataFrame({
        "day": day,
        "time_year": day / DAYS_PER_YEAR,
        "wind_speed": wind,
        "wind_speed_mps": wind,
        "base_power_kw": base_power_kw,
        "base_power_kW": base_power_kw,
        "base_energy_kWh": base_energy_kwh,
        "load_index": load_index,
        "load_factor": np.clip((wind / 12.0) ** 2, 0.25, 2.5),
    })


def load_daily_environment(path: Optional[str] = None, horizon_days: int = HORIZON_DAYS, seed: int = 42) -> pd.DataFrame:
    candidates = []
    if path:
        candidates.append(path)

    for p in candidates:
        if p and os.path.exists(p):
            df = pd.read_csv(p).copy()
            if len(df) < horizon_days:
                reps = int(np.ceil(horizon_days / max(len(df), 1)))
                df = pd.concat([df] * reps, ignore_index=True)
            df = df.iloc[:horizon_days].reset_index(drop=True)
            if "day" not in df.columns:
                df["day"] = np.arange(len(df))
            if "time_year" not in df.columns:
                df["time_year"] = df["day"] / DAYS_PER_YEAR
            if "wind_speed" not in df.columns:
                for c in ["wind_speed_mps", "WindSpeed", "wind", "v"]:
                    if c in df.columns:
                        df["wind_speed"] = pd.to_numeric(df[c], errors="coerce")
                        break
            if "wind_speed" not in df.columns:
                df["wind_speed"] = 8.0
            df["wind_speed"] = pd.to_numeric(df["wind_speed"], errors="coerce").interpolate().bfill().ffill().fillna(8.0).clip(0.0, 25.0)
            df["wind_speed_mps"] = df["wind_speed"]
            if "base_power_kw" not in df.columns and "base_power_kW" in df.columns:
                df["base_power_kw"] = pd.to_numeric(df["base_power_kW"], errors="coerce")
            if "base_power_kw" not in df.columns:
                df["base_power_kw"] = _power_curve_kw(df["wind_speed"].to_numpy())
            df["base_power_kw"] = pd.to_numeric(df["base_power_kw"], errors="coerce").interpolate().bfill().ffill().fillna(0.0).clip(0.0, RATED_POWER_KW)
            df["base_power_kW"] = df["base_power_kw"]
            if "base_energy_kWh" not in df.columns:
                df["base_energy_kWh"] = df["base_power_kw"] * 24.0
            else:
                df["base_energy_kWh"] = pd.to_numeric(df["base_energy_kWh"], errors="coerce").fillna(df["base_power_kw"] * 24.0)
            if "load_index" not in df.columns:
                df["load_index"] = np.clip(df["base_power_kw"] / RATED_POWER_KW, 0.0, 1.0)
            else:
                df["load_index"] = pd.to_numeric(df["load_index"], errors="coerce").fillna(df["base_power_kw"] / RATED_POWER_KW).clip(0.0, 1.0)
            if "load_factor" not in df.columns:
                df["load_factor"] = np.clip((df["wind_speed"] / 12.0) ** 2, 0.25, 2.5)
            else:
                df["load_factor"] = pd.to_numeric(df["load_factor"], errors="coerce").fillna(1.0).clip(0.25, 2.5)
            return df[["day", "time_year", "wind_speed", "wind_speed_mps", "base_power_kw", "base_power_kW", "base_energy_kWh", "load_index", "load_factor"]].copy()
    return _make_synthetic_daily_environment(horizon_days=horizon_days, seed=seed)


# =========================================================
# 4. Reliability functions
# =========================================================
def reliability_from_age(effective_age: float, eta: float, beta: float) -> float:
    age = max(float(effective_age), 0.0)
    eta = max(float(eta), R_EPS)
    beta = max(float(beta), R_EPS)
    return float(np.clip(math.exp(-min((age / eta) ** beta, 700.0)), R_EPS, 1.0))


def age_from_reliability(target_r: float, eta: float, beta: float) -> float:
    r = float(np.clip(target_r, R_EPS, 0.999999999))
    return float(eta * ((-math.log(r)) ** (1.0 / beta)))


def component_health_penalty_from_R(r: float) -> float:
    r = float(np.clip(r, R_EPS, 1.0))
    return float(BETA_HEALTH * max(0.0, R_HEALTH_PENALTY_THRESHOLD - r) ** 2)


def turbine_health_penalty_from_R_t(r_t: float) -> float:
    r_t = float(np.clip(r_t, R_EPS, 1.0))
    return float(BETA_HEALTH * max(0.0, R_HEALTH_PENALTY_THRESHOLD - r_t) ** 2)

# Backward-compatible name.
system_health_penalty_from_R_min = turbine_health_penalty_from_R_t


def degradation_acceleration_from_R(r: float) -> float:
    r = float(np.clip(r, R_EPS, 1.0))
    if r > R_MINOR_THRESHOLD:
        return 1.0
    if r > R_HEALTH_PENALTY_THRESHOLD:
        x = (R_MINOR_THRESHOLD - r) / max(R_MINOR_THRESHOLD - R_HEALTH_PENALTY_THRESHOLD, R_EPS)
        return 1.0 + 0.75 * x + 0.50 * x * x
    if r > R_FAILURE_THRESHOLD:
        x = (R_HEALTH_PENALTY_THRESHOLD - r) / max(R_HEALTH_PENALTY_THRESHOLD - R_FAILURE_THRESHOLD, R_EPS)
        return 2.25 + 2.50 * x + 1.25 * x * x
    return 12.0


def build_unified_risk_logging_terms(
    health_penalty: float,
    failure_penalty: float,
    maintenance_cost: float,
    invalid_action_penalty: float = 0.0,
) -> Dict[str, float]:
    health_penalty = float(health_penalty)
    failure_penalty = float(failure_penalty)
    maintenance_cost = float(maintenance_cost)
    invalid_action_penalty = float(invalid_action_penalty)
    return {
        "nonlinear_reliability_penalty_CNY": 0.0,
        "total_realtime_soft_penalty_CNY": health_penalty,
        "risk_penalty_CNY": health_penalty,
        "total_risk_related_penalty_CNY": health_penalty + failure_penalty,
        "total_weighted_risk_related_penalty_CNY": REWARD_W_HEALTH * health_penalty + failure_penalty,
        "objective_cost_without_risk_CNY": maintenance_cost + invalid_action_penalty,
        "objective_cost_with_risk_CNY": maintenance_cost + health_penalty + invalid_action_penalty,
        "weighted_reward_objective_cost_CNY": REWARD_W_MAINTENANCE * maintenance_cost + REWARD_W_HEALTH * health_penalty + invalid_action_penalty,
    }


# =========================================================
# 5. Environment class
# =========================================================
class WindTurbineMaintenanceEnv:
    def __init__(
        self,
        env_df: Optional[pd.DataFrame] = None,
        component_params: Optional[Dict[str, Dict[str, float]]] = None,
        horizon_days: int = HORIZON_DAYS,
        seed: int = 42,
        **kwargs,
    ):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.horizon_days = int(horizon_days)
        self.component_params = component_params if component_params is not None else COMPONENT_PARAMS
        self.components = list(self.component_params.keys())
        self.n_components = len(self.components)
        self.env_df = env_df.copy().reset_index(drop=True) if env_df is not None else load_daily_environment(horizon_days=self.horizon_days, seed=self.seed)
        if len(self.env_df) < self.horizon_days:
            reps = int(np.ceil(self.horizon_days / max(len(self.env_df), 1)))
            self.env_df = pd.concat([self.env_df] * reps, ignore_index=True)
        self.env_df = self.env_df.iloc[:self.horizon_days].reset_index(drop=True)
        self.action_space_n = 3
        # 3 global wind/time/load + 5 per component + downtime flag +
        # 16 state-aware physical/economic/opportunity/action-feasibility features.
        self.observation_dim = 3 + 5 * self.n_components + 1 + 16
        self._low_revenue_threshold_cache = self._compute_low_revenue_threshold()
        self.reset()

    # ---------------- State helpers ----------------
    def reset(self):
        self.current_day = 0
        self.current_step = 0
        self.done = False
        self.age_irr = {c: 0.0 for c in self.components}
        self.age_rep = {c: 0.0 for c in self.components}
        self.downtime_remaining = 0
        self.downtime_type = ""
        self.last_maintenance_day = -10**9

        # Cumulative accounting.
        self.cum_base_revenue_CNY = 0.0
        self.cum_available_revenue_CNY = 0.0
        self.cum_generation_revenue_CNY = 0.0
        self.cum_downtime_revenue_loss_CNY = 0.0
        self.cum_health_revenue_loss_CNY = 0.0
        self.cum_planned_maintenance_cost_CNY = 0.0
        self.cum_minor_repair_cost_CNY = 0.0
        self.cum_planned_replacement_cost_CNY = 0.0
        self.cum_forced_replacement_cost_CNY = 0.0
        self.cum_failure_penalty_CNY = 0.0
        self.cum_health_penalty_CNY = 0.0
        self.cum_invalid_action_penalty_CNY = 0.0
        self.cum_training_reward_raw_CNY = 0.0
        self.cum_scaled_reward = 0.0

        # Window-level and component-level counts.
        self.minor_repair_count = 0
        self.planned_replacement_count = 0
        self.forced_replacement_event_count = 0
        self.failure_event_count = 0
        self.total_minor_components = 0
        self.total_opportunity_minor_components = 0
        self.total_internal_opportunity_minor_components = 0
        self.total_external_opportunity_minor_components = 0
        self.total_major_components = 0
        self.total_corrective_components = 0
        self.internal_opportunity_window_count = 0
        self.external_opportunity_window_count = 0
        self.combined_major_minor_window_count = 0
        self.downtime_days = 0
        return self._get_obs()

    def _component_effective_age(self, comp: str) -> float:
        return float(self.age_irr[comp] + self.age_rep[comp])

    def _component_R(self, comp: str) -> float:
        p = self.component_params[comp]
        return reliability_from_age(self._component_effective_age(comp), p["eta"], p["beta"])

    def _all_R(self) -> Dict[str, float]:
        return {c: self._component_R(c) for c in self.components}

    def _turbine_R(self, r_dict: Optional[Dict[str, float]] = None) -> float:
        """Paper-facing turbine reliability indicator R_t = min_i R_{i,t}."""
        r_dict = r_dict if r_dict is not None else self._all_R()
        return float(np.clip(min(r_dict.values()), R_EPS, 1.0))

    # Backward-compatible method name.  It returns R_t, not strict series product.
    def _system_reliability(self, r_dict: Optional[Dict[str, float]] = None) -> float:
        return self._turbine_R(r_dict)

    def _series_product_reliability(self, r_dict: Optional[Dict[str, float]] = None) -> float:
        r_dict = r_dict if r_dict is not None else self._all_R()
        val = 1.0
        for r in r_dict.values():
            val *= float(np.clip(r, R_EPS, 1.0))
        return float(np.clip(val, R_EPS, 1.0))

    def _get_row(self) -> pd.Series:
        idx = min(self.current_day, self.horizon_days - 1)
        return self.env_df.iloc[idx]

    def _potential_revenue_from_row(self, row: pd.Series) -> float:
        base_energy = float(row.get("base_energy_kWh", 0.0))
        return float(max(0.0, base_energy * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE))

    def _compute_low_revenue_threshold(self) -> float:
        base_energy = pd.to_numeric(self.env_df.get("base_energy_kWh", pd.Series(np.zeros(len(self.env_df)))), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        revenue = np.maximum(0.0, base_energy * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE)
        if revenue.size == 0:
            return 0.0
        return float(np.nanquantile(revenue, OPPORTUNITY_LOW_REVENUE_QUANTILE))

    def _external_opportunity_score(self, row: Optional[pd.Series] = None) -> float:
        """Continuous external opportunity intensity based on low potential revenue.

        A binary low-revenue flag is useful for transparent candidate admission,
        but a continuous score provides the agent with opportunity-window
        strength.  The score is zero outside the low-revenue region and
        increases as potential revenue decreases.
        """
        row = self._get_row() if row is None else row
        potential_revenue = self._potential_revenue_from_row(row)
        threshold = max(float(self._low_revenue_threshold_cache), R_EPS)
        score = max(0.0, (threshold - potential_revenue) / threshold)
        return float(np.clip(score, 0.0, 1.0))

    def _is_external_opportunity_window(self, row: Optional[pd.Series] = None) -> bool:
        row = self._get_row() if row is None else row
        return bool(self._potential_revenue_from_row(row) <= self._low_revenue_threshold_cache)

    def _weather_feasibility(self, row: Optional[pd.Series] = None) -> Dict[str, Any]:
        row = self._get_row() if row is None else row
        wind = float(row.get("wind_speed_mps", row.get("wind_speed", 0.0)))
        return {
            "wind_speed_mps": wind,
            "minor": bool(wind <= MINOR_MAINTENANCE_WIND_LIMIT_MPS),
            "major": bool(wind <= MAJOR_MAINTENANCE_WIND_LIMIT_MPS),
        }

    def _get_obs(self):
        row = self._get_row()
        time_norm = min(1.0, self.current_day / max(1, self.horizon_days))
        wind = float(row.get("wind_speed", row.get("wind_speed_mps", 0.0)))
        wind_norm = wind / 25.0
        load_norm = float(row.get("load_index", 0.0))
        obs = [time_norm, wind_norm, load_norm]

        r_dict = self._all_R()
        r_values = np.asarray(list(r_dict.values()), dtype=float)
        r_t = self._turbine_R(r_dict)
        r_mean = float(np.mean(r_values)) if len(r_values) else r_t

        for c in self.components:
            p = self.component_params[c]
            eta = max(float(p["eta"]), R_EPS)
            r = r_dict[c]
            obs.extend([
                float(r),
                float(1.0 - r),
                float(min(self.age_irr[c] / eta, 3.0) / 3.0),
                float(min(self.age_rep[c] / eta, 3.0) / 3.0),
                float(1.0 - r),
            ])

        downtime_flag = 1.0 if self.downtime_remaining > 0 else 0.0
        obs.append(downtime_flag)

        # v45 state-aware features.  The mask reports physical feasibility only;
        # reliability risk is learned through the continuous reward utility.
        potential_revenue = self._potential_revenue_from_row(row)
        max_daily_revenue = max(
            RATED_POWER_KW * 24.0 * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE,
            R_EPS,
        )
        low_revenue_flag = 1.0 if potential_revenue <= self._low_revenue_threshold_cache else 0.0
        external_opportunity_score = self._external_opportunity_score(row)
        weather = self._weather_feasibility(row)
        minor_candidates = self._minor_candidates(r_dict)
        major_candidates = self._replacement_candidates(r_dict)
        internal_opp_minor_candidates = self._internal_opportunity_minor_candidates(r_dict)
        mask = self.get_action_mask()

        if self.last_maintenance_day < 0:
            days_since_last_maint_norm = 1.0
        else:
            days_since = max(0, self.current_day - int(self.last_maintenance_day))
            days_since_last_maint_norm = min(1.0, days_since / 730.0)

        cumulative_cost_norm = float(
            np.clip(
                math.log1p(self.cum_planned_maintenance_cost_CNY + self.cum_forced_replacement_cost_CNY)
                / math.log1p(2.0e7),
                0.0,
                1.0,
            )
        )

        obs.extend([
            float(r_t),
            float(r_mean),
            float(1.0 if r_t <= R_RISK_THRESHOLD else 0.0),
            float(low_revenue_flag),
            float(external_opportunity_score),
            float(1.0 if weather["minor"] else 0.0),
            float(1.0 if weather["major"] else 0.0),
            float(min(len(minor_candidates) / max(self.n_components, 1), 1.0)),
            float(min(len(major_candidates) / max(self.n_components, 1), 1.0)),
            float(min(len(internal_opp_minor_candidates) / max(self.n_components, 1), 1.0)),
            float(mask[0]),
            float(mask[1]),
            float(mask[2]),
            float(np.clip(potential_revenue / max_daily_revenue, 0.0, 1.0)),
            float(cumulative_cost_norm),
            float(days_since_last_maint_norm),
        ])
        return np.asarray(obs, dtype=np.float32)

    # ---------------- Candidate and mask logic ----------------
    def _minor_trigger_candidates(self, r_dict: Optional[Dict[str, float]] = None) -> List[str]:
        r_dict = r_dict if r_dict is not None else self._all_R()

        # v45: minor repair candidates are defined by physical effectiveness,
        # not by a hard replacement-priority boundary.  Even in the high-risk
        # zone, minor repair can be selected if it can produce an effective
        # reliability recovery.
        out = [
            c for c, r in r_dict.items()
            if R_FAILURE_THRESHOLD < r <= R_MINOR_THRESHOLD and self._minor_effective(c, r)
        ]
        out.sort(key=lambda c: r_dict[c])
        return out

    def _minor_opportunity_candidates(self, r_dict: Optional[Dict[str, float]] = None, low_revenue: Optional[bool] = None) -> List[str]:
        if low_revenue is None:
            low_revenue = self._potential_revenue_from_row(self._get_row()) <= self._low_revenue_threshold_cache
        if not low_revenue:
            return []
        r_dict = r_dict if r_dict is not None else self._all_R()
        out = [c for c, r in r_dict.items() if R_MINOR_THRESHOLD < r <= R_OPPORTUNITY_MINOR_THRESHOLD and self._minor_effective(c, r)]
        out.sort(key=lambda c: r_dict[c])
        return out

    def _internal_opportunity_minor_candidates(self, r_dict: Optional[Dict[str, float]] = None) -> List[str]:
        """Minor repairs piggybacked into an already-opened maintenance window.

        This is the internal opportunity mechanism: once a major replacement
        window is opened, additional components with physically effective minor
        repair potential can be repaired in the same window without charging a
        second fixed window cost or adding extra downtime beyond the major task.
        """
        r_dict = r_dict if r_dict is not None else self._all_R()
        out = [
            c for c, r in r_dict.items()
            if R_FAILURE_THRESHOLD < r <= R_INTERNAL_OPPORTUNITY_MINOR_THRESHOLD
            and self._minor_effective(c, r)
        ]
        out.sort(key=lambda c: r_dict[c])
        return out

    def _minor_candidates(self, r_dict: Optional[Dict[str, float]] = None) -> List[str]:
        row = self._get_row()
        low_revenue = self._potential_revenue_from_row(row) <= self._low_revenue_threshold_cache
        trigger = self._minor_trigger_candidates(r_dict)
        opp = self._minor_opportunity_candidates(r_dict, low_revenue=low_revenue)
        return list(dict.fromkeys(trigger + opp))

    def _replacement_candidates(self, r_dict: Optional[Dict[str, float]] = None) -> List[str]:
        r_dict = r_dict if r_dict is not None else self._all_R()
        out = [c for c, r in r_dict.items() if R_FAILURE_THRESHOLD < r <= R_REPLACE_THRESHOLD]
        out.sort(key=lambda c: r_dict[c])
        return out

    def _failed_components(self, r_dict: Optional[Dict[str, float]] = None) -> List[str]:
        r_dict = r_dict if r_dict is not None else self._all_R()
        out = [c for c, r in r_dict.items() if r <= R_FAILURE_THRESHOLD]
        out.sort(key=lambda c: r_dict[c])
        return out

    def _minor_effective(self, comp: str, r_now: Optional[float] = None) -> bool:
        r_now = self._component_R(comp) if r_now is None else float(r_now)
        p = self.component_params[comp]
        target_age = age_from_reliability(MINOR_REPAIR_TARGET_R, p["eta"], p["beta"])
        new_rep = max(0.0, target_age - self.age_irr[comp])
        new_rep = min(self.age_rep[comp], new_rep)
        repaired_age = self.age_irr[comp] + new_rep
        r_after = reliability_from_age(repaired_age, p["eta"], p["beta"])
        return (r_after - r_now) >= MINOR_MIN_COMPONENT_R_GAIN and r_after >= MINOR_MIN_AFTER_REPAIR_R

    def get_action_mask(self):
        if getattr(self, "_v50_initializing", False):
            return _RLOppOMBaseEnv.get_action_mask(self)

        if self.done or self.current_day >= self.horizon_days:
            return np.asarray([1, 0, 0], dtype=np.float32)
        if self.downtime_remaining > 0:
            return np.asarray([1, 0, 0], dtype=np.float32)

        row = self._get_row()
        weather = self._weather_feasibility(row)
        r_dict = self._all_R()

        failed = self._failed_components(r_dict)
        if failed:
            # Corrective replacement is handled by the environment dynamics.
            # Before that automatic corrective event, no new planned window is opened.
            return np.asarray([1, 0, 0], dtype=np.float32)

        minor = self._minor_candidates(r_dict)
        major = self._replacement_candidates(r_dict)

        # v45: physical feasibility only.
        # Continue is not masked by reliability.  Risk is handled by the
        # continuous reliability utility in PPO.
        return np.asarray([
            1,
            int(bool(minor) and weather["minor"]),
            int(bool(major) and weather["major"]),
        ], dtype=np.float32)

    def get_valid_action_mask(self):
        return self.get_action_mask()

    # ---------------- Maintenance execution ----------------
    def _set_component_to_target_R(self, comp: str, target_r: float, keep_irreversible: bool) -> None:
        p = self.component_params[comp]
        if keep_irreversible:
            target_age = age_from_reliability(target_r, p["eta"], p["beta"])
            new_rep = max(0.0, target_age - self.age_irr[comp])
            self.age_rep[comp] = min(self.age_rep[comp], new_rep)
        else:
            self.age_irr[comp] = 0.0
            self.age_rep[comp] = 0.0

    def _component_cost_weight(self, comp: str, repair_type: str) -> float:
        if repair_type == "minor":
            mult_key = "minor_cost_multiplier"
        elif repair_type in ("major", "forced"):
            mult_key = "replacement_cost_multiplier"
        else:
            raise ValueError(f"Unknown repair_type: {repair_type}")
        return float(max(0.0, self.component_params[comp].get(mult_key, 1.0)))

    def _component_cost_weight_denominator(self, repair_type: str) -> float:
        weights = [self._component_cost_weight(c, repair_type) for c in self.components]
        denom = float(np.sum(weights))
        return denom if denom > R_EPS else float(len(self.components))

    def _component_variable_cost(self, comp: str, repair_type: str) -> float:
        if repair_type == "minor":
            pool = MINOR_REPAIR_COMPONENT_COST_POOL_CNY
        elif repair_type == "major":
            pool = PLANNED_REPLACEMENT_COMPONENT_COST_POOL_CNY
        elif repair_type == "forced":
            pool = FORCED_REPLACEMENT_COMPONENT_COST_POOL_CNY
        else:
            raise ValueError(f"Unknown repair_type: {repair_type}")

        weight = self._component_cost_weight(comp, repair_type)
        denom = self._component_cost_weight_denominator(repair_type)
        return float(pool * weight / denom)

    def _maintenance_window_cost(self, selected_components: List[str], repair_type: str) -> Tuple[float, float, float]:
        selected_components = list(selected_components)
        if not selected_components:
            return 0.0, 0.0, 0.0

        if repair_type == "minor":
            fixed = MINOR_WINDOW_FIXED_COST_CNY
        elif repair_type == "major":
            fixed = MAJOR_WINDOW_FIXED_COST_CNY
        elif repair_type == "forced":
            fixed = FORCED_WINDOW_FIXED_COST_CNY
        else:
            raise ValueError(f"Unknown repair_type: {repair_type}")

        variable = sum(self._component_variable_cost(c, repair_type) for c in selected_components)
        return float(fixed + variable), float(fixed), float(variable)

    def _execute_minor_repair(self, selected: List[str]) -> Tuple[float, float, List[str]]:
        selected = [c for c in selected if c in self.components]
        if not selected:
            return 0.0, 0.0, []
        for c in selected:
            self._set_component_to_target_R(c, MINOR_REPAIR_TARGET_R, keep_irreversible=True)
        total, fixed, variable = self._maintenance_window_cost(selected, "minor")
        self.minor_repair_count += 1
        self.total_minor_components += len(selected)
        self.cum_minor_repair_cost_CNY += total
        self.cum_planned_maintenance_cost_CNY += total
        self.downtime_remaining = max(self.downtime_remaining, MINOR_REPAIR_DOWNTIME_DAYS)
        self.downtime_type = "minor_repair"
        self.last_maintenance_day = int(self.current_day)
        return float(total), float(total), selected

    def _execute_planned_replacement(self, selected: List[str]) -> Tuple[float, float, List[str]]:
        selected = [c for c in selected if c in self.components]
        if not selected:
            return 0.0, 0.0, []
        for c in selected:
            self._set_component_to_target_R(c, PLANNED_REPLACEMENT_TARGET_R, keep_irreversible=False)
        total, fixed, variable = self._maintenance_window_cost(selected, "major")
        self.planned_replacement_count += 1
        self.total_major_components += len(selected)
        self.cum_planned_replacement_cost_CNY += total
        self.cum_planned_maintenance_cost_CNY += total
        self.downtime_remaining = max(self.downtime_remaining, PLANNED_REPLACEMENT_DOWNTIME_DAYS)
        self.downtime_type = "planned_replacement"
        self.last_maintenance_day = int(self.current_day)
        return float(total), float(total), selected

    def _execute_major_window_with_internal_opportunity(
        self,
        selected_major: List[str],
        selected_minor: List[str],
    ) -> Tuple[float, float, float, float, List[str], List[str]]:
        """Execute a major window with internal opportunity minor repairs.

        Cost structure:
            C = C_fixed_major + sum(C_major_i) + sum(C_minor_j)

        The fixed window cost is charged only once.  Downtime is governed by
        the longest task, which is the major replacement duration in this
        combined window.  This implements the opportunity-maintenance principle
        that an already-opened major window can absorb minor repairs without a
        second mobilization.
        """
        selected_major = [c for c in selected_major if c in self.components]
        selected_minor = [c for c in selected_minor if c in self.components and c not in selected_major]

        if not selected_major and not selected_minor:
            return 0.0, 0.0, 0.0, 0.0, [], []

        for c in selected_major:
            self._set_component_to_target_R(c, PLANNED_REPLACEMENT_TARGET_R, keep_irreversible=False)
        for c in selected_minor:
            self._set_component_to_target_R(c, MINOR_REPAIR_TARGET_R, keep_irreversible=True)

        fixed = MAJOR_WINDOW_FIXED_COST_CNY
        major_variable = sum(self._component_variable_cost(c, "major") for c in selected_major)
        minor_variable = sum(self._component_variable_cost(c, "minor") for c in selected_minor)
        total = float(fixed + major_variable + minor_variable)

        self.planned_replacement_count += 1
        self.total_major_components += len(selected_major)
        self.total_minor_components += len(selected_minor)
        self.total_internal_opportunity_minor_components += len(selected_minor)
        if selected_minor:
            self.internal_opportunity_window_count += 1
            self.combined_major_minor_window_count += 1

        self.cum_planned_replacement_cost_CNY += float(fixed + major_variable)
        self.cum_minor_repair_cost_CNY += float(minor_variable)
        self.cum_planned_maintenance_cost_CNY += total

        self.downtime_remaining = max(self.downtime_remaining, PLANNED_REPLACEMENT_DOWNTIME_DAYS)
        self.downtime_type = "major_window_with_internal_opportunity" if selected_minor else "planned_replacement"
        self.last_maintenance_day = int(self.current_day)

        return total, float(fixed + major_variable), float(minor_variable), float(fixed), selected_major, selected_minor

    def _execute_forced_replacement_if_failed(self) -> Tuple[float, float, List[str]]:
        failed = self._failed_components(self._all_R())
        if not failed:
            return 0.0, 0.0, []
        for c in failed:
            self._set_component_to_target_R(c, FORCED_REPLACEMENT_TARGET_R, keep_irreversible=False)
        total, fixed, variable = self._maintenance_window_cost(failed, "forced")
        self.forced_replacement_event_count += 1
        self.failure_event_count += 1
        self.total_corrective_components += len(failed)
        self.cum_forced_replacement_cost_CNY += total
        self.cum_failure_penalty_CNY += FAILURE_EVENT_PENALTY_CNY
        self.downtime_remaining = max(self.downtime_remaining, FORCED_REPLACEMENT_DOWNTIME_DAYS)
        self.downtime_type = "forced_replacement"
        self.last_maintenance_day = int(self.current_day)
        return float(total), float(FAILURE_EVENT_PENALTY_CNY), failed

    # ---------------- Dynamics ----------------
    def _apply_daily_degradation(self, load_index: float, in_downtime_today: bool) -> None:
        for c in self.components:
            p = self.component_params[c]
            r_before = self._component_R(c)
            nonlinear = degradation_acceleration_from_R(r_before)
            load_acc = 1.0 + float(p.get("load_sensitivity", 0.0)) * float(load_index)
            base_rate = float(p.get("base_age_rate", 1.0))
            downtime_factor = 0.15 if in_downtime_today else 1.0
            delta_age = DEGRADATION_INCREMENT_SCALE * base_rate * nonlinear * load_acc * downtime_factor
            if r_before > R_MINOR_THRESHOLD:
                irr_share = 0.32
            elif r_before > R_HEALTH_PENALTY_THRESHOLD:
                irr_share = 0.38
            else:
                irr_share = 0.45
            self.age_irr[c] += delta_age * irr_share
            self.age_rep[c] += delta_age * (1.0 - irr_share)

    def _health_power_factor(self, r_t: float) -> float:
        r = float(np.clip(r_t, R_EPS, 1.0))
        if r >= R_MINOR_THRESHOLD:
            return 1.0
        if r >= R_HEALTH_PENALTY_THRESHOLD:
            return float(max(0.82, 1.0 - 0.20 * (R_MINOR_THRESHOLD - r)))
        return float(max(0.55, 0.95 - 0.80 * (R_HEALTH_PENALTY_THRESHOLD - r)))

    def step(self, action: int):
        if self.done or self.current_day >= self.horizon_days:
            return self._get_obs(), 0.0, True, self._build_info(
                attempted_action=0, executed_action=0, rejected_reason="already_done",
                generation_revenue=0.0, planned_maintenance_cost=0.0,
                minor_repair_cost=0.0, planned_replacement_cost=0.0,
                forced_replacement_cost=0.0, failure_penalty=0.0,
                health_penalty=0.0, invalid_action_penalty=0.0,
                reward_raw=0.0, reward_scaled=0.0, selected_minor=[], selected_major=[],
                corrective_components=[], base_energy_kwh=0.0, actual_energy_kwh=0.0,
                available_energy_kwh=0.0, in_downtime_today=False, fault_outage_today=False,
                r_before_action=self._all_R(), r_after_action=self._all_R(), r_before_corrective=self._all_R(),
            )

        attempted_action = int(action) if int(action) in [0, 1, 2] else 0
        action = attempted_action
        row = self._get_row()
        weather = self._weather_feasibility(row)
        base_energy_kwh = float(row.get("base_energy_kWh", 0.0))
        load_index = float(row.get("load_index", 0.0))
        potential_revenue_before = self._potential_revenue_from_row(row)
        low_revenue_flag = bool(potential_revenue_before <= self._low_revenue_threshold_cache)

        r_before_action = self._all_R()
        trigger_minor_before = self._minor_trigger_candidates(r_before_action)
        opportunity_minor_before = self._minor_opportunity_candidates(r_before_action, low_revenue=low_revenue_flag)
        minor_candidates_before = list(dict.fromkeys(trigger_minor_before + opportunity_minor_before))
        major_candidates_before = self._replacement_candidates(r_before_action)
        internal_opportunity_minor_before = [
            c for c in self._internal_opportunity_minor_candidates(r_before_action)
            if c not in major_candidates_before
        ]

        executed_action = 0
        rejected_reason = "none"
        selected_minor: List[str] = []
        selected_major: List[str] = []
        selected_internal_opportunity_minor: List[str] = []
        corrective_components: List[str] = []
        planned_maintenance_cost = 0.0
        minor_repair_cost = 0.0
        planned_replacement_cost = 0.0
        forced_replacement_cost = 0.0
        failure_penalty = 0.0
        invalid_action_penalty = 0.0

        already_in_downtime = self.downtime_remaining > 0
        if already_in_downtime and action > 0:
            invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
            rejected_reason = "in_downtime"
        elif action == 1:
            if not weather["minor"]:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "minor_weather_infeasible"
            elif not minor_candidates_before:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "no_minor_or_opportunity_candidate"
            else:
                planned_maintenance_cost, minor_repair_cost, selected_minor = self._execute_minor_repair(minor_candidates_before)
                executed_action = 1 if selected_minor else 0
        elif action == 2:
            if not major_candidates_before:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "no_major_candidate"
            elif not weather["major"]:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "major_weather_infeasible"
            else:
                (
                    planned_maintenance_cost,
                    planned_replacement_cost,
                    minor_repair_cost,
                    _combined_fixed_cost,
                    selected_major,
                    selected_internal_opportunity_minor,
                ) = self._execute_major_window_with_internal_opportunity(
                    major_candidates_before,
                    internal_opportunity_minor_before,
                )
                selected_minor = list(selected_internal_opportunity_minor)
                executed_action = 2 if (selected_major or selected_internal_opportunity_minor) else 0

        if invalid_action_penalty > 0.0:
            self.cum_invalid_action_penalty_CNY += invalid_action_penalty

        r_after_action = self._all_R()
        in_downtime_today = bool(already_in_downtime or (executed_action > 0 and self.downtime_remaining > 0))

        self._apply_daily_degradation(load_index=load_index, in_downtime_today=in_downtime_today)
        r_before_corrective = self._all_R()
        forced_replacement_cost, failure_penalty, corrective_components = self._execute_forced_replacement_if_failed()
        fault_outage_today = len(corrective_components) > 0
        if fault_outage_today:
            in_downtime_today = True

        r_after = self._all_R()
        r_t_after = self._turbine_R(r_after)
        available_energy_kwh = 0.0 if in_downtime_today else base_energy_kwh
        health_factor = self._health_power_factor(r_t_after)
        actual_energy_kwh = available_energy_kwh * health_factor

        base_revenue = base_energy_kwh * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE
        available_revenue = available_energy_kwh * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE
        generation_revenue = actual_energy_kwh * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE
        downtime_revenue_loss = max(0.0, base_revenue - available_revenue)
        health_revenue_loss = max(0.0, available_revenue - generation_revenue)

        health_penalty = turbine_health_penalty_from_R_t(r_t_after)
        maintenance_cost = planned_maintenance_cost + forced_replacement_cost + failure_penalty
        reward_raw = REWARD_W_REVENUE * generation_revenue - REWARD_W_MAINTENANCE * maintenance_cost - REWARD_W_HEALTH * health_penalty - invalid_action_penalty
        reward_scaled = reward_raw * REWARD_SCALE

        self.cum_base_revenue_CNY += base_revenue
        self.cum_available_revenue_CNY += available_revenue
        self.cum_generation_revenue_CNY += generation_revenue
        self.cum_downtime_revenue_loss_CNY += downtime_revenue_loss
        self.cum_health_revenue_loss_CNY += health_revenue_loss
        self.cum_health_penalty_CNY += health_penalty
        self.cum_training_reward_raw_CNY += reward_raw
        self.cum_scaled_reward += reward_scaled
        if in_downtime_today:
            self.downtime_days += 1
        if selected_minor and executed_action == 1:
            # External opportunity minor repairs are counted only for an
            # explicitly opened minor opportunity window.  Internal piggyback
            # minor repairs inside a major window are counted separately by
            # _execute_major_window_with_internal_opportunity().
            ext_selected = [c for c in selected_minor if c in opportunity_minor_before]
            if ext_selected:
                self.total_opportunity_minor_components += len(ext_selected)
                self.total_external_opportunity_minor_components += len(ext_selected)
                self.external_opportunity_window_count += 1

        if self.downtime_remaining > 0:
            self.downtime_remaining = max(0, self.downtime_remaining - 1)
            if self.downtime_remaining == 0:
                self.downtime_type = ""

        self.current_day += 1
        self.current_step += 1
        if self.current_day >= self.horizon_days:
            self.done = True

        info = self._build_info(
            attempted_action=attempted_action,
            executed_action=executed_action,
            rejected_reason=rejected_reason,
            generation_revenue=generation_revenue,
            planned_maintenance_cost=planned_maintenance_cost,
            minor_repair_cost=minor_repair_cost,
            planned_replacement_cost=planned_replacement_cost,
            forced_replacement_cost=forced_replacement_cost,
            failure_penalty=failure_penalty,
            health_penalty=health_penalty,
            invalid_action_penalty=invalid_action_penalty,
            reward_raw=reward_raw,
            reward_scaled=reward_scaled,
            selected_minor=selected_minor,
            selected_major=selected_major,
            selected_internal_opportunity_minor=selected_internal_opportunity_minor,
            corrective_components=corrective_components,
            trigger_minor_before=trigger_minor_before,
            opportunity_minor_before=opportunity_minor_before,
            internal_opportunity_minor_before=internal_opportunity_minor_before,
            major_candidates_before=major_candidates_before,
            external_opportunity_score=self._external_opportunity_score(row),
            potential_revenue_before=potential_revenue_before,
            low_revenue_flag=low_revenue_flag,
            weather=weather,
            base_energy_kwh=base_energy_kwh,
            actual_energy_kwh=actual_energy_kwh,
            available_energy_kwh=available_energy_kwh,
            in_downtime_today=in_downtime_today,
            fault_outage_today=fault_outage_today,
            r_before_action=r_before_action,
            r_after_action=r_after_action,
            r_before_corrective=r_before_corrective,
        )
        return self._get_obs(), float(reward_scaled), bool(self.done), info

    # ---------------- Info and summary ----------------
    def _build_info(self, **kwargs) -> Dict[str, Any]:
        r_after = self._all_R()
        r_before = kwargs.get("r_before_action", r_after)
        r_after_action = kwargs.get("r_after_action", r_after)
        r_before_corrective = kwargs.get("r_before_corrective", r_after)

        r_t_before = self._turbine_R(r_before)
        r_t_after_action = self._turbine_R(r_after_action)
        r_t_before_corrective = self._turbine_R(r_before_corrective)
        r_t_after = self._turbine_R(r_after)
        r_series_before = self._series_product_reliability(r_before)
        r_series_after_action = self._series_product_reliability(r_after_action)
        r_series_before_corrective = self._series_product_reliability(r_before_corrective)
        r_series_after = self._series_product_reliability(r_after)
        r_values = np.asarray(list(r_after.values()), dtype=float)

        selected_minor = list(kwargs.get("selected_minor", []))
        selected_major = list(kwargs.get("selected_major", []))
        selected_internal_opp_minor = list(kwargs.get("selected_internal_opportunity_minor", []))
        corrective_components = list(kwargs.get("corrective_components", []))
        selected_all = selected_minor + selected_major + corrective_components
        trigger_minor_before = list(kwargs.get("trigger_minor_before", []))
        opportunity_minor_before = list(kwargs.get("opportunity_minor_before", []))
        internal_opportunity_minor_before = list(kwargs.get("internal_opportunity_minor_before", []))
        major_candidates_before = list(kwargs.get("major_candidates_before", []))
        selected_opp_minor = [c for c in selected_minor if c in opportunity_minor_before]
        selected_internal_opp_minor = [c for c in selected_internal_opp_minor if c in selected_minor]
        current_action_mask = self.get_action_mask() if not self.done else np.asarray([1, 0, 0], dtype=np.float32)

        generation_revenue = float(kwargs.get("generation_revenue", 0.0))
        planned_maintenance_cost = float(kwargs.get("planned_maintenance_cost", 0.0))
        minor_repair_cost = float(kwargs.get("minor_repair_cost", 0.0))
        planned_replacement_cost = float(kwargs.get("planned_replacement_cost", 0.0))
        forced_replacement_cost = float(kwargs.get("forced_replacement_cost", 0.0))
        failure_penalty = float(kwargs.get("failure_penalty", 0.0))
        health_penalty = float(kwargs.get("health_penalty", 0.0))
        invalid_action_penalty = float(kwargs.get("invalid_action_penalty", 0.0))
        reward_raw = float(kwargs.get("reward_raw", 0.0))
        reward_scaled = float(kwargs.get("reward_scaled", 0.0))
        maintenance_cost = planned_maintenance_cost + forced_replacement_cost + failure_penalty
        economic_profit = generation_revenue - maintenance_cost - float(kwargs.get("derating_switch_cost_CNY", 0.0))
        risk_terms = build_unified_risk_logging_terms(health_penalty, failure_penalty, maintenance_cost, invalid_action_penalty)

        base_energy_kwh = float(kwargs.get("base_energy_kwh", 0.0))
        actual_energy_kwh = float(kwargs.get("actual_energy_kwh", 0.0))
        available_energy_kwh = float(kwargs.get("available_energy_kwh", 0.0))
        base_revenue = base_energy_kwh * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE
        available_revenue = available_energy_kwh * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE
        downtime_revenue_loss = max(0.0, base_revenue - available_revenue)
        health_revenue_loss = max(0.0, available_revenue - generation_revenue)
        weather = kwargs.get("weather", self._weather_feasibility())
        potential_revenue_before = float(kwargs.get("potential_revenue_before", base_revenue))
        low_revenue_flag = bool(kwargs.get("low_revenue_flag", potential_revenue_before <= self._low_revenue_threshold_cache))

        info: Dict[str, Any] = {
            "sim_day": int(self.current_day),
            "time_year": float(self.current_day / DAYS_PER_YEAR),
            "current_day": int(self.current_day),
            "current_step": int(self.current_step),
            "attempted_action": int(kwargs.get("attempted_action", 0)),
            "executed_action": int(kwargs.get("executed_action", 0)),
            "rejected_reason": str(kwargs.get("rejected_reason", "none")),

            "candidate_minor_before": ",".join(trigger_minor_before),
            "candidate_opportunity_minor_before": ",".join(opportunity_minor_before),
            "candidate_minor_only_before": ",".join(trigger_minor_before),
            "candidate_major_before": ",".join(major_candidates_before),
            "candidate_internal_opportunity_minor_before": ",".join(internal_opportunity_minor_before),
            "num_candidate_minor_before": int(len(trigger_minor_before)),
            "num_candidate_opportunity_minor_before": int(len(opportunity_minor_before)),
            "num_candidate_internal_opportunity_minor_before": int(len(internal_opportunity_minor_before)),
            "num_candidate_major_before": int(len(major_candidates_before)),
            "R_risk_threshold": float(R_RISK_THRESHOLD),
            "external_opportunity_score": float(kwargs.get("external_opportunity_score", self._external_opportunity_score())),
            "physical_action_mask_continue": int(float(current_action_mask[0]) > 0.5),
            "physical_action_mask_minor": int(float(current_action_mask[1]) > 0.5),
            "physical_action_mask_major": int(float(current_action_mask[2]) > 0.5),

            "selected_minor_components": ",".join(selected_minor),
            "selected_major_components": ",".join(selected_major),
            "selected_opportunity_minor_components": ",".join(selected_opp_minor),
            "selected_internal_opportunity_minor_components": ",".join(selected_internal_opp_minor),
            "selected_all_components": ",".join(selected_all),
            "minor_components": ",".join(selected_minor),
            "major_components": ",".join(selected_major),
            "corrective_components": ",".join(corrective_components),
            "num_selected_minor": int(len(selected_minor)),
            "num_selected_major": int(len(selected_major)),
            "num_selected_opportunity_minor": int(len(selected_opp_minor)),
            "num_selected_internal_opportunity_minor": int(len(selected_internal_opp_minor)),
            "num_selected_total": int(len(selected_all)),
            "is_combined_major_minor_window": int(len(selected_major) > 0 and len(selected_internal_opp_minor) > 0),
            "num_corrective_components": int(len(corrective_components)),

            "base_revenue_CNY": base_revenue,
            "available_revenue_CNY": available_revenue,
            "actual_revenue_CNY": generation_revenue,
            "generation_revenue_CNY": generation_revenue,
            "potential_revenue_before_maintenance_CNY": potential_revenue_before,
            "opportunity_low_revenue_threshold_CNY": float(self._low_revenue_threshold_cache),
            "opportunity_low_revenue_flag": int(low_revenue_flag),
            "downtime_revenue_loss_CNY": downtime_revenue_loss,
            "health_revenue_loss_CNY": health_revenue_loss,
            "planned_maintenance_cost_CNY": planned_maintenance_cost,
            "minor_repair_cost_CNY": minor_repair_cost,
            "minor_maintenance_cost_CNY": minor_repair_cost,
            "planned_replacement_cost_CNY": planned_replacement_cost,
            "major_maintenance_cost_CNY": planned_replacement_cost,
            "forced_replacement_cost_CNY": forced_replacement_cost,
            "corrective_maintenance_cost_CNY": forced_replacement_cost,
            "failure_penalty_CNY": failure_penalty,
            "maintenance_cost_CNY": maintenance_cost,
            "cost_model": "event_calibrated_hybrid_component_cost_v42",
            "minor_full_event_cost_CNY": MINOR_REPAIR_FULL_EVENT_COST_CNY,
            "major_full_event_cost_CNY": PLANNED_REPLACEMENT_FULL_EVENT_COST_CNY,
            "corrective_full_event_cost_CNY": FORCED_REPLACEMENT_FULL_EVENT_COST_CNY,
            "maintenance_total_cost_CNY": maintenance_cost,
            "om_total_cost_CNY": maintenance_cost,
            "economic_profit_CNY": economic_profit,
            "health_penalty_CNY": health_penalty,
            "excess_degradation_penalty_CNY": health_penalty,
            **risk_terms,
            "invalid_action_penalty_CNY": invalid_action_penalty,
            "training_reward_raw_CNY": reward_raw,
            "reward_CNY": reward_raw,
            "reward_scaled": reward_scaled,

            "base_energy_kWh": base_energy_kwh,
            "available_energy_kWh": available_energy_kwh,
            "actual_energy_kWh": actual_energy_kwh,
            "potential_energy_before_maintenance_kWh": base_energy_kwh,
            "downtime_energy_loss_kWh": max(0.0, base_energy_kwh - available_energy_kwh),
            "health_energy_loss_kWh": max(0.0, available_energy_kwh - actual_energy_kwh),
            "wind_speed_mps": float(weather.get("wind_speed_mps", 0.0)),
            "wind_speed": float(weather.get("wind_speed_mps", 0.0)),
            "is_minor_weather_feasible": int(bool(weather.get("minor", False))),
            "is_major_weather_feasible": int(bool(weather.get("major", False))),

            "in_downtime_today": int(bool(kwargs.get("in_downtime_today", False))),
            "fault_outage_today": int(bool(kwargs.get("fault_outage_today", False))),
            "downtime_type_today": str(self.downtime_type),
            "downtime_remaining_after": int(self.downtime_remaining),
            "downtime_after": int(self.downtime_remaining),
            "cooldown_remaining_after": 0,
            "cooldown_after": 0,

            # Paper-facing reliability variables.
            "R_t_before": r_t_before,
            "R_t_after_action": r_t_after_action,
            "R_t_before_corrective": r_t_before_corrective,
            "R_t": r_t_after,
            "R_t_after": r_t_after,
            "R_min_component_before": r_t_before,
            "R_min_component_after_action": r_t_after_action,
            "R_min_component_before_corrective": r_t_before_corrective,
            "R_min_component": r_t_after,
            "R_min_component_after": r_t_after,
            "R_bottleneck_before": r_t_before,
            "R_bottleneck_after_action": r_t_after_action,
            "R_bottleneck_before_corrective": r_t_before_corrective,
            "R_bottleneck": r_t_after,
            "R_bottleneck_after": r_t_after,
            # Legacy R_system aliases now equal the paper-facing turbine reliability R_t.
            "R_system_before": r_t_before,
            "R_system_after_action": r_t_after_action,
            "R_system": r_t_after,
            "R_system_after": r_t_after,
            # Strict series product is supplementary only.
            "R_series_product_before": r_series_before,
            "R_series_product_after_action": r_series_after_action,
            "R_series_product_before_corrective": r_series_before_corrective,
            "R_series_product": r_series_after,
            "R_system_series_before": r_series_before,
            "R_system_series_after_action": r_series_after_action,
            "R_system_series_before_corrective": r_series_before_corrective,
            "R_system_series_after": r_series_after,
            "R_mean_component_before": float(np.mean(list(r_before.values()))),
            "R_mean_component_after": float(np.mean(r_values)),
            "Risk_system_after": float(1.0 - r_t_after),
            "Risk_bottleneck_after": float(1.0 - r_t_after),
            "Mean_component_degradation_after": float(np.mean(1.0 - r_values)),
            "degradation_slow_max_after": float(np.max(1.0 - r_values)),
            "z_fast_norm_smooth_max_after": float(max(0.0, R_HEALTH_PENALTY_THRESHOLD - r_t_after)),

            "age_irr_mean_after": float(np.mean([self.age_irr[c] for c in self.components])),
            "age_rep_mean_after": float(np.mean([self.age_rep[c] for c in self.components])),
            "effective_age_mean_after": float(np.mean([self._component_effective_age(c) for c in self.components])),
            "mean_irreversible_age": float(np.mean([self.age_irr[c] for c in self.components])),
            "mean_repairable_age": float(np.mean([self.age_rep[c] for c in self.components])),
            "mean_effective_age": float(np.mean([self._component_effective_age(c) for c in self.components])),
            "age_irr_max_after": float(max(self.age_irr[c] for c in self.components)),
            "age_rep_max_after": float(max(self.age_rep[c] for c in self.components)),
            "effective_age_max_after": float(max(self._component_effective_age(c) for c in self.components)),

            "expected_fault_count_day": float(sum(max(0.0, R_FAILURE_THRESHOLD - r) / R_FAILURE_THRESHOLD for r in r_after.values())),
            "sampled_fault_count_day": int(len(corrective_components)),
            "fault_risk_index": float(max(0.0, R_HEALTH_PENALTY_THRESHOLD - r_t_after)),
            "minor_repair_count": float(self.minor_repair_count),
            "planned_replacement_count": float(self.planned_replacement_count),
            "forced_replacement_event_count": float(self.forced_replacement_event_count),
            "failure_event_count": float(self.failure_event_count),
            "minor_window_count": float(self.minor_repair_count),
            "major_window_count": float(self.planned_replacement_count),
            "corrective_window_count": float(self.forced_replacement_event_count),
            "total_minor_components": float(self.total_minor_components),
            "total_opportunity_minor_components": float(self.total_opportunity_minor_components),
            "total_external_opportunity_minor_components": float(self.total_external_opportunity_minor_components),
            "total_internal_opportunity_minor_components": float(self.total_internal_opportunity_minor_components),
            "total_major_components": float(self.total_major_components),
            "total_corrective_components": float(self.total_corrective_components),
            "external_opportunity_window_count": float(self.external_opportunity_window_count),
            "internal_opportunity_window_count": float(self.internal_opportunity_window_count),
            "combined_major_minor_window_count": float(self.combined_major_minor_window_count),
            "downtime_days": float(self.downtime_days),
            "availability": float(1.0 - self.downtime_days / max(self.current_day, 1)),

            "cum_base_revenue_CNY": float(self.cum_base_revenue_CNY),
            "cum_available_revenue_CNY": float(self.cum_available_revenue_CNY),
            "cum_generation_revenue_CNY": float(self.cum_generation_revenue_CNY),
            "cum_downtime_revenue_loss_CNY": float(self.cum_downtime_revenue_loss_CNY),
            "cum_health_revenue_loss_CNY": float(self.cum_health_revenue_loss_CNY),
            "cum_planned_maintenance_cost_CNY": float(self.cum_planned_maintenance_cost_CNY),
            "cum_forced_replacement_cost_CNY": float(self.cum_forced_replacement_cost_CNY),
            "cum_failure_penalty_CNY": float(self.cum_failure_penalty_CNY),
            "cum_health_penalty_CNY": float(self.cum_health_penalty_CNY),
            "cum_training_reward_raw_CNY": float(self.cum_training_reward_raw_CNY),
            "cum_scaled_reward": float(self.cum_scaled_reward),
        }

        for c in self.components:
            rr = r_after[c]
            info[f"{c}_R"] = float(rr)
            info[f"{c}_R_slow"] = float(rr)
            info[f"{c}_risk"] = float(1.0 - rr)
            info[f"{c}_degradation_slow"] = float(1.0 - rr)
            info[f"{c}_degradation"] = float(1.0 - rr)
            info[f"{c}_age_irr"] = float(self.age_irr[c])
            info[f"{c}_age_ir"] = float(self.age_irr[c])
            info[f"{c}_age_rep"] = float(self.age_rep[c])
            info[f"{c}_effective_age"] = float(self._component_effective_age(c))
            info[f"{c}_z_fast"] = float(max(0.0, R_HEALTH_PENALTY_THRESHOLD - rr))
            info[f"{c}_z_fast_norm_smooth"] = float(max(0.0, R_HEALTH_PENALTY_THRESHOLD - rr))
            info[f"{c}_fault_prob"] = float(1.0 if rr <= R_FAILURE_THRESHOLD else 0.0)
            hp = component_health_penalty_from_R(rr)
            info[f"{c}_health_penalty_CNY"] = float(hp)
            info[f"{c}_excess_degradation_penalty_CNY"] = float(hp)
        return info

    def get_summary(self) -> Dict[str, float]:
        r_dict = self._all_R()
        maintenance_cost = self.cum_planned_maintenance_cost_CNY + self.cum_forced_replacement_cost_CNY + self.cum_failure_penalty_CNY
        r_t = self._turbine_R(r_dict)
        r_series = self._series_product_reliability(r_dict)
        return {
            "total_scaled_reward": float(self.cum_scaled_reward),
            "base_revenue_CNY": float(self.cum_base_revenue_CNY),
            "available_revenue_CNY": float(self.cum_available_revenue_CNY),
            "actual_revenue_CNY": float(self.cum_generation_revenue_CNY),
            "generation_revenue_CNY": float(self.cum_generation_revenue_CNY),
            "downtime_revenue_loss_CNY": float(self.cum_downtime_revenue_loss_CNY),
            "health_revenue_loss_CNY": float(self.cum_health_revenue_loss_CNY),
            "planned_maintenance_cost_CNY": float(self.cum_planned_maintenance_cost_CNY),
            "minor_repair_cost_CNY": float(self.cum_minor_repair_cost_CNY),
            "planned_replacement_cost_CNY": float(self.cum_planned_replacement_cost_CNY),
            "forced_replacement_cost_CNY": float(self.cum_forced_replacement_cost_CNY),
            "failure_penalty_CNY": float(self.cum_failure_penalty_CNY),
            "health_penalty_CNY": float(self.cum_health_penalty_CNY),
            "excess_degradation_penalty_CNY": float(self.cum_health_penalty_CNY),
            "risk_penalty_CNY": float(self.cum_health_penalty_CNY),
            "total_risk_related_penalty_CNY": float(self.cum_health_penalty_CNY + self.cum_failure_penalty_CNY),
            "economic_profit_CNY": float(self.cum_generation_revenue_CNY - maintenance_cost - getattr(self, "cum_derating_switch_cost_CNY", 0.0)),
            "maintenance_cost_CNY": float(maintenance_cost),
            "maintenance_total_cost_CNY": float(maintenance_cost),
            "objective_cost_without_risk_CNY": float(maintenance_cost + self.cum_invalid_action_penalty_CNY),
            "objective_cost_with_risk_CNY": float(maintenance_cost + self.cum_health_penalty_CNY + self.cum_invalid_action_penalty_CNY),
            "invalid_action_penalty_CNY": float(self.cum_invalid_action_penalty_CNY),
            "minor_repair_count": float(self.minor_repair_count),
            "planned_replacement_count": float(self.planned_replacement_count),
            "forced_replacement_event_count": float(self.forced_replacement_event_count),
            "failure_event_count": float(self.failure_event_count),
            "minor_window_count": float(self.minor_repair_count),
            "major_window_count": float(self.planned_replacement_count),
            "corrective_window_count": float(self.forced_replacement_event_count),
            "total_minor_components": float(self.total_minor_components),
            "total_opportunity_minor_components": float(self.total_opportunity_minor_components),
            "total_external_opportunity_minor_components": float(self.total_external_opportunity_minor_components),
            "total_internal_opportunity_minor_components": float(self.total_internal_opportunity_minor_components),
            "total_major_components": float(self.total_major_components),
            "total_corrective_components": float(self.total_corrective_components),
            "external_opportunity_window_count": float(self.external_opportunity_window_count),
            "internal_opportunity_window_count": float(self.internal_opportunity_window_count),
            "combined_major_minor_window_count": float(self.combined_major_minor_window_count),
            "downtime_days": float(self.downtime_days),
            "current_day": int(self.current_day),
            "current_step": int(self.current_step),
            "R_t": float(r_t),
            "R_risk_threshold": float(R_RISK_THRESHOLD),
            "observation_dim": float(self.observation_dim),
            "R_system": float(r_t),
            "R_min_component": float(r_t),
            "R_series_product": float(r_series),
            "R_system_series_after": float(r_series),
            "availability": float(1.0 - self.downtime_days / max(self.current_day, 1)),
            "mean_irreversible_age": float(np.mean([self.age_irr[c] for c in self.components])),
            "mean_repairable_age": float(np.mean([self.age_rep[c] for c in self.components])),
            "mean_effective_age": float(np.mean([self._component_effective_age(c) for c in self.components])),
        }




# =========================================================
# 6. v47 component-level action wrapper
# =========================================================
# The original v46 environment above is kept intact for traceability.  The
# following class intentionally overrides the public environment name so that
# existing training scripts can import WindTurbineMaintenanceEnv as before.
#
# v47 design logic:
#   - action 0: continue;
#   - actions 1..15: minor window + agent-selected non-empty component subset;
#   - actions 16..30: major window + agent-selected non-empty component subset.
# The environment only executes the subset selected by the agent after physical
# feasibility checking.  It no longer automatically repairs all candidate
# components once a window is opened.
#
# This mirrors the component-level scheduling idea in lifecycle-aware OppM/OppOM:
# maintenance actions are explicit component activities and co-located repairs
# share one window cost and the longest downtime duration.  De-rating is not
# included in v47; it remains a future OppOM extension.

_BaseWindTurbineMaintenanceEnv = WindTurbineMaintenanceEnv

# Lifecycle-constraint references.  They are intentionally lower than the
# rule-based baselines observed under the same environment
#     CBM  ≈ 30 minor windows / 6 major windows
#     OppM ≈ 23 minor windows / 4 major windows
# Thus, the v47 policy is pushed toward sparse component-level PM.  High-risk
# exposure is allowed to increase moderately because the target is no longer
# near-zero risk, but corrective maintenance remains tightly constrained.
LIFECYCLE_MINOR_WINDOW_TARGET = 22
LIFECYCLE_MAJOR_WINDOW_TARGET = 3
LIFECYCLE_CORRECTIVE_MAX = 1
LIFECYCLE_HIGH_RISK_DAYS_TARGET = 1200

# CNY-equivalent terminal penalties.  These are written to the environment reward
# and info logs; PPO can either use env reward directly or consume these fields.
TERMINAL_MINOR_EXCESS_WEIGHT_CNY = 2.0e6
TERMINAL_MAJOR_EXCESS_WEIGHT_CNY = 3.0e6
TERMINAL_CORRECTIVE_EXCESS_WEIGHT_CNY = 8.0e6
TERMINAL_HIGH_RISK_EXCESS_WEIGHT_CNY = 1.0e6

# Dense budget-progress penalties provide earlier feedback than a pure terminal
# constraint.  They are deliberately weak; the terminal constraint is dominant.
DENSE_MINOR_BUDGET_WEIGHT_CNY = 2.0e4
DENSE_MAJOR_BUDGET_WEIGHT_CNY = 5.0e4
DENSE_MINOR_BUDGET_GRACE = 2.0
DENSE_MAJOR_BUDGET_GRACE = 1.0


class WindTurbineMaintenanceEnv(_BaseWindTurbineMaintenanceEnv):
    """v47 bottleneck-reliability component-action economic RL-OppM environment.

    The class inherits all wind, degradation, cost and opportunity-window
    mechanisms from v46, but changes the action space and reward-accounting
    interface:

        a_t = (m_t, B_t), m_t in {0,1,2}, B_t subset of components.

    Action IDs:
        0      continue;
        1-15   minor window with selected component subset;
        16-30  major window with selected component subset.

    A major window is feasible only if the selected subset contains at least
    one currently major-eligible component.  Additional selected components may
    be internally piggybacked as minor repairs if physically effective.

    Observation extension:
        The observation includes lifecycle budget ratios for minor windows,
        major windows, high-risk days and corrective events, plus remaining
        horizon ratio.  This makes the terminal lifecycle constraint learnable
        before the final day rather than only through delayed terminal feedback.
    """

    def __init__(self, *args, **kwargs):
        self._v47_initializing = True
        super().__init__(*args, **kwargs)
        self._build_component_action_map()
        self.action_space_n = len(self.action_map)
        self.action_dim = self.action_space_n
        self.n_actions = self.action_space_n
        self._v47_initializing = False
        obs = self._get_obs()
        self.observation_dim = int(len(obs))

    def _build_component_action_map(self) -> None:
        action_map = [{"action_id": 0, "window_type": 0, "components": tuple(), "label": "continue"}]
        aid = 1
        for window_type, label in [(1, "minor"), (2, "major")]:
            for mask in range(1, 2 ** self.n_components):
                comps = tuple(self.components[i] for i in range(self.n_components) if (mask >> i) & 1)
                action_map.append({
                    "action_id": aid,
                    "window_type": window_type,
                    "components": comps,
                    "component_mask_int": int(mask),
                    "label": f"{label}:" + "+".join(comps),
                })
                aid += 1
        self.action_map = action_map
        self.minor_action_ids = [a["action_id"] for a in action_map if a["window_type"] == 1]
        self.major_action_ids = [a["action_id"] for a in action_map if a["window_type"] == 2]

    def _decode_component_action(self, action: int) -> Dict[str, Any]:
        if not hasattr(self, "action_map"):
            self._build_component_action_map()
        try:
            aid = int(action)
        except Exception:
            aid = 0
        if aid < 0 or aid >= len(self.action_map):
            aid = 0
        return dict(self.action_map[aid])

    # ---------------- Lifecycle constraint helpers ----------------
    def _reset_v47_lifecycle_counters(self) -> None:
        self.episode_high_risk_days = 0
        self.cum_dense_budget_penalty_CNY = 0.0
        self.cum_terminal_constraint_penalty_CNY = 0.0
        self.last_dense_budget_penalty_CNY = 0.0
        self.last_terminal_constraint_penalty_CNY = 0.0

    def reset(self):
        obs = _BaseWindTurbineMaintenanceEnv.reset(self)
        self._reset_v47_lifecycle_counters()
        if not getattr(self, "_v47_initializing", False) and hasattr(self, "action_map"):
            obs = self._get_obs()
            self.observation_dim = int(len(obs))
        return obs

    def _lifecycle_progress(self) -> float:
        return float(np.clip((self.current_day + 1) / max(self.horizon_days, 1), 0.0, 1.0))

    def _dense_budget_penalty_CNY(self) -> float:
        progress = self._lifecycle_progress()
        allowed_minor_so_far = LIFECYCLE_MINOR_WINDOW_TARGET * progress + DENSE_MINOR_BUDGET_GRACE
        allowed_major_so_far = LIFECYCLE_MAJOR_WINDOW_TARGET * progress + DENSE_MAJOR_BUDGET_GRACE
        minor_over = max(0.0, float(self.minor_repair_count) - allowed_minor_so_far)
        major_over = max(0.0, float(self.planned_replacement_count) - allowed_major_so_far)
        penalty = DENSE_MINOR_BUDGET_WEIGHT_CNY * minor_over ** 2 + DENSE_MAJOR_BUDGET_WEIGHT_CNY * major_over ** 2
        return float(penalty)

    def _terminal_constraint_penalty_CNY(self) -> float:
        minor_over = max(0.0, float(self.minor_repair_count) - LIFECYCLE_MINOR_WINDOW_TARGET) / max(LIFECYCLE_MINOR_WINDOW_TARGET, 1.0)
        major_over = max(0.0, float(self.planned_replacement_count) - LIFECYCLE_MAJOR_WINDOW_TARGET) / max(LIFECYCLE_MAJOR_WINDOW_TARGET, 1.0)
        cm_over = max(0.0, float(self.forced_replacement_event_count) - LIFECYCLE_CORRECTIVE_MAX)
        risk_over = max(0.0, float(self.episode_high_risk_days) - LIFECYCLE_HIGH_RISK_DAYS_TARGET) / max(LIFECYCLE_HIGH_RISK_DAYS_TARGET, 1.0)
        penalty = (
            TERMINAL_MINOR_EXCESS_WEIGHT_CNY * minor_over ** 2
            + TERMINAL_MAJOR_EXCESS_WEIGHT_CNY * major_over ** 2
            + TERMINAL_CORRECTIVE_EXCESS_WEIGHT_CNY * cm_over ** 2
            + TERMINAL_HIGH_RISK_EXCESS_WEIGHT_CNY * risk_over ** 2
        )
        return float(penalty)

    # ---------------- Component-level masks ----------------
    def get_action_mask(self):
        if not hasattr(self, "action_map"):
            return np.asarray([1, 0, 0], dtype=np.float32)
        if self.done or self.current_day >= self.horizon_days:
            mask = np.zeros(self.action_space_n, dtype=np.float32)
            mask[0] = 1.0
            return mask
        if self.downtime_remaining > 0:
            mask = np.zeros(self.action_space_n, dtype=np.float32)
            mask[0] = 1.0
            return mask

        row = self._get_row()
        weather = self._weather_feasibility(row)
        r_dict = self._all_R()
        if self._failed_components(r_dict):
            mask = np.zeros(self.action_space_n, dtype=np.float32)
            mask[0] = 1.0
            return mask

        low_revenue = self._is_external_opportunity_window(row)
        minor_set = set(self._minor_trigger_candidates(r_dict) + self._minor_opportunity_candidates(r_dict, low_revenue=low_revenue))
        major_set = set(self._replacement_candidates(r_dict))
        internal_set = set(c for c in self._internal_opportunity_minor_candidates(r_dict) if c not in major_set)
        major_union = major_set | internal_set

        mask = np.zeros(self.action_space_n, dtype=np.float32)
        mask[0] = 1.0  # continue is not hard-masked by reliability risk
        for item in self.action_map[1:]:
            aid = int(item["action_id"])
            comps = set(item["components"])
            if item["window_type"] == 1:
                if bool(comps) and comps.issubset(minor_set) and weather["minor"]:
                    mask[aid] = 1.0
            elif item["window_type"] == 2:
                if bool(comps) and comps.issubset(major_union) and len(comps & major_set) > 0 and weather["major"]:
                    mask[aid] = 1.0
        return mask

    def get_valid_action_mask(self):
        return self.get_action_mask()

    def _get_obs(self):
        # During base-class initialization use the original observation until
        # the component action map exists.
        if not hasattr(self, "action_map"):
            return _BaseWindTurbineMaintenanceEnv._get_obs(self)

        row = self._get_row()
        time_norm = min(1.0, self.current_day / max(1, self.horizon_days))
        wind = float(row.get("wind_speed", row.get("wind_speed_mps", 0.0)))
        wind_norm = wind / 25.0
        load_norm = float(row.get("load_index", 0.0))
        obs = [time_norm, wind_norm, load_norm]

        r_dict = self._all_R()
        r_values = np.asarray(list(r_dict.values()), dtype=float)
        r_t = self._turbine_R(r_dict)
        r_mean = float(np.mean(r_values)) if len(r_values) else r_t

        for c in self.components:
            p = self.component_params[c]
            eta = max(float(p["eta"]), R_EPS)
            r = r_dict[c]
            obs.extend([
                float(r),
                float(1.0 - r),
                float(min(self.age_irr[c] / eta, 3.0) / 3.0),
                float(min(self.age_rep[c] / eta, 3.0) / 3.0),
                float(1.0 - r),
            ])

        obs.append(1.0 if self.downtime_remaining > 0 else 0.0)

        potential_revenue = self._potential_revenue_from_row(row)
        max_daily_revenue = max(RATED_POWER_KW * 24.0 * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE, R_EPS)
        low_revenue_flag = 1.0 if potential_revenue <= self._low_revenue_threshold_cache else 0.0
        external_opportunity_score = self._external_opportunity_score(row)
        weather = self._weather_feasibility(row)
        minor_candidates = self._minor_candidates(r_dict)
        major_candidates = self._replacement_candidates(r_dict)
        internal_opp_minor_candidates = self._internal_opportunity_minor_candidates(r_dict)
        mask = self.get_action_mask()

        if self.last_maintenance_day < 0:
            days_since_last_maint_norm = 1.0
        else:
            days_since = max(0, self.current_day - int(self.last_maintenance_day))
            days_since_last_maint_norm = min(1.0, days_since / 730.0)

        cumulative_cost_norm = float(np.clip(math.log1p(self.cum_planned_maintenance_cost_CNY + self.cum_forced_replacement_cost_CNY) / math.log1p(2.0e7), 0.0, 1.0))
        minor_budget_ratio = float(np.clip(self.minor_repair_count / max(LIFECYCLE_MINOR_WINDOW_TARGET, 1), 0.0, 3.0) / 3.0)
        major_budget_ratio = float(np.clip(self.planned_replacement_count / max(LIFECYCLE_MAJOR_WINDOW_TARGET, 1), 0.0, 3.0) / 3.0)
        risk_budget_ratio = float(np.clip(getattr(self, "episode_high_risk_days", 0) / max(LIFECYCLE_HIGH_RISK_DAYS_TARGET, 1), 0.0, 3.0) / 3.0)
        cm_budget_ratio = float(np.clip(self.forced_replacement_event_count / max(LIFECYCLE_CORRECTIVE_MAX + 1, 1), 0.0, 3.0) / 3.0)
        remaining_life_ratio = float(np.clip((self.horizon_days - self.current_day) / max(self.horizon_days, 1), 0.0, 1.0))

        minor_valid_fraction = float(np.sum(mask[self.minor_action_ids]) / max(len(self.minor_action_ids), 1))
        major_valid_fraction = float(np.sum(mask[self.major_action_ids]) / max(len(self.major_action_ids), 1))

        obs.extend([
            float(r_t),
            float(r_mean),
            float(1.0 if r_t <= R_RISK_THRESHOLD else 0.0),
            float(low_revenue_flag),
            float(external_opportunity_score),
            float(1.0 if weather["minor"] else 0.0),
            float(1.0 if weather["major"] else 0.0),
            float(min(len(minor_candidates) / max(self.n_components, 1), 1.0)),
            float(min(len(major_candidates) / max(self.n_components, 1), 1.0)),
            float(min(len(internal_opp_minor_candidates) / max(self.n_components, 1), 1.0)),
            float(mask[0]),
            float(minor_valid_fraction),
            float(major_valid_fraction),
            float(np.clip(potential_revenue / max_daily_revenue, 0.0, 1.0)),
            float(cumulative_cost_norm),
            float(days_since_last_maint_norm),
            float(minor_budget_ratio),
            float(major_budget_ratio),
            float(risk_budget_ratio),
            float(cm_budget_ratio),
            float(remaining_life_ratio),
        ])
        return np.asarray(obs, dtype=np.float32)

    # ---------------- Component-level execution ----------------
    def step(self, action: int):
        if self.done or self.current_day >= self.horizon_days:
            return self._get_obs(), 0.0, True, self._build_info(
                attempted_action=0, executed_action=0, rejected_reason="already_done",
                generation_revenue=0.0, planned_maintenance_cost=0.0,
                minor_repair_cost=0.0, planned_replacement_cost=0.0,
                forced_replacement_cost=0.0, failure_penalty=0.0,
                health_penalty=0.0, invalid_action_penalty=0.0,
                reward_raw=0.0, reward_scaled=0.0, selected_minor=[], selected_major=[],
                corrective_components=[], base_energy_kwh=0.0, actual_energy_kwh=0.0,
                available_energy_kwh=0.0, in_downtime_today=False, fault_outage_today=False,
                r_before_action=self._all_R(), r_after_action=self._all_R(), r_before_corrective=self._all_R(),
                action_window_type=0, action_component_subset=[], dense_budget_penalty=0.0,
                terminal_constraint_penalty=0.0,
            )

        action_desc = self._decode_component_action(action)
        attempted_action = int(action_desc["action_id"])
        action_window_type = int(action_desc["window_type"])
        action_subset = list(action_desc["components"])

        row = self._get_row()
        weather = self._weather_feasibility(row)
        base_energy_kwh = float(row.get("base_energy_kWh", 0.0))
        load_index = float(row.get("load_index", 0.0))
        potential_revenue_before = self._potential_revenue_from_row(row)
        low_revenue_flag = bool(potential_revenue_before <= self._low_revenue_threshold_cache)

        r_before_action = self._all_R()
        trigger_minor_before = self._minor_trigger_candidates(r_before_action)
        opportunity_minor_before = self._minor_opportunity_candidates(r_before_action, low_revenue=low_revenue_flag)
        minor_candidates_before = list(dict.fromkeys(trigger_minor_before + opportunity_minor_before))
        major_candidates_before = self._replacement_candidates(r_before_action)
        internal_opportunity_minor_before = [c for c in self._internal_opportunity_minor_candidates(r_before_action) if c not in major_candidates_before]

        executed_action = 0
        rejected_reason = "none"
        selected_minor: List[str] = []
        selected_major: List[str] = []
        selected_internal_opportunity_minor: List[str] = []
        corrective_components: List[str] = []
        planned_maintenance_cost = 0.0
        minor_repair_cost = 0.0
        planned_replacement_cost = 0.0
        forced_replacement_cost = 0.0
        failure_penalty = 0.0
        invalid_action_penalty = 0.0

        already_in_downtime = self.downtime_remaining > 0
        valid_mask = self.get_action_mask()
        invalid_action = attempted_action >= len(valid_mask) or valid_mask[attempted_action] <= 0.5

        if already_in_downtime and action_window_type > 0:
            invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
            rejected_reason = "in_downtime"
        elif invalid_action and action_window_type > 0:
            invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
            rejected_reason = "component_action_mask_infeasible"
        elif action_window_type == 1:
            feasible = set(minor_candidates_before)
            selected_minor_pre = [c for c in action_subset if c in feasible]
            if not weather["minor"]:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "minor_weather_infeasible"
            elif not selected_minor_pre or set(action_subset) - feasible:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "selected_minor_subset_infeasible"
            else:
                planned_maintenance_cost, minor_repair_cost, selected_minor = self._execute_minor_repair(selected_minor_pre)
                executed_action = 1 if selected_minor else 0
        elif action_window_type == 2:
            major_feasible = set(major_candidates_before)
            internal_feasible = set(internal_opportunity_minor_before)
            union_feasible = major_feasible | internal_feasible
            selected_major_pre = [c for c in action_subset if c in major_feasible]
            selected_internal_pre = [c for c in action_subset if c in internal_feasible and c not in selected_major_pre]
            if not weather["major"]:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "major_weather_infeasible"
            elif not selected_major_pre:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "major_action_without_major_component"
            elif set(action_subset) - union_feasible:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "selected_major_subset_infeasible"
            else:
                (
                    planned_maintenance_cost,
                    planned_replacement_cost,
                    minor_repair_cost,
                    _combined_fixed_cost,
                    selected_major,
                    selected_internal_opportunity_minor,
                ) = self._execute_major_window_with_internal_opportunity(selected_major_pre, selected_internal_pre)
                selected_minor = list(selected_internal_opportunity_minor)
                executed_action = 2 if selected_major else 0

        if invalid_action_penalty > 0.0:
            self.cum_invalid_action_penalty_CNY += invalid_action_penalty

        r_after_action = self._all_R()
        in_downtime_today = bool(already_in_downtime or (executed_action > 0 and self.downtime_remaining > 0))

        self._apply_daily_degradation(load_index=load_index, in_downtime_today=in_downtime_today)
        r_before_corrective = self._all_R()
        forced_replacement_cost, failure_penalty, corrective_components = self._execute_forced_replacement_if_failed()
        fault_outage_today = len(corrective_components) > 0
        if fault_outage_today:
            in_downtime_today = True

        r_after = self._all_R()
        r_t_after = self._turbine_R(r_after)
        if r_t_after <= R_RISK_THRESHOLD:
            self.episode_high_risk_days += 1

        dense_budget_penalty = self._dense_budget_penalty_CNY()
        will_done = (self.current_day + 1) >= self.horizon_days
        terminal_constraint_penalty = self._terminal_constraint_penalty_CNY() if will_done else 0.0
        self.last_dense_budget_penalty_CNY = float(dense_budget_penalty)
        self.last_terminal_constraint_penalty_CNY = float(terminal_constraint_penalty)
        self.cum_dense_budget_penalty_CNY += float(dense_budget_penalty)
        self.cum_terminal_constraint_penalty_CNY += float(terminal_constraint_penalty)

        available_energy_kwh = 0.0 if in_downtime_today else base_energy_kwh
        health_factor = self._health_power_factor(r_t_after)
        actual_energy_kwh = available_energy_kwh * health_factor

        base_revenue = base_energy_kwh * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE
        available_revenue = available_energy_kwh * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE
        generation_revenue = actual_energy_kwh * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE
        downtime_revenue_loss = max(0.0, base_revenue - available_revenue)
        health_revenue_loss = max(0.0, available_revenue - generation_revenue)

        health_penalty = turbine_health_penalty_from_R_t(r_t_after)
        maintenance_cost = planned_maintenance_cost + forced_replacement_cost + failure_penalty
        reward_raw = (
            REWARD_W_REVENUE * generation_revenue
            - REWARD_W_MAINTENANCE * maintenance_cost
            - REWARD_W_HEALTH * health_penalty
            - invalid_action_penalty
            - dense_budget_penalty
            - terminal_constraint_penalty
        )
        reward_scaled = reward_raw * REWARD_SCALE

        self.cum_base_revenue_CNY += base_revenue
        self.cum_available_revenue_CNY += available_revenue
        self.cum_generation_revenue_CNY += generation_revenue
        self.cum_downtime_revenue_loss_CNY += downtime_revenue_loss
        self.cum_health_revenue_loss_CNY += health_revenue_loss
        self.cum_health_penalty_CNY += health_penalty
        self.cum_training_reward_raw_CNY += reward_raw
        self.cum_scaled_reward += reward_scaled
        if in_downtime_today:
            self.downtime_days += 1
        if selected_minor:
            ext_selected = [c for c in selected_minor if c in opportunity_minor_before]
            if ext_selected:
                self.total_opportunity_minor_components += len(ext_selected)
                self.total_external_opportunity_minor_components += len(ext_selected)
                self.external_opportunity_window_count += 1

        if self.downtime_remaining > 0:
            self.downtime_remaining = max(0, self.downtime_remaining - 1)
            if self.downtime_remaining == 0:
                self.downtime_type = ""

        self.current_day += 1
        self.current_step += 1
        if self.current_day >= self.horizon_days:
            self.done = True

        info = self._build_info(
            attempted_action=attempted_action,
            executed_action=executed_action,
            rejected_reason=rejected_reason,
            generation_revenue=generation_revenue,
            planned_maintenance_cost=planned_maintenance_cost,
            minor_repair_cost=minor_repair_cost,
            planned_replacement_cost=planned_replacement_cost,
            forced_replacement_cost=forced_replacement_cost,
            failure_penalty=failure_penalty,
            health_penalty=health_penalty,
            invalid_action_penalty=invalid_action_penalty,
            reward_raw=reward_raw,
            reward_scaled=reward_scaled,
            selected_minor=selected_minor,
            selected_major=selected_major,
            selected_internal_opportunity_minor=selected_internal_opportunity_minor,
            corrective_components=corrective_components,
            trigger_minor_before=trigger_minor_before,
            opportunity_minor_before=opportunity_minor_before,
            internal_opportunity_minor_before=internal_opportunity_minor_before,
            major_candidates_before=major_candidates_before,
            external_opportunity_score=self._external_opportunity_score(row),
            potential_revenue_before=potential_revenue_before,
            low_revenue_flag=low_revenue_flag,
            weather=weather,
            base_energy_kwh=base_energy_kwh,
            actual_energy_kwh=actual_energy_kwh,
            available_energy_kwh=available_energy_kwh,
            in_downtime_today=in_downtime_today,
            fault_outage_today=fault_outage_today,
            r_before_action=r_before_action,
            r_after_action=r_after_action,
            r_before_corrective=r_before_corrective,
            action_window_type=action_window_type,
            action_component_subset=action_subset,
            action_label=str(action_desc.get("label", "")),
            dense_budget_penalty=dense_budget_penalty,
            terminal_constraint_penalty=terminal_constraint_penalty,
        )
        return self._get_obs(), float(reward_scaled), bool(self.done), info

    def _build_info(self, **kwargs) -> Dict[str, Any]:
        info = _BaseWindTurbineMaintenanceEnv._build_info(self, **kwargs)
        if not hasattr(self, "action_map"):
            return info
        mask = self.get_action_mask()
        minor_valid_count = int(np.sum(mask[self.minor_action_ids])) if len(mask) == self.action_space_n else 0
        major_valid_count = int(np.sum(mask[self.major_action_ids])) if len(mask) == self.action_space_n else 0
        action_subset = list(kwargs.get("action_component_subset", []))
        action_window_type = int(kwargs.get("action_window_type", 0))
        dense_budget_penalty = float(kwargs.get("dense_budget_penalty", getattr(self, "last_dense_budget_penalty_CNY", 0.0)))
        terminal_constraint_penalty = float(kwargs.get("terminal_constraint_penalty", getattr(self, "last_terminal_constraint_penalty_CNY", 0.0)))

        valid_action_ids = [int(i) for i, v in enumerate(mask) if float(v) > 0.5]
        valid_action_labels = []
        for aid in valid_action_ids:
            if 0 <= aid < len(self.action_map):
                valid_action_labels.append(str(self.action_map[aid].get("label", aid)))

        info.update({
            "v47_component_level_action_space": 1,
            "action_space_n": int(self.action_space_n),
            "action_dim": int(self.action_space_n),
            "action_label": str(kwargs.get("action_label", "")),
            "action_window_type": int(action_window_type),
            "action_component_subset": ",".join(action_subset),
            "agent_selected_components": ",".join(action_subset),
            "agent_selected_component_count": int(len(action_subset)),
            "valid_component_minor_action_count": int(minor_valid_count),
            "valid_component_major_action_count": int(major_valid_count),
            "physical_action_mask_continue": int(mask[0] > 0.5) if len(mask) else 1,
            "physical_action_mask_minor": int(minor_valid_count > 0),
            "physical_action_mask_major": int(major_valid_count > 0),
            "component_action_mask_length": int(len(mask)),
            "component_action_mask_valid_count": int(np.sum(mask)),
            "valid_component_action_ids": ",".join(map(str, valid_action_ids)),
            "valid_component_action_labels": "|".join(valid_action_labels),
            "episode_minor_window_count": float(self.minor_repair_count),
            "episode_major_window_count": float(self.planned_replacement_count),
            "episode_corrective_window_count": float(self.forced_replacement_event_count),
            "episode_high_risk_days": float(getattr(self, "episode_high_risk_days", 0)),
            "lifecycle_minor_window_target": float(LIFECYCLE_MINOR_WINDOW_TARGET),
            "lifecycle_major_window_target": float(LIFECYCLE_MAJOR_WINDOW_TARGET),
            "lifecycle_corrective_max": float(LIFECYCLE_CORRECTIVE_MAX),
            "lifecycle_high_risk_days_target": float(LIFECYCLE_HIGH_RISK_DAYS_TARGET),
            "minor_budget_ratio": float(self.minor_repair_count / max(LIFECYCLE_MINOR_WINDOW_TARGET, 1)),
            "major_budget_ratio": float(self.planned_replacement_count / max(LIFECYCLE_MAJOR_WINDOW_TARGET, 1)),
            "corrective_budget_ratio": float(self.forced_replacement_event_count / max(LIFECYCLE_CORRECTIVE_MAX + 1, 1)),
            "high_risk_budget_ratio": float(getattr(self, "episode_high_risk_days", 0) / max(LIFECYCLE_HIGH_RISK_DAYS_TARGET, 1)),
            "dense_budget_penalty_CNY": dense_budget_penalty,
            "terminal_constraint_penalty_CNY": terminal_constraint_penalty,
            "cum_dense_budget_penalty_CNY": float(getattr(self, "cum_dense_budget_penalty_CNY", 0.0)),
            "cum_terminal_constraint_penalty_CNY": float(getattr(self, "cum_terminal_constraint_penalty_CNY", 0.0)),
            "lifecycle_constraint_penalty_CNY": dense_budget_penalty + terminal_constraint_penalty,
        })
        return info

    def get_summary(self) -> Dict[str, float]:
        summary = _BaseWindTurbineMaintenanceEnv.get_summary(self)
        terminal_penalty = self._terminal_constraint_penalty_CNY()
        summary.update({
            "v47_component_level_action_space": 1.0,
            "action_space_n": float(self.action_space_n),
            "episode_high_risk_days": float(getattr(self, "episode_high_risk_days", 0)),
            "lifecycle_minor_window_target": float(LIFECYCLE_MINOR_WINDOW_TARGET),
            "lifecycle_major_window_target": float(LIFECYCLE_MAJOR_WINDOW_TARGET),
            "lifecycle_corrective_max": float(LIFECYCLE_CORRECTIVE_MAX),
            "lifecycle_high_risk_days_target": float(LIFECYCLE_HIGH_RISK_DAYS_TARGET),
            "dense_budget_penalty_CNY": float(getattr(self, "cum_dense_budget_penalty_CNY", 0.0)),
            "terminal_constraint_penalty_CNY": float(terminal_penalty),
            "cum_terminal_constraint_penalty_CNY": float(getattr(self, "cum_terminal_constraint_penalty_CNY", 0.0)),
            "minor_budget_violation": float(max(0.0, self.minor_repair_count - LIFECYCLE_MINOR_WINDOW_TARGET)),
            "major_budget_violation": float(max(0.0, self.planned_replacement_count - LIFECYCLE_MAJOR_WINDOW_TARGET)),
            "corrective_budget_violation": float(max(0.0, self.forced_replacement_event_count - LIFECYCLE_CORRECTIVE_MAX)),
            "high_risk_budget_violation": float(max(0.0, getattr(self, "episode_high_risk_days", 0) - LIFECYCLE_HIGH_RISK_DAYS_TARGET)),
            "observation_dim": float(self.observation_dim),
        })
        return summary


# =========================================================
# 6. Environment checks
# =========================================================
def smoke_test(seed: int = 42, horizon_days: int = HORIZON_DAYS) -> Dict[str, float]:
    env_df = load_daily_environment(horizon_days=horizon_days, seed=seed)
    env = WindTurbineMaintenanceEnv(env_df=env_df, component_params=COMPONENT_PARAMS, horizon_days=horizon_days, seed=seed)
    total_reward = 0.0
    while True:
        mask = env.get_action_mask()
        valid = np.where(np.asarray(mask, dtype=float) > 0.5)[0]
        major_valid = [int(a) for a in valid if int(a) >= 16]
        minor_valid = [int(a) for a in valid if 1 <= int(a) < 16]
        if major_valid:
            action = major_valid[0]
        elif minor_valid:
            action = minor_valid[0]
        else:
            action = 0
        obs, reward, done, info = env.step(action)
        total_reward += float(reward)
        if done:
            break
    summary = env.get_summary()
    summary["total_scaled_reward_check"] = total_reward
    return summary


def run_three_seed_smoke_tests(seeds=(42, 2024, 3407), horizon_days: int = HORIZON_DAYS, save_csv: Optional[str] = None) -> pd.DataFrame:
    rows = [smoke_test(seed=int(s), horizon_days=horizon_days) | {"seed": int(s)} for s in seeds]
    df = pd.DataFrame(rows)
    if save_csv is not None:
        os.makedirs(os.path.dirname(save_csv), exist_ok=True)
        df.to_csv(save_csv, index=False, encoding="utf-8-sig")
    return df




# =============================================================================
# v48 final override: component-level actions without manual lifecycle-count targets
# =============================================================================
#
# The previous v47 wrapper introduced explicit lifecycle count targets
# (minor<=22, major<=3).  That makes the training objective partly rule-driven.
# v48 keeps the Applied-Energy-style component-level maintenance action space,
# but removes all lifecycle-count budget penalties from the environment reward.
#
# The agent now learns from:
#   - actual generation revenue,
#   - real maintenance / replacement / corrective costs,
#   - reliability-risk and corrective consequences,
#   - physical feasibility through action masks.
#
# Minor/major counts are still logged for analysis, but they are not imposed as
# reward constraints or observation budgets.

_ComponentActionLifecycleEnvBase = WindTurbineMaintenanceEnv


class WindTurbineMaintenanceEnv(_ComponentActionLifecycleEnvBase):
    """v48 component-action economic self-learning environment.

    Action space:
        0      continue
        1-15   minor window + selected non-empty component subset
        16-30  major window + selected non-empty component subset

    Compared with v47:
        - no manual minor/major lifecycle-count target is imposed;
        - no dense budget penalty is repeated day by day;
        - no terminal lifecycle-count penalty is applied;
        - budget-ratio observation channels are removed;
        - component-level action masks and execution are preserved.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        obs = self._get_obs()
        self.observation_dim = int(len(obs))

    def _reset_v47_lifecycle_counters(self) -> None:
        # Keep risk counters only for analysis.  No lifecycle target penalty.
        self.episode_high_risk_days = 0
        self.cum_dense_budget_penalty_CNY = 0.0
        self.cum_terminal_constraint_penalty_CNY = 0.0
        self.last_dense_budget_penalty_CNY = 0.0
        self.last_terminal_constraint_penalty_CNY = 0.0

    def _dense_budget_penalty_CNY(self) -> float:
        return 0.0

    def _terminal_constraint_penalty_CNY(self) -> float:
        return 0.0

    def _get_obs(self):
        obs = _ComponentActionLifecycleEnvBase._get_obs(self)
        obs = np.asarray(obs, dtype=np.float32)

        # v47 appended five lifecycle-budget features at the end:
        # minor_budget_ratio, major_budget_ratio, risk_budget_ratio,
        # cm_budget_ratio, remaining_life_ratio.
        # Remove the four target-ratio features and retain only remaining life.
        if obs.shape[0] >= 45:
            obs = np.concatenate([obs[:-5], obs[-1:]]).astype(np.float32)
        return obs

    def reset(self):
        obs = _ComponentActionLifecycleEnvBase.reset(self)
        self._reset_v47_lifecycle_counters()
        obs = self._get_obs()
        self.observation_dim = int(len(obs))
        return obs

    def _build_info(self, *args, **kwargs):
        info = _ComponentActionLifecycleEnvBase._build_info(self, *args, **kwargs)

        # Neutralize lifecycle target fields inherited from v47 so that PPO
        # does not accidentally treat them as hard design objectives.
        info["v49_bottleneck_component_action_economic"] = 1
        info["v47_lifecycle_constraints_disabled"] = 1
        info["dense_budget_penalty_CNY"] = 0.0
        info["terminal_constraint_penalty_CNY"] = 0.0
        info["lifecycle_constraint_penalty_CNY"] = 0.0
        info["cum_dense_budget_penalty_CNY"] = 0.0
        info["cum_terminal_constraint_penalty_CNY"] = 0.0

        # Keep cumulative counts only as diagnostics.
        info["episode_minor_window_count"] = float(getattr(self, "minor_repair_count", 0.0))
        info["episode_major_window_count"] = float(getattr(self, "planned_replacement_count", 0.0))
        info["episode_corrective_window_count"] = float(getattr(self, "forced_replacement_event_count", 0.0))
        info["episode_high_risk_days"] = float(getattr(self, "episode_high_risk_days", 0.0))
        return info

    def episode_summary_extra(self) -> dict:
        # Preserve diagnostic fields without target violation terms.
        return {
            "v49_bottleneck_component_action_economic": 1,
            "episode_minor_window_count": float(getattr(self, "minor_repair_count", 0.0)),
            "episode_major_window_count": float(getattr(self, "planned_replacement_count", 0.0)),
            "episode_corrective_window_count": float(getattr(self, "forced_replacement_event_count", 0.0)),
            "episode_high_risk_days": float(getattr(self, "episode_high_risk_days", 0.0)),
            "dense_budget_penalty_CNY": 0.0,
            "terminal_constraint_penalty_CNY": 0.0,
        }




# =============================================================================
# v49 final override: explicit bottleneck reliability and component diagnostics
# =============================================================================
#
# v49 keeps the v48 self-learning setup:
#   - 31 component-level actions;
#   - no manual minor/major count constraints;
#   - no dense or terminal lifecycle-count penalty.
#
# The only paper-facing turbine reliability is the bottleneck reliability:
#     R_t = min_i R_{i,t}.
# Strict series-product reliability is logged only as a supplementary diagnostic.

_BottleneckComponentActionBaseEnv = WindTurbineMaintenanceEnv


class WindTurbineMaintenanceEnv(_BottleneckComponentActionBaseEnv):
    """v49 bottleneck-reliability component-action economic environment."""

    def _bottleneck_component(self, r_dict=None) -> str:
        r_dict = r_dict if r_dict is not None else self._all_R()
        return str(min(r_dict, key=lambda k: float(r_dict[k])))

    def _build_info(self, *args, **kwargs):
        info = _BottleneckComponentActionBaseEnv._build_info(self, *args, **kwargs)

        r_now = self._all_R()
        bottleneck = self._bottleneck_component(r_now)

        info["v49_bottleneck_component_action_economic"] = 1
        info["reliability_definition"] = "bottleneck_min_component"
        info["R_t_definition"] = "R_t=min_i R_i_t"
        info["bottleneck_component_after"] = bottleneck
        info["bottleneck_component"] = bottleneck

        # Explicit component-level reliability diagnostics for figures and
        # reward/debugging analysis.  These are not used as independent system
        # reliability definitions.
        for comp, val in r_now.items():
            key = comp.lower().replace(" ", "_").replace("-", "_")
            info[f"R_component_{key}"] = float(val)

        # Keep lifecycle penalties neutral.  Counts are logged but not imposed.
        info["dense_budget_penalty_CNY"] = 0.0
        info["terminal_constraint_penalty_CNY"] = 0.0
        info["lifecycle_constraint_penalty_CNY"] = 0.0
        return info




# =============================================================================
# v50 Applied-Energy-inspired RL-OppOM override:
# operation de-rating + component-level opportunistic maintenance
# =============================================================================
#
# This override upgrades the maintenance-only v49 environment to an
# operation-maintenance environment.  It follows the key idea used in
# Applied-Energy-type OppOM studies: de-rating is an operation-control action
# that trades short-term generation loss for slower degradation and lower
# load-driven risk, while component-level opportunistic maintenance remains
# physically constrained by reliability, weather and opportunity-window rules.
#
# Important design choice:
#   - No artificial target such as minor<=22 or major<=3 is imposed.
#   - The agent learns from generation revenue, de-rating revenue loss,
#     maintenance cost, bottleneck reliability risk and corrective cost.
#
# Joint action:
#   action_id = operation_id * 31 + maintenance_action_id
#
#   operation_id:
#       0 -> normal operation, u=1.0
#       1 -> mild de-rating,   u=0.9
#       2 -> deep de-rating,   u=0.8
#
#   maintenance_action_id:
#       0      -> no planned maintenance
#       1-15   -> minor window + selected component subset
#       16-30  -> major window + selected component subset
#
# Total action space: 3 * 31 = 93.


_RLOppOMBaseEnv = WindTurbineMaintenanceEnv


OPERATION_LEVELS = [1.0, 0.9, 0.8]
OPERATION_LABELS = ["normal", "mild_derating", "deep_derating"]

# Conservative de-rating effect coefficients.  They are dimensionless and
# can be calibrated in sensitivity analysis.  Larger values mean the component
# benefits more from load reduction.  Gearbox and main bearing are assigned
# higher sensitivity because they are load-path components.
DERATING_DEGRADATION_SENSITIVITY = {
    "Generator": 0.45,
    "Gearbox": 0.75,
    "Bearing": 0.85,
    "Pitch": 0.35,
}
DERATING_LOAD_RISK_EXPONENT = {
    "Generator": 1.2,
    "Gearbox": 1.8,
    "Bearing": 2.0,
    "Pitch": 0.8,
}

# Small operational switching cost, used to avoid unrealistic day-to-day
# oscillation between operation levels.  It is intentionally far below
# maintenance/CM costs and therefore cannot dominate the policy.
DERATING_SWITCH_COST_CNY = 5.0e3


class WindTurbineMaintenanceEnv(_RLOppOMBaseEnv):
    """v50 RL-OppOM environment with de-rating and component-level maintenance."""

    def __init__(self, *args, **kwargs):
        self._v50_initializing = True
        self.operation_levels = list(OPERATION_LEVELS)
        self.operation_labels = list(OPERATION_LABELS)
        self.operation_action_n = len(self.operation_levels)
        self.maintenance_action_n = 31

        # Operation state trackers must exist before parent reset calls _get_obs.
        self.previous_operation_level = 1.0
        self.current_operation_level = 1.0
        self.derating_level_history = []
        self.cum_derating_revenue_loss_CNY = 0.0
        self.cum_derating_switch_cost_CNY = 0.0
        self.normal_operation_days = 0
        self.mild_derating_days = 0
        self.deep_derating_days = 0
        self.both_operation_maintenance_days = 0

        super().__init__(*args, **kwargs)
        self._v50_initializing = False

        # Parent v49 has 31 maintenance actions.  v50 joint action space has
        # 3 operation levels times 31 maintenance actions.
        self.action_space_n = self.operation_action_n * self.maintenance_action_n
        self.action_dim = self.action_space_n
        self.operation_action_ids = list(range(self.operation_action_n))
        self.maintenance_action_ids = list(range(self.maintenance_action_n))
        obs = self._get_obs()
        self.observation_dim = int(len(obs))

    # ------------------------------------------------------------------
    # Action encoding / decoding
    # ------------------------------------------------------------------
    def _decode_joint_action(self, action: int) -> Dict[str, Any]:
        try:
            aid = int(action)
        except Exception:
            aid = 0
        if aid < 0 or aid >= self.action_space_n:
            aid = 0

        operation_id = aid // self.maintenance_action_n
        maintenance_action_id = aid % self.maintenance_action_n
        operation_id = int(np.clip(operation_id, 0, self.operation_action_n - 1))
        operation_level = float(self.operation_levels[operation_id])
        operation_label = str(self.operation_labels[operation_id])

        maint_desc = self._decode_component_action(maintenance_action_id)
        return {
            "action_id": int(aid),
            "operation_id": int(operation_id),
            "operation_level": float(operation_level),
            "operation_label": operation_label,
            "maintenance_action_id": int(maintenance_action_id),
            "maintenance_window_type": int(maint_desc.get("window_type", 0)),
            "maintenance_components": list(maint_desc.get("components", [])),
            "maintenance_label": str(maint_desc.get("label", "")),
            "joint_action_label": f"{operation_label}+{maint_desc.get('label', maintenance_action_id)}",
        }

    def _maintenance_mask_31(self) -> np.ndarray:
        mask = np.asarray(_RLOppOMBaseEnv.get_action_mask(self), dtype=np.float32)
        if mask.shape[0] != self.maintenance_action_n:
            out = np.zeros(self.maintenance_action_n, dtype=np.float32)
            n = min(len(mask), self.maintenance_action_n)
            out[:n] = mask[:n]
            mask = out
        if mask.sum() <= 0:
            mask[:] = 0.0
            mask[0] = 1.0
        return (mask > 0.5).astype(np.float32)

    def get_action_mask(self):
        if getattr(self, "_v50_initializing", False):
            return _RLOppOMBaseEnv.get_action_mask(self)

        if self.done or self.current_day >= self.horizon_days:
            mask = np.zeros(self.action_space_n, dtype=np.float32)
            mask[0] = 1.0
            return mask

        maint_mask = self._maintenance_mask_31()
        joint_mask = np.zeros(self.action_space_n, dtype=np.float32)

        for op_id in range(self.operation_action_n):
            start = op_id * self.maintenance_action_n
            joint_mask[start:start + self.maintenance_action_n] = maint_mask

        # During downtime, operation level has no physical effect.  Keep only
        # normal-operation continue valid to avoid redundant operation choices.
        if self.downtime_remaining > 0:
            joint_mask[:] = 0.0
            joint_mask[0] = 1.0

        if joint_mask.sum() <= 0:
            joint_mask[0] = 1.0
        return joint_mask

    def get_valid_action_mask(self):
        return self.get_action_mask()

    # ------------------------------------------------------------------
    # Observation and operation effects
    # ------------------------------------------------------------------
    def reset(self):
        if getattr(self, "_v50_initializing", False):
            return super().reset()

        self.previous_operation_level = 1.0
        self.current_operation_level = 1.0
        self.derating_level_history = []
        self.cum_derating_revenue_loss_CNY = 0.0
        self.cum_derating_switch_cost_CNY = 0.0
        self.normal_operation_days = 0
        self.mild_derating_days = 0
        self.deep_derating_days = 0
        self.both_operation_maintenance_days = 0
        obs = super().reset()
        self.action_space_n = self.operation_action_n * self.maintenance_action_n
        self.action_dim = self.action_space_n
        obs = self._get_obs()
        self.observation_dim = int(len(obs))
        return obs

    def _get_obs(self):
        if getattr(self, "_v50_initializing", False):
            return np.asarray(_RLOppOMBaseEnv._get_obs(self), dtype=np.float32)

        base_obs = np.asarray(_RLOppOMBaseEnv._get_obs(self), dtype=np.float32)

        prev_u = float(getattr(self, "previous_operation_level", 1.0))
        current_u = float(getattr(self, "current_operation_level", 1.0))
        hist = list(getattr(self, "derating_level_history", []))
        recent_mean_u = float(np.mean(hist[-30:])) if hist else 1.0
        recent_derating_ratio = float(1.0 - recent_mean_u)

        row = self._get_row()
        wind = float(row.get("wind_speed_mps", row.get("wind_speed", 0.0)))
        load_idx = float(row.get("load_index", 0.0))
        high_load_flag = 1.0 if (wind >= 12.0 or load_idx >= 0.70) else 0.0

        max_daily_revenue = max(
            RATED_POWER_KW * 24.0 * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE,
            R_EPS,
        )
        cum_derating_loss_norm = float(
            np.clip(getattr(self, "cum_derating_revenue_loss_CNY", 0.0) / (max_daily_revenue * max(self.horizon_days, 1)), 0.0, 1.0)
        )

        op_obs = np.asarray([
            current_u,
            prev_u,
            recent_derating_ratio,
            cum_derating_loss_norm,
            high_load_flag,
        ], dtype=np.float32)
        return np.concatenate([base_obs, op_obs]).astype(np.float32)

    def _component_derating_factor(self, comp: str, operation_level: float, in_downtime_today: bool) -> float:
        # De-rating only affects operating periods.  It has no extra physical
        # meaning during maintenance/fault downtime where the turbine is stopped.
        if in_downtime_today:
            return 1.0
        u = float(np.clip(operation_level, 0.0, 1.0))
        sens = float(DERATING_DEGRADATION_SENSITIVITY.get(comp, 0.50))
        return float(np.clip(1.0 - sens * (1.0 - u), 0.50, 1.0))

    def _effective_load_index(self, load_index: float, comp: str, operation_level: float, in_downtime_today: bool) -> float:
        if in_downtime_today:
            return float(load_index)
        u = float(np.clip(operation_level, 0.0, 1.0))
        exp = float(DERATING_LOAD_RISK_EXPONENT.get(comp, 1.0))
        return float(load_index) * (u ** exp)

    def _apply_daily_degradation(self, load_index: float, in_downtime_today: bool, operation_level: float = 1.0) -> None:
        for c in self.components:
            p = self.component_params[c]
            r_before = self._component_R(c)
            nonlinear = degradation_acceleration_from_R(r_before)
            eff_load = self._effective_load_index(load_index, c, operation_level, in_downtime_today)
            load_acc = 1.0 + float(p.get("load_sensitivity", 0.0)) * float(eff_load)
            base_rate = float(p.get("base_age_rate", 1.0))
            downtime_factor = 0.15 if in_downtime_today else 1.0
            derating_factor = self._component_derating_factor(c, operation_level, in_downtime_today)

            delta_age = (
                DEGRADATION_INCREMENT_SCALE
                * base_rate
                * nonlinear
                * load_acc
                * downtime_factor
                * derating_factor
            )

            if r_before > R_MINOR_THRESHOLD:
                irr_share = 0.32
            elif r_before > R_HEALTH_PENALTY_THRESHOLD:
                irr_share = 0.38
            else:
                irr_share = 0.45
            self.age_irr[c] += delta_age * irr_share
            self.age_rep[c] += delta_age * (1.0 - irr_share)

    # ------------------------------------------------------------------
    # Step with joint operation-maintenance action
    # ------------------------------------------------------------------
    def step(self, action: int):
        if self.done or self.current_day >= self.horizon_days:
            return self._get_obs(), 0.0, True, self._build_info(
                attempted_action=0, executed_action=0, rejected_reason="already_done",
                generation_revenue=0.0, planned_maintenance_cost=0.0,
                minor_repair_cost=0.0, planned_replacement_cost=0.0,
                forced_replacement_cost=0.0, failure_penalty=0.0,
                health_penalty=0.0, invalid_action_penalty=0.0,
                reward_raw=0.0, reward_scaled=0.0, selected_minor=[], selected_major=[],
                corrective_components=[], base_energy_kwh=0.0, actual_energy_kwh=0.0,
                available_energy_kwh=0.0, in_downtime_today=False, fault_outage_today=False,
                r_before_action=self._all_R(), r_after_action=self._all_R(), r_before_corrective=self._all_R(),
                operation_id=0, operation_level=1.0, operation_label="normal",
                maintenance_action_id=0, action_window_type=0, action_component_subset=[],
                derating_revenue_loss_CNY=0.0, derating_switch_cost_CNY=0.0,
            )

        joint = self._decode_joint_action(action)
        attempted_action = int(joint["action_id"])
        operation_id = int(joint["operation_id"])
        operation_level = float(joint["operation_level"])
        operation_label = str(joint["operation_label"])
        maintenance_action_id = int(joint["maintenance_action_id"])
        action_window_type = int(joint["maintenance_window_type"])
        action_subset = list(joint["maintenance_components"])

        row = self._get_row()
        weather = self._weather_feasibility(row)
        base_energy_kwh = float(row.get("base_energy_kWh", 0.0))
        load_index = float(row.get("load_index", 0.0))
        potential_revenue_before = self._potential_revenue_from_row(row)
        low_revenue_flag = bool(potential_revenue_before <= self._low_revenue_threshold_cache)

        r_before_action = self._all_R()
        trigger_minor_before = self._minor_trigger_candidates(r_before_action)
        opportunity_minor_before = self._minor_opportunity_candidates(r_before_action, low_revenue=low_revenue_flag)
        minor_candidates_before = list(dict.fromkeys(trigger_minor_before + opportunity_minor_before))
        major_candidates_before = self._replacement_candidates(r_before_action)
        internal_opportunity_minor_before = [
            c for c in self._internal_opportunity_minor_candidates(r_before_action)
            if c not in major_candidates_before
        ]

        executed_action = 0
        rejected_reason = "none"
        selected_minor: List[str] = []
        selected_major: List[str] = []
        selected_internal_opportunity_minor: List[str] = []
        corrective_components: List[str] = []
        planned_maintenance_cost = 0.0
        minor_repair_cost = 0.0
        planned_replacement_cost = 0.0
        forced_replacement_cost = 0.0
        failure_penalty = 0.0
        invalid_action_penalty = 0.0

        valid_mask = self.get_action_mask()
        invalid_action = attempted_action >= len(valid_mask) or valid_mask[attempted_action] <= 0.5
        already_in_downtime = self.downtime_remaining > 0

        if already_in_downtime and action_window_type > 0:
            invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
            rejected_reason = "in_downtime"
        elif invalid_action and action_window_type > 0:
            invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
            rejected_reason = "joint_action_mask_infeasible"
        elif action_window_type == 1:
            feasible = set(minor_candidates_before)
            selected_minor_pre = [c for c in action_subset if c in feasible]
            if not weather["minor"]:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "minor_weather_infeasible"
            elif not selected_minor_pre or set(action_subset) - feasible:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "selected_minor_subset_infeasible"
            else:
                planned_maintenance_cost, minor_repair_cost, selected_minor = self._execute_minor_repair(selected_minor_pre)
                executed_action = 1 if selected_minor else 0
        elif action_window_type == 2:
            major_feasible = set(major_candidates_before)
            internal_feasible = set(internal_opportunity_minor_before)
            union_feasible = major_feasible | internal_feasible
            selected_major_pre = [c for c in action_subset if c in major_feasible]
            selected_internal_pre = [c for c in action_subset if c in internal_feasible and c not in selected_major_pre]
            if not weather["major"]:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "major_weather_infeasible"
            elif not selected_major_pre:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "major_action_without_major_component"
            elif set(action_subset) - union_feasible:
                invalid_action_penalty = INVALID_ACTION_PENALTY_CNY
                rejected_reason = "selected_major_subset_infeasible"
            else:
                (
                    planned_maintenance_cost,
                    planned_replacement_cost,
                    minor_repair_cost,
                    _combined_fixed_cost,
                    selected_major,
                    selected_internal_opportunity_minor,
                ) = self._execute_major_window_with_internal_opportunity(selected_major_pre, selected_internal_pre)
                selected_minor = list(selected_internal_opportunity_minor)
                executed_action = 2 if selected_major else 0

        if invalid_action_penalty > 0.0:
            self.cum_invalid_action_penalty_CNY += invalid_action_penalty

        r_after_action = self._all_R()
        in_downtime_today = bool(already_in_downtime or (executed_action > 0 and self.downtime_remaining > 0))

        # Operation control is effective only while the turbine is operating.
        operation_level_effective = 1.0 if in_downtime_today else operation_level
        self._apply_daily_degradation(
            load_index=load_index,
            in_downtime_today=in_downtime_today,
            operation_level=operation_level_effective,
        )

        r_before_corrective = self._all_R()
        forced_replacement_cost, failure_penalty, corrective_components = self._execute_forced_replacement_if_failed()
        fault_outage_today = len(corrective_components) > 0
        if fault_outage_today:
            in_downtime_today = True
            operation_level_effective = 1.0

        r_after = self._all_R()
        r_t_after = self._turbine_R(r_after)

        # Energy/revenue accounting.  Opportunity score is based on the
        # potential no-derating revenue already computed before the action,
        # preventing the agent from manufacturing opportunity windows by
        # de-rating.
        if in_downtime_today:
            available_energy_kwh = 0.0
            derated_available_energy_kwh = 0.0
            derating_energy_loss_kwh = 0.0
        else:
            available_energy_kwh = base_energy_kwh
            derated_available_energy_kwh = base_energy_kwh * operation_level
            derating_energy_loss_kwh = max(0.0, available_energy_kwh - derated_available_energy_kwh)

        health_factor = self._health_power_factor(r_t_after)
        actual_energy_kwh = derated_available_energy_kwh * health_factor

        base_revenue = base_energy_kwh * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE
        available_revenue_no_derating = available_energy_kwh * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE
        available_revenue = derated_available_energy_kwh * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE
        generation_revenue = actual_energy_kwh * ELECTRICITY_PRICE_CNY_PER_KWH * POWER_REVENUE_SCALE
        downtime_revenue_loss = max(0.0, base_revenue - available_revenue_no_derating)
        derating_revenue_loss = max(0.0, available_revenue_no_derating - available_revenue)
        health_revenue_loss = max(0.0, available_revenue - generation_revenue)

        # Small switching cost to avoid unrealistic oscillatory operation.
        derating_switch_cost = DERATING_SWITCH_COST_CNY * abs(operation_level - float(getattr(self, "previous_operation_level", 1.0)))

        health_penalty = turbine_health_penalty_from_R_t(r_t_after)
        maintenance_cost = planned_maintenance_cost + forced_replacement_cost + failure_penalty
        reward_raw = (
            REWARD_W_REVENUE * generation_revenue
            - REWARD_W_MAINTENANCE * maintenance_cost
            - REWARD_W_HEALTH * health_penalty
            - invalid_action_penalty
            - derating_switch_cost
        )
        reward_scaled = reward_raw * REWARD_SCALE

        # Cumulative accounting.
        self.cum_base_revenue_CNY += base_revenue
        self.cum_available_revenue_CNY += available_revenue
        self.cum_generation_revenue_CNY += generation_revenue
        self.cum_downtime_revenue_loss_CNY += downtime_revenue_loss
        self.cum_health_revenue_loss_CNY += health_revenue_loss
        self.cum_derating_revenue_loss_CNY += derating_revenue_loss
        self.cum_derating_switch_cost_CNY += derating_switch_cost
        self.cum_health_penalty_CNY += health_penalty
        self.cum_training_reward_raw_CNY += reward_raw
        self.cum_scaled_reward += reward_scaled

        if in_downtime_today:
            self.downtime_days += 1
        else:
            if operation_id == 0:
                self.normal_operation_days += 1
            elif operation_id == 1:
                self.mild_derating_days += 1
            elif operation_id == 2:
                self.deep_derating_days += 1

        if executed_action > 0 and operation_id > 0:
            self.both_operation_maintenance_days += 1

        if selected_minor and executed_action == 1:
            ext_selected = [c for c in selected_minor if c in opportunity_minor_before]
            if ext_selected:
                self.total_opportunity_minor_components += len(ext_selected)
                self.total_external_opportunity_minor_components += len(ext_selected)
                self.external_opportunity_window_count += 1

        if self.downtime_remaining > 0:
            self.downtime_remaining = max(0, self.downtime_remaining - 1)
            if self.downtime_remaining == 0:
                self.downtime_type = ""

        # Update operation state after accounting.
        self.previous_operation_level = operation_level
        self.current_operation_level = operation_level
        self.derating_level_history.append(float(operation_level))

        self.current_day += 1
        self.current_step += 1
        if self.current_day >= self.horizon_days:
            self.done = True

        info = self._build_info(
            attempted_action=attempted_action,
            executed_action=executed_action,
            rejected_reason=rejected_reason,
            generation_revenue=generation_revenue,
            planned_maintenance_cost=planned_maintenance_cost,
            minor_repair_cost=minor_repair_cost,
            planned_replacement_cost=planned_replacement_cost,
            forced_replacement_cost=forced_replacement_cost,
            failure_penalty=failure_penalty,
            health_penalty=health_penalty,
            invalid_action_penalty=invalid_action_penalty,
            reward_raw=reward_raw,
            reward_scaled=reward_scaled,
            selected_minor=selected_minor,
            selected_major=selected_major,
            selected_internal_opportunity_minor=selected_internal_opportunity_minor,
            corrective_components=corrective_components,
            trigger_minor_before=trigger_minor_before,
            opportunity_minor_before=opportunity_minor_before,
            internal_opportunity_minor_before=internal_opportunity_minor_before,
            major_candidates_before=major_candidates_before,
            external_opportunity_score=self._external_opportunity_score(row),
            potential_revenue_before=potential_revenue_before,
            low_revenue_flag=low_revenue_flag,
            weather=weather,
            base_energy_kwh=base_energy_kwh,
            actual_energy_kwh=actual_energy_kwh,
            available_energy_kwh=derated_available_energy_kwh,
            in_downtime_today=in_downtime_today,
            fault_outage_today=fault_outage_today,
            r_before_action=r_before_action,
            r_after_action=r_after_action,
            r_before_corrective=r_before_corrective,
            operation_id=operation_id,
            operation_level=operation_level,
            operation_level_effective=operation_level_effective,
            operation_label=operation_label,
            maintenance_action_id=maintenance_action_id,
            action_window_type=action_window_type,
            action_component_subset=action_subset,
            action_label=str(joint.get("joint_action_label", "")),
            derating_energy_loss_kWh=derating_energy_loss_kwh,
            derating_revenue_loss_CNY=derating_revenue_loss,
            derating_switch_cost_CNY=derating_switch_cost,
        )
        return self._get_obs(), float(reward_scaled), bool(self.done), info

    def _build_info(self, *args, **kwargs):
        info = _RLOppOMBaseEnv._build_info(self, *args, **kwargs)

        info["v50_RL_OppOM_derating_component_action"] = 1
        info["operation_maintenance_framework"] = "RL-OppOM"
        info["operation_action_n"] = int(self.operation_action_n)
        info["maintenance_action_n"] = int(self.maintenance_action_n)
        info["action_space_n"] = int(self.action_space_n)
        info["action_dim"] = int(self.action_space_n)

        operation_id = int(kwargs.get("operation_id", 0))
        operation_level = float(kwargs.get("operation_level", 1.0))
        operation_level_effective = float(kwargs.get("operation_level_effective", operation_level))
        info["operation_id"] = int(operation_id)
        info["operation_level"] = float(operation_level)
        info["operation_level_effective"] = float(operation_level_effective)
        info["operation_label"] = str(kwargs.get("operation_label", "normal"))
        info["maintenance_action_id"] = int(kwargs.get("maintenance_action_id", 0))
        info["is_derating_action"] = int(operation_id > 0)
        info["is_mild_derating_action"] = int(operation_id == 1)
        info["is_deep_derating_action"] = int(operation_id == 2)
        info["is_joint_operation_maintenance_action"] = int(operation_id > 0 and int(kwargs.get("action_window_type", 0)) > 0)

        info["derating_energy_loss_kWh"] = float(kwargs.get("derating_energy_loss_kWh", 0.0))
        info["derating_revenue_loss_CNY"] = float(kwargs.get("derating_revenue_loss_CNY", 0.0))
        info["derating_switch_cost_CNY"] = float(kwargs.get("derating_switch_cost_CNY", 0.0))
        info["cum_derating_revenue_loss_CNY"] = float(getattr(self, "cum_derating_revenue_loss_CNY", 0.0))
        info["cum_derating_switch_cost_CNY"] = float(getattr(self, "cum_derating_switch_cost_CNY", 0.0))
        info["normal_operation_days"] = int(getattr(self, "normal_operation_days", 0))
        info["mild_derating_days"] = int(getattr(self, "mild_derating_days", 0))
        info["deep_derating_days"] = int(getattr(self, "deep_derating_days", 0))
        info["both_operation_maintenance_days"] = int(getattr(self, "both_operation_maintenance_days", 0))

        # ------------------------------------------------------------------
        # v57 mutually exclusive energy/revenue loss accounting.
        # The parent _build_info() receives the derated available energy from
        # the joint operation-maintenance step.  If left unchanged, de-rating
        # can be counted again as downtime loss through base-available.
        # Here we enforce the accounting identity:
        #   total loss = downtime loss + derating loss + health loss
        # and de-rating days no longer create downtime loss.
        # ------------------------------------------------------------------
        base_e = float(info.get("base_energy_kWh", 0.0))
        actual_e = float(info.get("actual_energy_kWh", 0.0))
        total_e_loss = max(0.0, base_e - actual_e)
        is_down = bool(info.get("in_downtime_today", 0)) or bool(info.get("fault_outage_today", 0))

        if is_down:
            downtime_e_loss = total_e_loss
            derating_e_loss = 0.0
            health_e_loss = 0.0
            available_no_derating_e = 0.0
            derated_available_e = 0.0
        else:
            downtime_e_loss = 0.0
            derating_e_loss = max(0.0, float(kwargs.get("derating_energy_loss_kWh", info.get("derating_energy_loss_kWh", 0.0))))
            derating_e_loss = min(derating_e_loss, total_e_loss)
            health_e_loss = max(0.0, total_e_loss - derating_e_loss)
            available_no_derating_e = base_e
            derated_available_e = max(0.0, base_e - derating_e_loss)

        info["available_energy_kWh"] = float(available_no_derating_e)
        info["derated_available_energy_kWh"] = float(derated_available_e)
        info["total_energy_loss_kWh"] = float(total_e_loss)
        info["downtime_energy_loss_kWh"] = float(downtime_e_loss)
        info["derating_energy_loss_kWh"] = float(derating_e_loss)
        info["health_energy_loss_kWh"] = float(health_e_loss)

        base_rev_v57 = float(info.get("base_revenue_CNY", 0.0))
        actual_rev_v57 = float(info.get("actual_revenue_CNY", info.get("generation_revenue_CNY", 0.0)))
        total_rev_loss_v57 = max(0.0, base_rev_v57 - actual_rev_v57)
        if is_down:
            downtime_rev_loss_v57 = total_rev_loss_v57
            derating_rev_loss_v57 = 0.0
            health_rev_loss_v57 = 0.0
            available_rev_no_derating_v57 = 0.0
            derated_available_rev_v57 = 0.0
        else:
            downtime_rev_loss_v57 = 0.0
            derating_rev_loss_v57 = max(0.0, float(kwargs.get("derating_revenue_loss_CNY", info.get("derating_revenue_loss_CNY", 0.0))))
            derating_rev_loss_v57 = min(derating_rev_loss_v57, total_rev_loss_v57)
            health_rev_loss_v57 = max(0.0, total_rev_loss_v57 - derating_rev_loss_v57)
            available_rev_no_derating_v57 = base_rev_v57
            derated_available_rev_v57 = max(0.0, base_rev_v57 - derating_rev_loss_v57)

        info["available_revenue_CNY"] = float(available_rev_no_derating_v57)
        info["derated_available_revenue_CNY"] = float(derated_available_rev_v57)
        info["total_revenue_loss_CNY"] = float(total_rev_loss_v57)
        info["downtime_revenue_loss_CNY"] = float(downtime_rev_loss_v57)
        info["derating_revenue_loss_CNY"] = float(derating_rev_loss_v57)
        info["health_revenue_loss_CNY"] = float(health_rev_loss_v57)
        info["energy_loss_accounting_model"] = "v57_mutually_exclusive_total_equals_downtime_plus_derating_plus_health"

        info["derating_degradation_model"] = "delta_age=delta_age_0*(1-sigma_i*(1-u_t))"
        info["derating_revenue_model"] = "E_op=u_t*E_no_derating outside downtime"
        info["opportunity_window_based_on_no_derating_revenue"] = 1
        return info

    def get_summary(self) -> Dict[str, Any]:
        summary = super().get_summary()
        summary.update({
            "Operation_framework": "RL-OppOM",
            "Normal_operation_days": int(getattr(self, "normal_operation_days", 0)),
            "Mild_derating_days": int(getattr(self, "mild_derating_days", 0)),
            "Deep_derating_days": int(getattr(self, "deep_derating_days", 0)),
            "Both_operation_maintenance_days": int(getattr(self, "both_operation_maintenance_days", 0)),
            "Cumulative_derating_revenue_loss_CNY": float(getattr(self, "cum_derating_revenue_loss_CNY", 0.0)),
            "Cumulative_derating_switch_cost_CNY": float(getattr(self, "cum_derating_switch_cost_CNY", 0.0)),
        })
        return summary


# =========================================================
# 11. v51 pending-maintenance OppOM extension
# =========================================================
# v50 already exposes same-day operation-maintenance joint actions.  However,
# when a maintenance action is executed, the turbine is stopped and de-rating
# has no additional same-day physical effect.  v51 therefore adds a lightweight
# cross-day coupling state: protective de-rating in a warning/severe state can
# activate a pending planned-maintenance intention, and a later PM action can
# resolve it.  This preserves the 93-action interface while making the learned
# policy closer to the Applied-Energy-style OppOM logic:
#     warning/severe risk -> protective de-rating -> wait for feasible/low-revenue window -> PM.

_RLOppOMV50BaseEnv = WindTurbineMaintenanceEnv

PENDING_MAINTENANCE_MAX_DAYS = 45
PENDING_MAINTENANCE_WARNING_MIN_R = R_RISK_THRESHOLD
PENDING_MAINTENANCE_ACTIVATE_R = R_MINOR_THRESHOLD
SEVERE_CONTINUE_MAJOR_AVAILABLE_PENALTY_CNY = 0.0  # diagnostic only in v52 self-learning setting
SEVERE_CONTINUE_PM_AVAILABLE_PENALTY_CNY = 0.0  # diagnostic only in v52 self-learning setting
PENDING_EXPIRE_PENALTY_CNY = 0.0  # diagnostic only in v52 self-learning setting


class WindTurbineMaintenanceEnv(_RLOppOMV50BaseEnv):
    """v52 RL-OppOM environment with cross-day pending-maintenance state logging.

    What is changed relative to v50/v51
    -------------------------------
    1) Keep the original 93-dimensional joint action space unchanged.
    2) Add pending-maintenance state variables to the observation.
    3) Treat de-rating-only in warning/severe states as a protective waiting
       action that can activate a pending maintenance intention.
    4) Log whether a later planned maintenance action resolves that pending
       intention, giving a measurable cross-day OppOM coupling indicator.
    5) Add explicit severe-continue diagnostic fields when PM is physically
       available but no planned maintenance is executed.
    6) Do not add manual outcome-count penalties or lifecycle targets. CM is
       penalized through corrective maintenance cost and reliability/economic utility.

    The environment still does not hard-mask continue in severe states. Severe
    operation remains physically feasible; the risk is exposed through state,
    reliability dynamics, economic loss and logged diagnostics, not through
    manually imposed DR/PM/CM count targets.
    """

    def __init__(self, *args, **kwargs):
        self._v51_initializing = True
        self._reset_pending_trackers()
        super().__init__(*args, **kwargs)
        self._v51_initializing = False
        self._reset_pending_trackers()
        obs = self._get_obs()
        self.observation_dim = int(len(obs))

    # ------------------------------------------------------------------
    # Pending-maintenance state helpers
    # ------------------------------------------------------------------
    def _reset_pending_trackers(self) -> None:
        self.pending_maintenance_flag = 0
        self.pending_maintenance_age_days = 0
        self.pending_maintenance_trigger_day = -1
        self.pending_maintenance_start_R = 1.0
        self.pending_maintenance_target_type = "none"   # none/minor/major
        self.pending_maintenance_target_component = ""
        self.pending_maintenance_activation_count = 0
        self.pending_maintenance_pm_resolution_count = 0
        self.pending_maintenance_expired_count = 0
        self.pending_maintenance_cm_failure_count = 0
        self.cross_day_oppom_coupling_count = 0
        self.severe_continue_with_pm_available_count = 0
        self.severe_continue_with_major_available_count = 0
        self.cum_severe_continue_penalty_CNY = 0.0
        self.cum_pending_expire_penalty_CNY = 0.0

    def _bottleneck_component_from_R(self, r_dict: Optional[Dict[str, float]] = None) -> str:
        r_dict = r_dict if r_dict is not None else self._all_R()
        if not r_dict:
            return ""
        return str(min(r_dict.keys(), key=lambda c: float(r_dict[c])))

    def _pending_target_type_from_R(self, r_value: float) -> str:
        r = float(r_value)
        if R_FAILURE_THRESHOLD < r <= R_RISK_THRESHOLD:
            return "major"
        if R_RISK_THRESHOLD < r <= R_MINOR_THRESHOLD:
            return "minor"
        return "none"

    def _clear_pending_maintenance(self) -> None:
        self.pending_maintenance_flag = 0
        self.pending_maintenance_age_days = 0
        self.pending_maintenance_trigger_day = -1
        self.pending_maintenance_start_R = 1.0
        self.pending_maintenance_target_type = "none"
        self.pending_maintenance_target_component = ""

    def reset(self):
        # Set these before parent reset because parent reset calls _get_obs().
        self._reset_pending_trackers()
        obs = super().reset()
        self._reset_pending_trackers()
        obs = self._get_obs()
        self.observation_dim = int(len(obs))
        return obs

    def _get_obs(self):
        base_obs = np.asarray(_RLOppOMV50BaseEnv._get_obs(self), dtype=np.float32)

        flag = float(getattr(self, "pending_maintenance_flag", 0))
        age = float(getattr(self, "pending_maintenance_age_days", 0))
        max_age = max(float(PENDING_MAINTENANCE_MAX_DAYS), 1.0)
        age_norm = float(np.clip(age / max_age, 0.0, 1.0))

        target_type = str(getattr(self, "pending_maintenance_target_type", "none"))
        if target_type == "minor":
            target_type_norm = 0.5
        elif target_type == "major":
            target_type_norm = 1.0
        else:
            target_type_norm = 0.0

        r_dict = self._all_R() if hasattr(self, "components") else {}
        r_t = self._turbine_R(r_dict) if r_dict else 1.0
        current_severe = 1.0 if (R_FAILURE_THRESHOLD < r_t <= R_RISK_THRESHOLD) else 0.0
        current_warning = 1.0 if (R_RISK_THRESHOLD < r_t <= R_MINOR_THRESHOLD) else 0.0

        bottleneck = self._bottleneck_component_from_R(r_dict) if r_dict else ""
        pending_comp = str(getattr(self, "pending_maintenance_target_component", ""))
        target_is_bottleneck = 1.0 if (flag > 0.5 and pending_comp and pending_comp == bottleneck) else 0.0

        pending_obs = np.asarray([
            flag,
            age_norm,
            target_type_norm,
            current_warning,
            current_severe,
            target_is_bottleneck,
        ], dtype=np.float32)
        return np.concatenate([base_obs, pending_obs]).astype(np.float32)

    # ------------------------------------------------------------------
    # Step wrapper: preserve v50 dynamics, then add cross-day OppOM state.
    # ------------------------------------------------------------------
    def step(self, action: int):
        day_before = int(getattr(self, "current_day", 0))
        r_before_action = self._all_R()
        r_t_before = self._turbine_R(r_before_action)
        bottleneck_before = self._bottleneck_component_from_R(r_before_action)

        joint = self._decode_joint_action(action)
        operation_id_before = int(joint.get("operation_id", 0))
        maintenance_action_id_before = int(joint.get("maintenance_action_id", 0))
        action_window_type_before = int(joint.get("maintenance_window_type", 0))
        has_derating_intent = operation_id_before > 0

        maint_mask = self._maintenance_mask_31()
        minor_available_before = bool(np.sum(maint_mask[1:16]) > 0.5)
        major_available_before = bool(np.sum(maint_mask[16:31]) > 0.5)
        pm_available_before = bool(minor_available_before or major_available_before)

        warning_before = bool(R_RISK_THRESHOLD < r_t_before <= R_MINOR_THRESHOLD)
        severe_before = bool(R_FAILURE_THRESHOLD < r_t_before <= R_RISK_THRESHOLD)
        failed_before = bool(r_t_before <= R_FAILURE_THRESHOLD)

        pending_before = int(getattr(self, "pending_maintenance_flag", 0))
        pending_age_before = int(getattr(self, "pending_maintenance_age_days", 0))
        pending_comp_before = str(getattr(self, "pending_maintenance_target_component", ""))
        pending_type_before = str(getattr(self, "pending_maintenance_target_type", "none"))
        pending_start_R_before = float(getattr(self, "pending_maintenance_start_R", 1.0))

        next_obs, reward, done, info = super().step(action)

        executed_action = int(info.get("executed_action", 0))
        operation_id = int(info.get("operation_id", operation_id_before))
        action_window_type = int(info.get("action_window_type", action_window_type_before))
        corrective_components_text = str(info.get("corrective_components", ""))
        corrective_count = int(info.get("num_corrective_components", 0))
        selected_text = str(info.get("selected_all_components", ""))
        selected_items = [x.strip() for x in selected_text.split(",") if x.strip()]

        has_pm_executed = executed_action > 0
        has_corrective = corrective_count > 0 or bool(corrective_components_text.strip())

        # Severe continue is not physically invalid, but it is a key diagnostic
        # for the RL reward and paper analysis: the agent had a feasible PM
        # window but chose no planned maintenance in the high-risk zone.
        severe_continue_with_major = bool(severe_before and major_available_before and not has_pm_executed and not failed_before)
        severe_continue_with_pm = bool(severe_before and pm_available_before and not has_pm_executed and not failed_before)
        severe_continue_penalty = 0.0
        if severe_continue_with_major:
            gap = max(0.0, R_RISK_THRESHOLD - r_t_before) / max(R_RISK_THRESHOLD - R_FAILURE_THRESHOLD, R_EPS)
            severe_continue_penalty = SEVERE_CONTINUE_MAJOR_AVAILABLE_PENALTY_CNY * (0.25 + 0.75 * gap * gap)
            self.severe_continue_with_major_available_count += 1
            self.severe_continue_with_pm_available_count += 1
        elif severe_continue_with_pm:
            gap = max(0.0, R_RISK_THRESHOLD - r_t_before) / max(R_RISK_THRESHOLD - R_FAILURE_THRESHOLD, R_EPS)
            severe_continue_penalty = SEVERE_CONTINUE_PM_AVAILABLE_PENALTY_CNY * (0.25 + 0.75 * gap * gap)
            self.severe_continue_with_pm_available_count += 1
        self.cum_severe_continue_penalty_CNY += float(severe_continue_penalty)

        pending_resolved_by_pm = 0
        pending_resolved_target_match = 0
        pending_failed_to_cm = 0
        pending_expired_today = 0
        pending_activated_today = 0
        cross_day_oppom_coupling_today = 0
        derating_to_pm_lag_days = 0

        # Resolve pending intention only if the later PM actually touches the
        # pending bottleneck component, or if the pending component string is
        # unavailable.  This avoids counting unrelated PM as a successful OppOM
        # coupling event.
        if pending_before:
            target_served = bool((not pending_comp_before) or (pending_comp_before in selected_items))
            if has_pm_executed and target_served:
                pending_resolved_by_pm = 1
                pending_resolved_target_match = 1
                cross_day_oppom_coupling_today = 1 if pending_age_before >= 1 else 0
                derating_to_pm_lag_days = int(max(0, pending_age_before))
                self.pending_maintenance_pm_resolution_count += 1
                self.cross_day_oppom_coupling_count += int(cross_day_oppom_coupling_today)
                self._clear_pending_maintenance()
            elif has_corrective:
                pending_failed_to_cm = 1
                self.pending_maintenance_cm_failure_count += 1
                self._clear_pending_maintenance()
            else:
                self.pending_maintenance_age_days = int(pending_age_before + 1)
                if self.pending_maintenance_age_days > PENDING_MAINTENANCE_MAX_DAYS:
                    pending_expired_today = 1
                    self.pending_maintenance_expired_count += 1
                    self.cum_pending_expire_penalty_CNY += PENDING_EXPIRE_PENALTY_CNY
                    self._clear_pending_maintenance()

        # Activate a new pending maintenance intention when protective DR is
        # used in warning/severe health states without executing PM that day.
        # This records the intended cross-day coupling; it does not force a
        # future PM and therefore preserves RL autonomy.
        if not int(getattr(self, "pending_maintenance_flag", 0)):
            can_activate = bool(
                has_derating_intent
                and not has_pm_executed
                and not has_corrective
                and not failed_before
                and (warning_before or severe_before)
            )
            if can_activate:
                self.pending_maintenance_flag = 1
                self.pending_maintenance_age_days = 0
                self.pending_maintenance_trigger_day = day_before
                self.pending_maintenance_start_R = float(r_t_before)
                self.pending_maintenance_target_component = str(bottleneck_before)
                self.pending_maintenance_target_type = self._pending_target_type_from_R(r_t_before)
                self.pending_maintenance_activation_count += 1
                pending_activated_today = 1

        pending_after = int(getattr(self, "pending_maintenance_flag", 0))
        pending_age_after = int(getattr(self, "pending_maintenance_age_days", 0))
        pending_type_after = str(getattr(self, "pending_maintenance_target_type", "none"))
        pending_comp_after = str(getattr(self, "pending_maintenance_target_component", ""))

        extra_env_penalty = float(severe_continue_penalty)
        if pending_expired_today:
            extra_env_penalty += float(PENDING_EXPIRE_PENALTY_CNY)

        # The PPO script currently recomputes its own learning reward from info.
        # Still, the environment reward is adjusted for compatibility with any
        # direct-env-reward training scripts.
        if extra_env_penalty > 0.0:
            reward = float(reward) - float(extra_env_penalty) * REWARD_SCALE
            info["reward_CNY"] = float(info.get("reward_CNY", info.get("training_reward_raw_CNY", 0.0))) - float(extra_env_penalty)
            info["training_reward_raw_CNY"] = float(info.get("training_reward_raw_CNY", 0.0)) - float(extra_env_penalty)
            info["reward_scaled"] = float(info.get("reward_scaled", reward)) - float(extra_env_penalty) * REWARD_SCALE

        info.update({
            "v52_pending_maintenance_oppom_env": 1,
            "v51_pending_maintenance_oppom_env": 1,
            "pending_maintenance_flag_before": int(pending_before),
            "pending_maintenance_flag_after": int(pending_after),
            "pending_maintenance_age_days_before": int(pending_age_before),
            "pending_maintenance_age_days_after": int(pending_age_after),
            "pending_maintenance_target_component_before": str(pending_comp_before),
            "pending_maintenance_target_component_after": str(pending_comp_after),
            "pending_maintenance_target_type_before": str(pending_type_before),
            "pending_maintenance_target_type_after": str(pending_type_after),
            "pending_maintenance_start_R_before": float(pending_start_R_before),
            "pending_maintenance_start_R_after": float(getattr(self, "pending_maintenance_start_R", 1.0)),
            "pending_maintenance_activated_today": int(pending_activated_today),
            "pending_maintenance_resolved_by_pm_today": int(pending_resolved_by_pm),
            "pending_maintenance_resolved_target_match_today": int(pending_resolved_target_match),
            "pending_maintenance_failed_to_cm_today": int(pending_failed_to_cm),
            "pending_maintenance_expired_today": int(pending_expired_today),
            "cross_day_oppom_coupling_today": int(cross_day_oppom_coupling_today),
            "derating_to_pm_lag_days": int(derating_to_pm_lag_days),
            "pending_maintenance_activation_count": int(self.pending_maintenance_activation_count),
            "pending_maintenance_pm_resolution_count": int(self.pending_maintenance_pm_resolution_count),
            "pending_maintenance_expired_count": int(self.pending_maintenance_expired_count),
            "pending_maintenance_cm_failure_count": int(self.pending_maintenance_cm_failure_count),
            "cross_day_oppom_coupling_count": int(self.cross_day_oppom_coupling_count),
            "severe_continue_with_pm_available": int(severe_continue_with_pm),
            "severe_continue_with_major_available": int(severe_continue_with_major),
            "minor_pm_available_before_action": int(minor_available_before),
            "major_pm_available_before_action": int(major_available_before),
            "pm_available_before_action": int(pm_available_before),
            "severe_state_before_action": int(severe_before),
            "warning_state_before_action": int(warning_before),
            "bottleneck_component_before_action": str(bottleneck_before),
            "severe_continue_penalty_CNY": float(severe_continue_penalty),
            "pending_expire_penalty_CNY": float(PENDING_EXPIRE_PENALTY_CNY if pending_expired_today else 0.0),
            "v51_env_extra_penalty_CNY": float(extra_env_penalty),
            "cum_severe_continue_penalty_CNY": float(self.cum_severe_continue_penalty_CNY),
            "cum_pending_expire_penalty_CNY": float(self.cum_pending_expire_penalty_CNY),
            "failure_event_penalty_setting_CNY": float(FAILURE_EVENT_PENALTY_CNY),
            "pending_maintenance_max_days": int(PENDING_MAINTENANCE_MAX_DAYS),
        })

        # Return observation after pending-state update so the next decision
        # sees the newly activated/resolved waiting state.
        next_obs = self._get_obs()
        return next_obs, float(reward), bool(done), info

    def _build_info(self, *args, **kwargs):
        info = _RLOppOMV50BaseEnv._build_info(self, *args, **kwargs)
        info["v52_pending_maintenance_oppom_env"] = 1
        info["v51_pending_maintenance_oppom_env"] = 1
        info["pending_maintenance_flag_after"] = int(getattr(self, "pending_maintenance_flag", 0))
        info["pending_maintenance_age_days_after"] = int(getattr(self, "pending_maintenance_age_days", 0))
        info["pending_maintenance_target_component_after"] = str(getattr(self, "pending_maintenance_target_component", ""))
        info["pending_maintenance_target_type_after"] = str(getattr(self, "pending_maintenance_target_type", "none"))
        info["pending_maintenance_activation_count"] = int(getattr(self, "pending_maintenance_activation_count", 0))
        info["pending_maintenance_pm_resolution_count"] = int(getattr(self, "pending_maintenance_pm_resolution_count", 0))
        info["pending_maintenance_expired_count"] = int(getattr(self, "pending_maintenance_expired_count", 0))
        info["pending_maintenance_cm_failure_count"] = int(getattr(self, "pending_maintenance_cm_failure_count", 0))
        info["cross_day_oppom_coupling_count"] = int(getattr(self, "cross_day_oppom_coupling_count", 0))
        info["cum_severe_continue_penalty_CNY"] = float(getattr(self, "cum_severe_continue_penalty_CNY", 0.0))
        info["cum_pending_expire_penalty_CNY"] = float(getattr(self, "cum_pending_expire_penalty_CNY", 0.0))
        info["failure_event_penalty_setting_CNY"] = float(FAILURE_EVENT_PENALTY_CNY)
        return info

    def get_summary(self) -> Dict[str, Any]:
        summary = super().get_summary()
        summary.update({
            "Environment_version": "v51_pending_maintenance_oppom",
            "Pending_maintenance_activation_count": int(getattr(self, "pending_maintenance_activation_count", 0)),
            "Pending_maintenance_pm_resolution_count": int(getattr(self, "pending_maintenance_pm_resolution_count", 0)),
            "Pending_maintenance_expired_count": int(getattr(self, "pending_maintenance_expired_count", 0)),
            "Pending_maintenance_cm_failure_count": int(getattr(self, "pending_maintenance_cm_failure_count", 0)),
            "Cross_day_OppOM_coupling_count": int(getattr(self, "cross_day_oppom_coupling_count", 0)),
            "Severe_continue_with_PM_available_count": int(getattr(self, "severe_continue_with_pm_available_count", 0)),
            "Severe_continue_with_major_available_count": int(getattr(self, "severe_continue_with_major_available_count", 0)),
            "Cumulative_severe_continue_penalty_CNY": float(getattr(self, "cum_severe_continue_penalty_CNY", 0.0)),
            "Cumulative_pending_expire_penalty_CNY": float(getattr(self, "cum_pending_expire_penalty_CNY", 0.0)),
            "Failure_event_penalty_setting_CNY": float(FAILURE_EVENT_PENALTY_CNY),
        })
        return summary



# =========================================================
# 8. v53 Mechanism-corrected OppOM environment
# =========================================================
# The previous v52 environment exposed a 93-dimensional OppOM action space and
# pending-maintenance diagnostics, but four mechanisms were still too weak for
# self-learning:
#   (i) corrective maintenance was mostly an event penalty after failure;
#   (ii) planned replacement was only available after R_i <= 0.35;
#   (iii) de-rating reduced degradation almost linearly and too weakly;
#   (iv) pending-maintenance status did not change the economics of a later
#        opportunity window.
#
# v53 keeps the RL autonomy principle: no behavior-count targets are added, and
# continue is not hard-masked by reliability.  Instead, it improves the physical
# and economic transition model so that the agent can learn why earlier planned
# maintenance and protective de-rating may be valuable.


_RLOppOMV52BaseEnv = WindTurbineMaintenanceEnv

# Planned replacement can be scheduled before the severe boundary.  This is not
# a rule forcing replacement; it only makes planned replacement physically
# available in late-warning states so that RL can compare it with continue/minor.
R_PLANNED_REPLACEMENT_CANDIDATE = 0.45
R_URGENT_REPLACEMENT_CANDIDATE = R_RISK_THRESHOLD

# Emergency/corrective maintenance is modelled as more expensive than planned
# replacement because of unplanned logistics, emergency dispatching and loss of
# schedule flexibility.  The event penalty is not a target on failure counts.
FORCED_REPLACEMENT_EMERGENCY_VARIABLE_MULTIPLIER = 1.35
FORCED_REPLACEMENT_EVENT_LOGISTICS_CNY = 250_000.0

# Dense expected failure-risk cost over a short planning look-ahead.  This
# converts sparse failure events into a DBN/POMDP-like daily expected-risk signal.
EXPECTED_FAILURE_LOOKAHEAD_DAYS = 180.0
EXPECTED_FAILURE_RISK_AVERSION = 2.0
EXPECTED_FAILURE_DAILY_COST_CAP_CNY = 900_000.0

# Nonlinear load-damage model for de-rating.  Damage scales approximately with
# operation level to a component-specific exponent, which makes de-rating a
# meaningful physical action instead of only an immediate revenue loss.
DERATING_DAMAGE_EXPONENT_V53 = {
    "Generator": 2.2,
    "Gearbox": 4.0,
    "Bearing": 4.5,
    "Pitch": 2.8,
}

# Pending maintenance now represents a prepared maintenance intention.  If the
# later PM serves the pending bottleneck component, only the fixed window cost
# is discounted; component execution costs are unchanged.
PENDING_PREPARED_WINDOW_FIXED_DISCOUNT = 0.25


class WindTurbineMaintenanceEnv(_RLOppOMV52BaseEnv):
    """v53 mechanism-corrected self-learning RL-OppOM environment.

    Key changes relative to v52
    ---------------------------
    1) Adds a dense hazard-based expected failure-risk cost.  CM is no longer
       represented only by a sparse event at R_i <= R_failure.
    2) Allows planned replacement from R_i <= 0.45, while the high-risk boundary
       R_i <= 0.35 remains the severe/urgent region.
    3) Strengthens the physical effect of de-rating through nonlinear
       load-damage exponents rather than artificial de-rating reward.
    4) Gives pending-maintenance state a real economic meaning: a later PM that
       serves the pending bottleneck component receives a fixed-window cost
       discount, representing planned preparation / opportunity capture.
    5) Keeps all behavior-count targets disabled.  No forced PM count, DR-day
       target, or failure-count target is introduced.
    """

    def __init__(self, *args, **kwargs):
        self.cum_expected_failure_risk_cost_CNY = 0.0
        self.cum_pending_prepared_window_savings_CNY = 0.0
        self.last_expected_failure_risk_cost_CNY = 0.0
        self.last_expected_failure_probability_sum = 0.0
        super().__init__(*args, **kwargs)
        obs = self._get_obs()
        self.observation_dim = int(len(obs))

    def reset(self):
        self.cum_expected_failure_risk_cost_CNY = 0.0
        self.cum_pending_prepared_window_savings_CNY = 0.0
        self.last_expected_failure_risk_cost_CNY = 0.0
        self.last_expected_failure_probability_sum = 0.0
        obs = super().reset()
        obs = self._get_obs()
        self.observation_dim = int(len(obs))
        return obs

    # ------------------------------------------------------------------
    # Planned-replacement candidate logic
    # ------------------------------------------------------------------
    def _replacement_candidates(self, r_dict: Optional[Dict[str, float]] = None) -> List[str]:
        """Planned replacement is feasible in late-warning and severe states.

        R_i <= 0.45: planned replacement candidate;
        R_i <= 0.35: urgent/high-risk replacement candidate.

        The agent is not forced to replace; this only exposes a physically
        meaningful planning action earlier than the corrective boundary.
        """
        r_dict = r_dict if r_dict is not None else self._all_R()
        out = [
            c for c, r in r_dict.items()
            if R_FAILURE_THRESHOLD < float(r) <= R_PLANNED_REPLACEMENT_CANDIDATE
        ]
        out.sort(key=lambda c: r_dict[c])
        return out

    def _urgent_replacement_candidates(self, r_dict: Optional[Dict[str, float]] = None) -> List[str]:
        r_dict = r_dict if r_dict is not None else self._all_R()
        out = [
            c for c, r in r_dict.items()
            if R_FAILURE_THRESHOLD < float(r) <= R_URGENT_REPLACEMENT_CANDIDATE
        ]
        out.sort(key=lambda c: r_dict[c])
        return out

    # ------------------------------------------------------------------
    # Nonlinear de-rating damage model
    # ------------------------------------------------------------------
    def _effective_load_index(self, load_index: float, comp: str, operation_level: float, in_downtime_today: bool) -> float:
        if in_downtime_today:
            return float(load_index)
        u = float(np.clip(operation_level, 0.0, 1.0))
        exp = float(DERATING_LOAD_RISK_EXPONENT.get(comp, 1.0))
        return float(load_index) * (u ** exp)

    def _component_derating_factor(self, comp: str, operation_level: float, in_downtime_today: bool) -> float:
        if in_downtime_today:
            return 1.0
        u = float(np.clip(operation_level, 0.0, 1.0))
        alpha = float(DERATING_DAMAGE_EXPONENT_V53.get(comp, 3.0))
        # u^alpha gives a nonlinear fatigue-damage reduction.  The lower bound
        # avoids unrealistically eliminating degradation under deep de-rating.
        return float(np.clip(u ** alpha, 0.40, 1.0))

    # ------------------------------------------------------------------
    # Cost model refinements
    # ------------------------------------------------------------------
    def _component_variable_cost(self, comp: str, repair_type: str) -> float:
        val = float(super()._component_variable_cost(comp, repair_type))
        if repair_type == "forced":
            val *= float(FORCED_REPLACEMENT_EMERGENCY_VARIABLE_MULTIPLIER)
        return float(val)

    def _pending_prepared_fixed_cost_discount_applicable(self, selected_components: List[str], repair_type: str) -> bool:
        if repair_type not in ("minor", "major"):
            return False
        if not int(getattr(self, "pending_maintenance_flag", 0)):
            return False
        pending_comp = str(getattr(self, "pending_maintenance_target_component", ""))
        if not pending_comp:
            return False
        selected = set([str(c) for c in selected_components])
        return pending_comp in selected

    def _maintenance_window_cost(self, selected_components: List[str], repair_type: str) -> Tuple[float, float, float]:
        selected_components = list(selected_components)
        if not selected_components:
            return 0.0, 0.0, 0.0

        if repair_type == "minor":
            fixed = float(MINOR_WINDOW_FIXED_COST_CNY)
        elif repair_type == "major":
            fixed = float(MAJOR_WINDOW_FIXED_COST_CNY)
        elif repair_type == "forced":
            fixed = float(FORCED_WINDOW_FIXED_COST_CNY)
        else:
            raise ValueError(f"Unknown repair_type: {repair_type}")

        original_fixed = float(fixed)
        if self._pending_prepared_fixed_cost_discount_applicable(selected_components, repair_type):
            fixed = float(fixed * (1.0 - PENDING_PREPARED_WINDOW_FIXED_DISCOUNT))

        variable = sum(self._component_variable_cost(c, repair_type) for c in selected_components)
        savings = float(max(0.0, original_fixed - fixed))
        if savings > 0.0:
            self.cum_pending_prepared_window_savings_CNY += savings
        return float(fixed + variable), float(fixed), float(variable)

    def _execute_forced_replacement_if_failed(self) -> Tuple[float, float, List[str]]:
        failed = self._failed_components(self._all_R())
        if not failed:
            return 0.0, 0.0, []
        for c in failed:
            self._set_component_to_target_R(c, FORCED_REPLACEMENT_TARGET_R, keep_irreversible=False)
        total, fixed, variable = self._maintenance_window_cost(failed, "forced")
        # Emergency event disutility is a real economic term, not a target on
        # the number of failures.  It is reported separately from direct forced
        # replacement cost.
        failure_penalty = float(FORCED_REPLACEMENT_EVENT_LOGISTICS_CNY)
        self.forced_replacement_event_count += 1
        self.failure_event_count += 1
        self.total_corrective_components += len(failed)
        self.cum_forced_replacement_cost_CNY += total
        self.cum_failure_penalty_CNY += failure_penalty
        self.downtime_remaining = max(self.downtime_remaining, FORCED_REPLACEMENT_DOWNTIME_DAYS)
        self.downtime_type = "forced_replacement"
        self.last_maintenance_day = int(self.current_day)
        return float(total), float(failure_penalty), failed

    # ------------------------------------------------------------------
    # Hazard-based expected failure-risk cost
    # ------------------------------------------------------------------
    def _daily_failure_probability_from_age(self, comp: str, operation_level: float = 1.0, in_downtime_today: bool = False) -> float:
        p = self.component_params[comp]
        eta = max(float(p["eta"]), R_EPS)
        beta = max(float(p["beta"]), R_EPS)
        age = max(float(self._component_effective_age(comp)), R_EPS)
        hazard = (beta / eta) * ((age / eta) ** max(beta - 1.0, 0.0))
        if in_downtime_today:
            op_factor = 0.20
        else:
            u = float(np.clip(operation_level, 0.0, 1.0))
            alpha = float(DERATING_DAMAGE_EXPONENT_V53.get(comp, 3.0))
            op_factor = float(np.clip(u ** alpha, 0.35, 1.25))
        p_fail = 1.0 - math.exp(-max(0.0, hazard * op_factor))
        return float(np.clip(p_fail, 0.0, 1.0))

    def _component_expected_failure_risk_cost(self, comp: str, operation_level: float = 1.0, in_downtime_today: bool = False) -> Tuple[float, float]:
        r = float(self._component_R(comp))
        # Risk begins softly in the warning region and grows strongly toward
        # the failure boundary.
        risk_gap = max(0.0, R_MINOR_THRESHOLD - r) / max(R_MINOR_THRESHOLD - R_FAILURE_THRESHOLD, R_EPS)
        risk_gate = float(np.clip(risk_gap, 0.0, 1.0) ** 2)
        if risk_gate <= 0.0:
            return 0.0, 0.0

        p_fail_day = self._daily_failure_probability_from_age(comp, operation_level, in_downtime_today)
        forced_component_cost = (
            self._component_variable_cost(comp, "forced")
            + FORCED_WINDOW_FIXED_COST_CNY / max(float(self.n_components), 1.0)
            + FORCED_REPLACEMENT_EVENT_LOGISTICS_CNY / max(float(self.n_components), 1.0)
        )
        expected = (
            p_fail_day
            * float(EXPECTED_FAILURE_LOOKAHEAD_DAYS)
            * float(EXPECTED_FAILURE_RISK_AVERSION)
            * float(forced_component_cost)
            * risk_gate
        )
        return float(expected), float(p_fail_day)

    def _expected_failure_risk_cost(self, operation_level: float = 1.0, in_downtime_today: bool = False) -> Tuple[float, float, Dict[str, float], Dict[str, float]]:
        costs: Dict[str, float] = {}
        probs: Dict[str, float] = {}
        total = 0.0
        p_sum = 0.0
        for comp in self.components:
            c, p = self._component_expected_failure_risk_cost(comp, operation_level, in_downtime_today)
            costs[comp] = float(c)
            probs[comp] = float(p)
            total += float(c)
            p_sum += float(p)
        total = float(min(total, EXPECTED_FAILURE_DAILY_COST_CAP_CNY))
        return total, float(p_sum), costs, probs

    # ------------------------------------------------------------------
    # Observation extension
    # ------------------------------------------------------------------
    def _get_obs(self):
        base_obs = np.asarray(super()._get_obs(), dtype=np.float32)

        # Use the current operation level when available; otherwise normal.
        operation_level = float(getattr(self, "current_operation_level", 1.0))
        expected_cost, p_sum, _, _ = self._expected_failure_risk_cost(operation_level=operation_level, in_downtime_today=self.downtime_remaining > 0)

        r_dict = self._all_R() if hasattr(self, "components") else {}
        major_candidates = self._replacement_candidates(r_dict) if r_dict else []
        urgent_candidates = self._urgent_replacement_candidates(r_dict) if r_dict else []

        pending_discount_applicable = 0.0
        if int(getattr(self, "pending_maintenance_flag", 0)):
            pending_comp = str(getattr(self, "pending_maintenance_target_component", ""))
            if pending_comp and pending_comp in major_candidates:
                pending_discount_applicable = 1.0

        extra_obs = np.asarray([
            float(np.clip(expected_cost / max(EXPECTED_FAILURE_DAILY_COST_CAP_CNY, 1.0), 0.0, 1.0)),
            float(np.clip(p_sum / max(float(self.n_components) * 0.01, 1.0e-12), 0.0, 1.0)),
            float(min(len(major_candidates) / max(self.n_components, 1), 1.0)),
            float(min(len(urgent_candidates) / max(self.n_components, 1), 1.0)),
            float(pending_discount_applicable),
        ], dtype=np.float32)
        return np.concatenate([base_obs, extra_obs]).astype(np.float32)

    # ------------------------------------------------------------------
    # Step wrapper
    # ------------------------------------------------------------------
    def step(self, action: int):
        # Pre-decode operation level for expected-risk accounting.
        try:
            joint = self._decode_joint_action(action)
            attempted_operation_level = float(joint.get("operation_level", 1.0))
        except Exception:
            attempted_operation_level = 1.0

        next_obs, reward, done, info = super().step(action)

        # Compute dense expected failure-risk after the action/daily transition,
        # so PM reduces the risk signal immediately.
        executed_action = int(info.get("executed_action", 0))
        in_downtime_today = bool(int(info.get("in_downtime_today", 0)) > 0)
        operation_level_effective = float(info.get("operation_level_effective", info.get("operation_level", attempted_operation_level)))
        if executed_action > 0 or in_downtime_today:
            operation_level_effective = 1.0

        expected_cost, p_sum, comp_costs, comp_probs = self._expected_failure_risk_cost(
            operation_level=operation_level_effective,
            in_downtime_today=in_downtime_today,
        )
        self.last_expected_failure_risk_cost_CNY = float(expected_cost)
        self.last_expected_failure_probability_sum = float(p_sum)
        self.cum_expected_failure_risk_cost_CNY += float(expected_cost)

        # Adjust environment reward for direct-env-reward training scripts.  The
        # PPO script should also read expected_failure_risk_cost_CNY explicitly
        # in compute_learning_reward.
        reward = float(reward) - float(expected_cost) * REWARD_SCALE
        info["reward_CNY"] = float(info.get("reward_CNY", info.get("training_reward_raw_CNY", 0.0))) - float(expected_cost)
        info["training_reward_raw_CNY"] = float(info.get("training_reward_raw_CNY", 0.0)) - float(expected_cost)
        info["reward_scaled"] = float(info.get("reward_scaled", reward)) - float(expected_cost) * REWARD_SCALE

        r_dict_after = self._all_R()
        major_candidates_after = self._replacement_candidates(r_dict_after)
        urgent_candidates_after = self._urgent_replacement_candidates(r_dict_after)

        info.update({
            "v53_mechanism_corrected_oppom_env": 1,
            "Environment_version": "v53_mechanism_corrected_hazard_planning_oppom",
            "planned_replacement_candidate_threshold": float(R_PLANNED_REPLACEMENT_CANDIDATE),
            "urgent_replacement_candidate_threshold": float(R_URGENT_REPLACEMENT_CANDIDATE),
            "num_planned_replacement_candidates_after": int(len(major_candidates_after)),
            "num_urgent_replacement_candidates_after": int(len(urgent_candidates_after)),
            "planned_replacement_candidates_after": ",".join(major_candidates_after),
            "urgent_replacement_candidates_after": ",".join(urgent_candidates_after),
            "expected_failure_risk_cost_CNY": float(expected_cost),
            "expected_failure_probability_sum": float(p_sum),
            "cum_expected_failure_risk_cost_CNY": float(self.cum_expected_failure_risk_cost_CNY),
            "expected_failure_lookahead_days": float(EXPECTED_FAILURE_LOOKAHEAD_DAYS),
            "expected_failure_risk_aversion": float(EXPECTED_FAILURE_RISK_AVERSION),
            "expected_failure_daily_cost_cap_CNY": float(EXPECTED_FAILURE_DAILY_COST_CAP_CNY),
            "forced_replacement_emergency_variable_multiplier": float(FORCED_REPLACEMENT_EMERGENCY_VARIABLE_MULTIPLIER),
            "forced_replacement_event_logistics_CNY": float(FORCED_REPLACEMENT_EVENT_LOGISTICS_CNY),
            "pending_prepared_window_fixed_discount": float(PENDING_PREPARED_WINDOW_FIXED_DISCOUNT),
            "cum_pending_prepared_window_savings_CNY": float(self.cum_pending_prepared_window_savings_CNY),
        })
        for comp in self.components:
            info[f"{comp}_expected_failure_risk_cost_CNY"] = float(comp_costs.get(comp, 0.0))
            info[f"{comp}_daily_failure_probability_hazard"] = float(comp_probs.get(comp, 0.0))

        next_obs = self._get_obs()
        return next_obs, float(reward), bool(done), info

    def _build_info(self, *args, **kwargs):
        info = super()._build_info(*args, **kwargs)
        info["v53_mechanism_corrected_oppom_env"] = 1
        info["Environment_version"] = "v53_mechanism_corrected_hazard_planning_oppom"
        info["planned_replacement_candidate_threshold"] = float(R_PLANNED_REPLACEMENT_CANDIDATE)
        info["urgent_replacement_candidate_threshold"] = float(R_URGENT_REPLACEMENT_CANDIDATE)
        info["expected_failure_risk_cost_CNY"] = float(getattr(self, "last_expected_failure_risk_cost_CNY", 0.0))
        info["expected_failure_probability_sum"] = float(getattr(self, "last_expected_failure_probability_sum", 0.0))
        info["cum_expected_failure_risk_cost_CNY"] = float(getattr(self, "cum_expected_failure_risk_cost_CNY", 0.0))
        info["cum_pending_prepared_window_savings_CNY"] = float(getattr(self, "cum_pending_prepared_window_savings_CNY", 0.0))
        info["forced_replacement_event_logistics_CNY"] = float(FORCED_REPLACEMENT_EVENT_LOGISTICS_CNY)
        return info

    def get_summary(self) -> Dict[str, Any]:
        summary = super().get_summary()
        summary.update({
            "Environment_version": "v53_mechanism_corrected_hazard_planning_oppom",
            "Cumulative_expected_failure_risk_cost_CNY": float(getattr(self, "cum_expected_failure_risk_cost_CNY", 0.0)),
            "Cumulative_pending_prepared_window_savings_CNY": float(getattr(self, "cum_pending_prepared_window_savings_CNY", 0.0)),
            "Planned_replacement_candidate_threshold": float(R_PLANNED_REPLACEMENT_CANDIDATE),
            "Urgent_replacement_candidate_threshold": float(R_URGENT_REPLACEMENT_CANDIDATE),
            "Forced_replacement_emergency_variable_multiplier": float(FORCED_REPLACEMENT_EMERGENCY_VARIABLE_MULTIPLIER),
            "Forced_replacement_event_logistics_CNY": float(FORCED_REPLACEMENT_EVENT_LOGISTICS_CNY),
        })
        return summary



# =============================================================================
# v55 soft-constraint autonomous-learning environment extension
# =============================================================================
# Goal
# ----
# v55 keeps the v53 mechanism-corrected OppOM environment, but replaces the
# v54-style hard maintenance-interval filters with soft economic penalties.
# Therefore the action mask remains a physical-feasibility mask only: the agent
# may still choose frequent preventive maintenance, but excessive repetition is
# economically unattractive.  This supports an autonomous-learning narrative:
#   initial inefficient -> mid-stage rapid improvement -> late-stage fluctuating convergence.

_RLOppOMV53MechanismBaseEnv = WindTurbineMaintenanceEnv

# Re-calibrated minor maintenance economics.  This prevents randomly initialized
# over-maintenance policies from obtaining high lifecycle scores merely through
# excessive minor repairs, while still allowing learned preventive maintenance.
MINOR_REPAIR_FULL_EVENT_COST_CNY = 210_000.0
MINOR_WINDOW_FIXED_COST_CNY = 40_000.0
WINDOW_FIXED_COST_CNY = MINOR_WINDOW_FIXED_COST_CNY
MINOR_REPAIR_COMPONENT_COST_POOL_CNY = MINOR_REPAIR_FULL_EVENT_COST_CNY - MINOR_WINDOW_FIXED_COST_CNY
MINOR_REPAIR_COST_CNY = MINOR_REPAIR_FULL_EVENT_COST_CNY
MINOR_REPAIR_EVENT_COST_CNY = MINOR_REPAIR_FULL_EVENT_COST_CNY
MAINTENANCE_SETUP_COST_CNY = MINOR_WINDOW_FIXED_COST_CNY
MINOR_REPAIR_COMPONENT_COST_CNY = MINOR_REPAIR_COMPONENT_COST_POOL_CNY / 4.0

# Minor remains partial recovery; it should not become a cheap replacement.
MINOR_REPAIR_TARGET_R = 0.78
MINOR_MIN_COMPONENT_R_GAIN = 0.05
MINOR_MIN_AFTER_REPAIR_R = 0.62

# Opportunity minor is admitted only in a late-warning band, not near-healthy.
R_OPPORTUNITY_MINOR_THRESHOLD = 0.66
R_INTERNAL_OPPORTUNITY_MINOR_THRESHOLD = 0.66

# Soft maintenance-frequency regularization.  These are not hard masks.
# They represent crew dispatch pressure, repeated mobilization burden,
# and post-maintenance observation requirements.
SOFT_MINOR_WINDOW_REFERENCE_DAYS_V55 = 60
SOFT_MINOR_COMPONENT_REFERENCE_DAYS_V55 = 420
SOFT_MAJOR_COMPONENT_REFERENCE_DAYS_V55 = 900
SOFT_MINOR_WINDOW_MAX_PENALTY_CNY_V55 = 55_000.0
SOFT_MINOR_COMPONENT_MAX_PENALTY_CNY_V55 = 95_000.0
SOFT_POST_MAJOR_MINOR_MAX_PENALTY_CNY_V55 = 120_000.0
SOFT_REPEATED_MAJOR_MAX_PENALTY_CNY_V55 = 160_000.0


def _v55_parse_component_list(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, (list, tuple, set)):
        return [str(v).strip() for v in x if str(v).strip()]
    txt = str(x).strip()
    if not txt:
        return []
    return [p.strip() for p in txt.split(',') if p.strip()]


def _v55_quadratic_short_interval_penalty(gap_days: float, ref_days: float, max_penalty: float) -> float:
    ref = max(float(ref_days), 1.0)
    gap = max(float(gap_days), 0.0)
    if gap >= ref:
        return 0.0
    x = (ref - gap) / ref
    return float(max_penalty) * float(x * x)


class WindTurbineMaintenanceEnv(_RLOppOMV53MechanismBaseEnv):
    """v55 soft-constraint autonomous RL-OppOM environment.

    Compared with v54, this version does not use maintenance interval hard
    masks.  The agent is free to select frequent repairs, but repeated windows
    and repeated component-level maintenance receive a soft CNY penalty.  The
    action mask therefore remains limited to physical feasibility, weather,
    downtime, candidate availability and repair effectiveness.
    """

    def __init__(self, *args, **kwargs):
        self._v55_history_ready = False
        super().__init__(*args, **kwargs)
        self._reset_v55_maintenance_history()
        self.observation_dim = int(len(self._get_obs()))

    def _reset_v55_maintenance_history(self) -> None:
        comps = list(getattr(self, 'components', []))
        self.last_minor_window_day_v55 = -10**9
        self.last_minor_component_day_v55 = {c: -10**9 for c in comps}
        self.last_major_component_day_v55 = {c: -10**9 for c in comps}
        self.cum_maintenance_frequency_penalty_CNY = 0.0
        self.last_maintenance_frequency_penalty_CNY = 0.0
        self._v55_history_ready = True

    def reset(self):
        obs = super().reset()
        self._reset_v55_maintenance_history()
        obs = self._get_obs()
        self.observation_dim = int(len(obs))
        return obs

    # ------------------------------------------------------------------
    # Soft penalty, not hard feasibility filtering
    # ------------------------------------------------------------------
    def _compute_v55_frequency_penalty_before_update(self, selected_minor: List[str], selected_major: List[str]) -> Tuple[float, Dict[str, float]]:
        day = int(getattr(self, 'current_day', 0))
        penalty = 0.0
        terms: Dict[str, float] = {}

        selected_minor = [c for c in selected_minor if c in getattr(self, 'components', [])]
        selected_major = [c for c in selected_major if c in getattr(self, 'components', [])]

        if selected_minor:
            gap_window = day - int(getattr(self, 'last_minor_window_day_v55', -10**9))
            p_window = _v55_quadratic_short_interval_penalty(
                gap_window,
                SOFT_MINOR_WINDOW_REFERENCE_DAYS_V55,
                SOFT_MINOR_WINDOW_MAX_PENALTY_CNY_V55,
            )
            penalty += p_window
            terms['minor_window_frequency_penalty_CNY'] = float(p_window)
            terms['minor_window_gap_days_before'] = float(max(gap_window, 0))

        p_minor_comp_total = 0.0
        p_post_major_total = 0.0
        for c in selected_minor:
            gap_minor = day - int(getattr(self, 'last_minor_component_day_v55', {}).get(c, -10**9))
            gap_major = day - int(getattr(self, 'last_major_component_day_v55', {}).get(c, -10**9))
            p_minor = _v55_quadratic_short_interval_penalty(
                gap_minor,
                SOFT_MINOR_COMPONENT_REFERENCE_DAYS_V55,
                SOFT_MINOR_COMPONENT_MAX_PENALTY_CNY_V55,
            )
            p_post_major = _v55_quadratic_short_interval_penalty(
                gap_major,
                SOFT_MAJOR_COMPONENT_REFERENCE_DAYS_V55,
                SOFT_POST_MAJOR_MINOR_MAX_PENALTY_CNY_V55,
            )
            p_minor_comp_total += p_minor
            p_post_major_total += p_post_major
        penalty += p_minor_comp_total + p_post_major_total
        terms['minor_component_frequency_penalty_CNY'] = float(p_minor_comp_total)
        terms['post_major_minor_frequency_penalty_CNY'] = float(p_post_major_total)

        p_repeated_major_total = 0.0
        for c in selected_major:
            gap_major = day - int(getattr(self, 'last_major_component_day_v55', {}).get(c, -10**9))
            p_major = _v55_quadratic_short_interval_penalty(
                gap_major,
                SOFT_MAJOR_COMPONENT_REFERENCE_DAYS_V55,
                SOFT_REPEATED_MAJOR_MAX_PENALTY_CNY_V55,
            )
            p_repeated_major_total += p_major
        penalty += p_repeated_major_total
        terms['repeated_major_frequency_penalty_CNY'] = float(p_repeated_major_total)

        terms['maintenance_frequency_penalty_CNY'] = float(penalty)
        return float(penalty), terms

    def _record_v55_history_after_execution(self, selected_minor: List[str], selected_major: List[str]) -> None:
        day = int(getattr(self, 'current_day', 0))
        selected_minor = [c for c in selected_minor if c in getattr(self, 'components', [])]
        selected_major = [c for c in selected_major if c in getattr(self, 'components', [])]
        if selected_minor:
            self.last_minor_window_day_v55 = day
        for c in selected_minor:
            self.last_minor_component_day_v55[c] = day
        for c in selected_major:
            self.last_major_component_day_v55[c] = day

    def step(self, action: int):
        # Keep pre-action history so the soft penalty reflects frequency before
        # the current maintenance is recorded.
        obs, reward, done, info = super().step(action)

        selected_minor = _v55_parse_component_list(info.get('selected_minor_components', info.get('minor_components', '')))
        selected_major = _v55_parse_component_list(info.get('selected_major_components', info.get('major_components', '')))

        penalty, terms = self._compute_v55_frequency_penalty_before_update(selected_minor, selected_major)
        self.last_maintenance_frequency_penalty_CNY = float(penalty)
        self.cum_maintenance_frequency_penalty_CNY = float(getattr(self, 'cum_maintenance_frequency_penalty_CNY', 0.0) + penalty)

        if penalty > 0.0:
            scaled_penalty = float(penalty) * REWARD_SCALE
            reward = float(reward) - scaled_penalty
            # Keep cumulative reward accounting consistent for direct-env-reward scripts.
            try:
                self.cum_training_reward_raw_CNY -= float(penalty)
                self.cum_scaled_reward -= scaled_penalty
            except Exception:
                pass
            for key in ('reward_CNY', 'training_reward_raw_CNY'):
                if key in info:
                    info[key] = float(info.get(key, 0.0)) - float(penalty)
            if 'reward_scaled' in info:
                info['reward_scaled'] = float(info.get('reward_scaled', reward)) - scaled_penalty

        self._record_v55_history_after_execution(selected_minor, selected_major)

        info.update({
            'v55_soft_autonomous_env': 1,
            'Environment_version': 'v55_soft_constraint_autonomous_oppom',
            'minor_full_event_cost_CNY': float(MINOR_REPAIR_FULL_EVENT_COST_CNY),
            'minor_window_fixed_cost_CNY': float(MINOR_WINDOW_FIXED_COST_CNY),
            'minor_repair_target_R': float(MINOR_REPAIR_TARGET_R),
            'minor_min_component_R_gain': float(MINOR_MIN_COMPONENT_R_GAIN),
            'opportunity_minor_threshold': float(R_OPPORTUNITY_MINOR_THRESHOLD),
            'soft_minor_window_reference_days_v55': int(SOFT_MINOR_WINDOW_REFERENCE_DAYS_V55),
            'soft_minor_component_reference_days_v55': int(SOFT_MINOR_COMPONENT_REFERENCE_DAYS_V55),
            'soft_major_component_reference_days_v55': int(SOFT_MAJOR_COMPONENT_REFERENCE_DAYS_V55),
            'cum_maintenance_frequency_penalty_CNY': float(self.cum_maintenance_frequency_penalty_CNY),
            **terms,
        })
        return obs, float(reward), bool(done), info

    def _build_info(self, *args, **kwargs):
        info = super()._build_info(*args, **kwargs)
        info.update({
            'v55_soft_autonomous_env': 1,
            'Environment_version': 'v55_soft_constraint_autonomous_oppom',
            'minor_full_event_cost_CNY': float(MINOR_REPAIR_FULL_EVENT_COST_CNY),
            'minor_window_fixed_cost_CNY': float(MINOR_WINDOW_FIXED_COST_CNY),
            'minor_repair_target_R': float(MINOR_REPAIR_TARGET_R),
            'minor_min_component_R_gain': float(MINOR_MIN_COMPONENT_R_GAIN),
            'opportunity_minor_threshold': float(R_OPPORTUNITY_MINOR_THRESHOLD),
            'maintenance_frequency_penalty_CNY': float(getattr(self, 'last_maintenance_frequency_penalty_CNY', 0.0)),
            'cum_maintenance_frequency_penalty_CNY': float(getattr(self, 'cum_maintenance_frequency_penalty_CNY', 0.0)),
            'soft_minor_window_reference_days_v55': int(SOFT_MINOR_WINDOW_REFERENCE_DAYS_V55),
            'soft_minor_component_reference_days_v55': int(SOFT_MINOR_COMPONENT_REFERENCE_DAYS_V55),
            'soft_major_component_reference_days_v55': int(SOFT_MAJOR_COMPONENT_REFERENCE_DAYS_V55),
        })
        return info

    def get_summary(self) -> Dict[str, Any]:
        summary = super().get_summary()
        summary.update({
            'Environment_version': 'v55_soft_constraint_autonomous_oppom',
            'V55_minor_full_event_cost_CNY': float(MINOR_REPAIR_FULL_EVENT_COST_CNY),
            'V55_minor_window_fixed_cost_CNY': float(MINOR_WINDOW_FIXED_COST_CNY),
            'V55_minor_repair_target_R': float(MINOR_REPAIR_TARGET_R),
            'V55_minor_min_component_R_gain': float(MINOR_MIN_COMPONENT_R_GAIN),
            'V55_opportunity_minor_threshold': float(R_OPPORTUNITY_MINOR_THRESHOLD),
            'V55_cum_maintenance_frequency_penalty_CNY': float(getattr(self, 'cum_maintenance_frequency_penalty_CNY', 0.0)),
            'V55_soft_minor_window_reference_days': int(SOFT_MINOR_WINDOW_REFERENCE_DAYS_V55),
            'V55_soft_minor_component_reference_days': int(SOFT_MINOR_COMPONENT_REFERENCE_DAYS_V55),
            'V55_soft_major_component_reference_days': int(SOFT_MAJOR_COMPONENT_REFERENCE_DAYS_V55),
        })
        return summary


# =============================================================================
# v56 soft de-rating regularization extension
# =============================================================================
# Motivation
# ----------
# v55 produced a good autonomous learning trend, but the learned policy tended
# to rely on excessive de-rating, especially deep de-rating.  v56 keeps the
# self-learning setting and does NOT hard-disable deep de-rating.  Instead, it
# introduces soft operational regularization:
#   1) explicit de-rating energy-opportunity penalty;
#   2) deep-de-rating justification penalty;
#   3) consecutive de-rating duration penalty.
# These terms make DR an emergency/high-load risk-control action rather than a
# default operating mode.  The action mask remains physical-feasibility based.

_RLOppOMV55SoftBaseEnv = WindTurbineMaintenanceEnv

# Soft operation-control penalties.  They are in CNY/day before reward scaling.
# Mild DR should remain available as a moderate risk-control tool.  Deep DR is
# intentionally much more expensive unless justified by severe health or high
# load.  No action count or DR-day target is imposed.
SOFT_DERATING_MILD_INTENSITY_PENALTY_CNY_V56 = 8.0e3
SOFT_DERATING_DEEP_INTENSITY_PENALTY_CNY_V56 = 6.0e4
SOFT_DERATING_DEEP_UNJUSTIFIED_MAX_PENALTY_CNY_V56 = 2.8e5
SOFT_MILD_DERATING_STREAK_REFERENCE_DAYS_V56 = 90
SOFT_DEEP_DERATING_STREAK_REFERENCE_DAYS_V56 = 14
SOFT_MILD_DERATING_STREAK_MAX_PENALTY_CNY_V56 = 3.5e4
SOFT_DEEP_DERATING_STREAK_MAX_PENALTY_CNY_V56 = 2.5e5


def _v56_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if np.isfinite(v):
            return v
    except Exception:
        pass
    return float(default)


def _v56_quadratic_excess_penalty(x: float, ref: float, max_penalty: float) -> float:
    ref = max(float(ref), 1.0)
    val = max(float(x), 0.0)
    if val <= ref:
        return 0.0
    z = min((val - ref) / ref, 3.0)
    return float(max_penalty) * float(z * z)


class WindTurbineMaintenanceEnv(_RLOppOMV55SoftBaseEnv):
    """v56 soft de-rating-control environment.

    This class inherits all v55 soft-maintenance behavior and adds a soft
    operation-control regularizer to prevent degenerate policies that keep the
    turbine in de-rating for most of the service life.  Deep de-rating remains
    available, but receives a high penalty when not supported by severe health
    risk or high wind/load conditions.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reset_v56_derating_history()
        self.observation_dim = int(len(self._get_obs()))

    def _reset_v56_derating_history(self) -> None:
        self.consecutive_mild_derating_days_v56 = 0
        self.consecutive_deep_derating_days_v56 = 0
        self.cum_soft_derating_penalty_CNY = 0.0
        self.last_soft_derating_penalty_CNY = 0.0
        self.last_soft_deep_derating_penalty_CNY = 0.0
        self.last_soft_derating_streak_penalty_CNY = 0.0
        self.last_derating_justification_v56 = 0.0

    def reset(self):
        obs = super().reset()
        self._reset_v56_derating_history()
        obs = self._get_obs()
        self.observation_dim = int(len(obs))
        return obs

    def _v56_derating_justification(self, info: Dict[str, Any]) -> float:
        """Return a soft justification score in [0, 1] for using deep DR."""
        r_t = _v56_float(info.get('R_t_after', info.get('R_t', 1.0)), 1.0)
        wind = _v56_float(info.get('wind_speed_mps', info.get('wind_speed', 8.0)), 8.0)
        load_idx = _v56_float(info.get('load_index', np.nan), np.nan)
        if not np.isfinite(load_idx):
            load_idx = float(np.clip((wind / 12.0) ** 2, 0.0, 2.0))

        # Warning/severe health and high load can justify temporary DR.
        warning_need = float(np.clip((R_MINOR_THRESHOLD - r_t) / max(R_MINOR_THRESHOLD - R_HEALTH_PENALTY_THRESHOLD, R_EPS), 0.0, 1.0))
        severe_need = float(np.clip((R_HEALTH_PENALTY_THRESHOLD - r_t) / max(R_HEALTH_PENALTY_THRESHOLD - R_FAILURE_THRESHOLD, R_EPS), 0.0, 1.0))
        high_load_need = float(np.clip((load_idx - 0.65) / 0.35, 0.0, 1.0))
        high_wind_need = float(np.clip((wind - 12.0) / 6.0, 0.0, 1.0))
        return float(np.clip(0.45 * severe_need + 0.25 * warning_need + 0.20 * high_load_need + 0.10 * high_wind_need, 0.0, 1.0))

    def _compute_v56_soft_derating_penalty(self, info: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        op_id = int(round(_v56_float(info.get('operation_id', 0), 0.0)))
        op_level_eff = _v56_float(info.get('operation_level_effective', info.get('operation_level', 1.0)), 1.0)
        in_downtime = bool(int(round(_v56_float(info.get('in_downtime_today', 0), 0.0)))) if 'in_downtime_today' in info else False

        # No physical DR penalty during maintenance/fault downtime because the
        # turbine is already stopped and operation control has no effect.
        if in_downtime or op_id <= 0 or op_level_eff >= 0.999:
            return 0.0, {
                'soft_derating_penalty_CNY': 0.0,
                'soft_deep_derating_penalty_CNY': 0.0,
                'soft_derating_streak_penalty_CNY': 0.0,
                'derating_justification_v56': 0.0,
            }

        penalty = 0.0
        intensity = float(np.clip(1.0 - op_level_eff, 0.0, 0.5))
        justification = self._v56_derating_justification(info)

        # Base daily penalty scales with curtailed intensity beyond revenue loss.
        if op_id == 1:
            base_penalty = SOFT_DERATING_MILD_INTENSITY_PENALTY_CNY_V56 * (intensity / 0.10) ** 2
            streak_days = int(getattr(self, 'consecutive_mild_derating_days_v56', 0)) + 1
            streak_penalty = _v56_quadratic_excess_penalty(
                streak_days,
                SOFT_MILD_DERATING_STREAK_REFERENCE_DAYS_V56,
                SOFT_MILD_DERATING_STREAK_MAX_PENALTY_CNY_V56,
            )
            deep_unjustified_penalty = 0.0
        elif op_id == 2:
            base_penalty = SOFT_DERATING_DEEP_INTENSITY_PENALTY_CNY_V56 * (intensity / 0.20) ** 2
            streak_days = int(getattr(self, 'consecutive_deep_derating_days_v56', 0)) + 1
            streak_penalty = _v56_quadratic_excess_penalty(
                streak_days,
                SOFT_DEEP_DERATING_STREAK_REFERENCE_DAYS_V56,
                SOFT_DEEP_DERATING_STREAK_MAX_PENALTY_CNY_V56,
            )
            deep_unjustified_penalty = SOFT_DERATING_DEEP_UNJUSTIFIED_MAX_PENALTY_CNY_V56 * (1.0 - justification) ** 2
        else:
            base_penalty = 0.0
            streak_penalty = 0.0
            deep_unjustified_penalty = 0.0

        penalty = float(base_penalty + streak_penalty + deep_unjustified_penalty)
        return penalty, {
            'soft_derating_penalty_CNY': float(penalty),
            'soft_derating_base_penalty_CNY': float(base_penalty),
            'soft_deep_derating_penalty_CNY': float(deep_unjustified_penalty),
            'soft_derating_streak_penalty_CNY': float(streak_penalty),
            'derating_justification_v56': float(justification),
            'consecutive_mild_derating_days_before_v56': float(getattr(self, 'consecutive_mild_derating_days_v56', 0)),
            'consecutive_deep_derating_days_before_v56': float(getattr(self, 'consecutive_deep_derating_days_v56', 0)),
        }

    def _record_v56_derating_history(self, info: Dict[str, Any]) -> None:
        op_id = int(round(_v56_float(info.get('operation_id', 0), 0.0)))
        op_level_eff = _v56_float(info.get('operation_level_effective', info.get('operation_level', 1.0)), 1.0)
        in_downtime = bool(int(round(_v56_float(info.get('in_downtime_today', 0), 0.0)))) if 'in_downtime_today' in info else False
        if in_downtime or op_level_eff >= 0.999 or op_id <= 0:
            self.consecutive_mild_derating_days_v56 = 0
            self.consecutive_deep_derating_days_v56 = 0
        elif op_id == 1:
            self.consecutive_mild_derating_days_v56 = int(getattr(self, 'consecutive_mild_derating_days_v56', 0)) + 1
            self.consecutive_deep_derating_days_v56 = 0
        elif op_id == 2:
            self.consecutive_deep_derating_days_v56 = int(getattr(self, 'consecutive_deep_derating_days_v56', 0)) + 1
            self.consecutive_mild_derating_days_v56 = 0

    def step(self, action: int):
        obs, reward, done, info = super().step(action)

        penalty, terms = self._compute_v56_soft_derating_penalty(info)
        self.last_soft_derating_penalty_CNY = float(penalty)
        self.last_soft_deep_derating_penalty_CNY = float(terms.get('soft_deep_derating_penalty_CNY', 0.0))
        self.last_soft_derating_streak_penalty_CNY = float(terms.get('soft_derating_streak_penalty_CNY', 0.0))
        self.last_derating_justification_v56 = float(terms.get('derating_justification_v56', 0.0))
        self.cum_soft_derating_penalty_CNY = float(getattr(self, 'cum_soft_derating_penalty_CNY', 0.0) + penalty)

        if penalty > 0.0:
            scaled_penalty = float(penalty) * REWARD_SCALE
            reward = float(reward) - scaled_penalty
            try:
                self.cum_training_reward_raw_CNY -= float(penalty)
                self.cum_scaled_reward -= scaled_penalty
            except Exception:
                pass
            for key in ('reward_CNY', 'training_reward_raw_CNY'):
                if key in info:
                    info[key] = float(info.get(key, 0.0)) - float(penalty)
            if 'reward_scaled' in info:
                info['reward_scaled'] = float(info.get('reward_scaled', reward)) - scaled_penalty

        self._record_v56_derating_history(info)

        info.update({
            'v56_soft_derating_control_env': 1,
            'Environment_version': 'v56_soft_derating_control_autonomous_oppom',
            'cum_soft_derating_penalty_CNY': float(getattr(self, 'cum_soft_derating_penalty_CNY', 0.0)),
            'consecutive_mild_derating_days_v56': int(getattr(self, 'consecutive_mild_derating_days_v56', 0)),
            'consecutive_deep_derating_days_v56': int(getattr(self, 'consecutive_deep_derating_days_v56', 0)),
            **terms,
        })
        return obs, float(reward), bool(done), info

    def _build_info(self, *args, **kwargs):
        info = super()._build_info(*args, **kwargs)
        info.update({
            'v56_soft_derating_control_env': 1,
            'Environment_version': 'v56_soft_derating_control_autonomous_oppom',
            'soft_derating_penalty_CNY': float(getattr(self, 'last_soft_derating_penalty_CNY', 0.0)),
            'soft_deep_derating_penalty_CNY': float(getattr(self, 'last_soft_deep_derating_penalty_CNY', 0.0)),
            'soft_derating_streak_penalty_CNY': float(getattr(self, 'last_soft_derating_streak_penalty_CNY', 0.0)),
            'derating_justification_v56': float(getattr(self, 'last_derating_justification_v56', 0.0)),
            'cum_soft_derating_penalty_CNY': float(getattr(self, 'cum_soft_derating_penalty_CNY', 0.0)),
            'consecutive_mild_derating_days_v56': int(getattr(self, 'consecutive_mild_derating_days_v56', 0)),
            'consecutive_deep_derating_days_v56': int(getattr(self, 'consecutive_deep_derating_days_v56', 0)),
            'soft_mild_derating_streak_reference_days_v56': int(SOFT_MILD_DERATING_STREAK_REFERENCE_DAYS_V56),
            'soft_deep_derating_streak_reference_days_v56': int(SOFT_DEEP_DERATING_STREAK_REFERENCE_DAYS_V56),
        })
        return info

    def get_summary(self) -> Dict[str, Any]:
        summary = super().get_summary()
        summary.update({
            'Environment_version': 'v56_soft_derating_control_autonomous_oppom',
            'V56_cum_soft_derating_penalty_CNY': float(getattr(self, 'cum_soft_derating_penalty_CNY', 0.0)),
            'V56_mild_intensity_penalty_CNY': float(SOFT_DERATING_MILD_INTENSITY_PENALTY_CNY_V56),
            'V56_deep_intensity_penalty_CNY': float(SOFT_DERATING_DEEP_INTENSITY_PENALTY_CNY_V56),
            'V56_deep_unjustified_max_penalty_CNY': float(SOFT_DERATING_DEEP_UNJUSTIFIED_MAX_PENALTY_CNY_V56),
            'V56_mild_streak_reference_days': int(SOFT_MILD_DERATING_STREAK_REFERENCE_DAYS_V56),
            'V56_deep_streak_reference_days': int(SOFT_DEEP_DERATING_STREAK_REFERENCE_DAYS_V56),
        })
        return summary


if __name__ == "__main__":
    pd.set_option("display.width", 180)
    env_df = load_daily_environment(horizon_days=365, seed=42)
    env = WindTurbineMaintenanceEnv(env_df=env_df, horizon_days=365, seed=42)
    obs = env.reset()
    mask = env.get_action_mask()
    print(f"v50 action_space_n={env.action_space_n}, observation_dim={env.observation_dim}, initial_valid_actions={int(mask.sum())}")
    print(pd.DataFrame([smoke_test(seed=42, horizon_days=365)]))
