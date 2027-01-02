import numpy as np
import pandas as pd

from config import (
    BASELINE_MAX_S,
    BASELINE_MIN_S,
    DAY_SHIFT_END,
    DAY_SHIFT_START,
    DOWNTIME_CUTOFF,
    FLEET_MINUTES_PER_HOUR,
)
from data_io import MineDataset


def compute_wetness_index(
    rain_mm: np.ndarray,
    et_mm: np.ndarray,
    et_coeff: float = 1.0,
    cap_mm: float | None = None,
) -> np.ndarray:
    """Water-balance road wetness state: M_t = max(0, M_{t-1} + rain_t - k * ET_t)."""
    m = np.zeros(len(rain_mm), dtype=float)
    for i in range(len(rain_mm)):
        prev = m[i - 1] if i > 0 else 0.0
        val = max(0.0, prev + rain_mm[i] - et_coeff * et_mm[i])
        m[i] = min(cap_mm, val) if cap_mm is not None else val
    return m


def enrich_weather(weather: pd.DataFrame, et_coeff: float = 1.0, cap_mm: float | None = None) -> pd.DataFrame:
    """Add rolling rain windows, discrete weather states, M_t wetness, and calendar features."""
    w = weather.sort_values("hour_start").reset_index(drop=True).copy()
    w["rain_12h"] = w["rain_mm"].rolling(12, min_periods=1).sum()
    w["rain_24h"] = w["rain_mm"].rolling(24, min_periods=1).sum()

    conditions = [
        w["rain_mm"] >= 1.0,
        w["rain_mm"] > 0.0,
        w["rain_12h"] > 0.0,
        w["rain_24h"] > 0.0,
    ]
    choices = [
        "4_Rain_>=1mm",
        "3_Light_Rain_<1mm",
        "2_Post_Rain_0_12h",
        "1_Post_Rain_12_24h",
    ]
    w["w_state"] = np.select(conditions, choices, default="0_Strictly_Dry")

    w["wetness_mm"] = compute_wetness_index(
        w["rain_mm"].to_numpy(),
        w["evapotranspiration_mm"].to_numpy(),
        et_coeff=et_coeff,
        cap_mm=cap_mm,
    )

    # Hours since last rain (> 0 mm)
    hrs_since, last_idx = [], None
    for i, r in enumerate(w["rain_mm"].to_numpy()):
        if r > 0:
            last_idx = i
            hrs_since.append(0)
        else:
            hrs_since.append(999 if last_idx is None else i - last_idx)
    w["hrs_since_rain"] = hrs_since

    w["hour"] = w["hour_start"].dt.hour
    w["is_day_shift"] = w["hour"].between(DAY_SHIFT_START, DAY_SHIFT_END)
    w["dow"] = w["hour_start"].dt.day_of_week
    w["month"] = w["hour_start"].dt.to_period("M").astype(str)
    w["day"] = w["hour_start"].dt.date
    return w


def prepare_cycles(cycles: pd.DataFrame, align_by: str = "mid") -> pd.DataFrame:
    """Clean zero-tonne scale glitches and align cycles to hourly weather buckets."""
    c = cycles.copy()
    if align_by == "mid":
        ts = c["cycle_end"] - pd.to_timedelta(c["total_s"] / 2.0, unit="s")
    elif align_by == "end":
        ts = c["cycle_end"]
    else:
        raise ValueError("align_by must be 'mid' or 'end'")

    c["hour_start"] = ts.dt.floor("h")
    med_payload = c.loc[c["payload_t"] > 0, "payload_t"].median()
    c["payload_clean"] = c["payload_t"].replace(0, np.nan)
    c["tonnes_est"] = c["payload_clean"].fillna(med_payload)
    return c


def prepare_legs(legs: pd.DataFrame, weather_enriched: pd.DataFrame) -> pd.DataFrame:
    """Filter corrupted baseline_s rows and join hourly weather features."""
    lg = legs[legs["baseline_s"].between(BASELINE_MIN_S, BASELINE_MAX_S)].copy()
    lg["hour_start"] = lg["leg_start"].dt.floor("h")
    lg["ratio"] = lg["travel_s"] / lg["baseline_s"]
    lg["log_ratio"] = np.log(lg["ratio"])
    return lg.merge(
        weather_enriched[["hour_start", "w_state", "wetness_mm", "month", "is_day_shift", "day"]],
        on="hour_start",
        how="left",
    )


def expand_downtime_hourly(
    downtime: pd.DataFrame,
    cutoff: pd.Timestamp = DOWNTIME_CUTOFF,
) -> pd.DataFrame:
    """Slice continuous downtime intervals into exact 1-hour clock buckets (minutes)."""
    dt = downtime[(downtime["end"] > downtime["start"]) & (downtime["start"] < cutoff)].copy()
    dt["end"] = dt["end"].clip(upper=cutoff)

    records = []
    for row in dt.itertuples(index=False):
        curr = row.start.floor("h")
        while curr < row.end:
            nxt = curr + pd.Timedelta(hours=1)
            ov = (min(row.end, nxt) - max(row.start, curr)).total_seconds()
            if ov > 0:
                records.append((curr, row.truck, row.status, row.reason, ov / 60.0))
            curr = nxt

    return pd.DataFrame(records, columns=["hour_start", "truck", "status", "reason", "mins"])


def build_hourly_panel(
    data: MineDataset,
    day_shift_only: bool = True,
    include_downtime: bool = False,
) -> pd.DataFrame:
    """Build the core hourly analysis panel combining weather, cycles, and optional downtime."""
    w = enrich_weather(data.weather)
    c = prepare_cycles(data.cycles, align_by="mid")

    hr_cyc = c.groupby("hour_start").agg(
        n_cycles=("total_s", "count"),
        tonnes_est=("tonnes_est", "sum"),
        mean_payload=("payload_clean", "mean"),
    ).reset_index()

    panel = w.merge(hr_cyc, on="hour_start", how="left")
    panel[["n_cycles", "tonnes_est"]] = panel[["n_cycles", "tonnes_est"]].fillna(0.0)

    if include_downtime:
        dt_hr = expand_downtime_hourly(data.downtime)
        dt_stat = dt_hr.pivot_table(
            index="hour_start", columns="status", values="mins", aggfunc="sum", fill_value=0.0
        ).reset_index()
        panel = panel[panel["hour_start"] < DOWNTIME_CUTOFF].merge(dt_stat, on="hour_start", how="left")
        for col in ["OPS_DOWN", "STANDBY", "MECH_DOWN"]:
            panel[col] = panel[col].fillna(0.0)
        panel["active_or_unlogged"] = (
            FLEET_MINUTES_PER_HOUR - panel["OPS_DOWN"] - panel["STANDBY"] - panel["MECH_DOWN"]
        ).clip(lower=0.0)
        panel["avail_mins"] = (
            FLEET_MINUTES_PER_HOUR - panel["STANDBY"] - panel["MECH_DOWN"]
        ).clip(lower=0.0)

    return panel[panel["is_day_shift"]].copy() if day_shift_only else panel