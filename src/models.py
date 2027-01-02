import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from config import WEATHER_STATE_ORDER


def fit_clustered_ols(formula: str, df: pd.DataFrame, cluster_col: str = "day"):
    """Fit OLS with standard errors clustered by calendar day."""
    return smf.ols(formula, data=df).fit(
        cov_type="cluster",
        cov_kwds={"groups": df[cluster_col]},
    )


def estimate_leg_slowdowns(legs_ds: pd.DataFrame) -> pd.DataFrame:
    """Estimate month- and truck-controlled % travel-time slowdowns by direction."""
    rows = []
    for direction in ["empty", "loaded"]:
        sub = legs_ds[legs_ds["direction"] == direction]
        mod = fit_clustered_ols("log_ratio ~ C(w_state) + C(month) + C(truck)", sub)
        for state in WEATHER_STATE_ORDER[1:]:
            key = f"C(w_state)[T.{state}]"
            c, se, p = mod.params[key], mod.bse[key], mod.pvalues[key]
            rows.append(
                {
                    "direction": direction,
                    "w_state": state,
                    "pct_slowdown": (np.exp(c) - 1) * 100,
                    "ci_low": (np.exp(c - 1.96 * se) - 1) * 100,
                    "ci_high": (np.exp(c + 1.96 * se) - 1) * 100,
                    "p_value": p,
                }
            )
    return pd.DataFrame(rows)