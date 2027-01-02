import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import DOWNTIME_CUTOFF, FIG_DIR, FLEET_MINUTES_PER_HOUR, WEATHER_STATE_ORDER
from data_io import load_mine_data
from features import build_hourly_panel, enrich_weather, expand_downtime_hourly, prepare_legs
from models import estimate_leg_slowdowns, fit_clustered_ols

DPI = 400


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["figure.dpi"] = 150


def plot_production_by_weather(ds: pd.DataFrame) -> None:
    """Figure 1: Day-shift tonnes/hr by weather state with 95% day-clustered CIs."""
    state_labels = [
        "Strictly Dry\n(0mm in 24h)",
        "Post-Rain\n(12–24h)",
        "Post-Rain\n(0–12h)",
        "Light Rain\n(<1 mm/h)",
        "Mod/Heavy Rain\n(≥1 mm/h)",
    ]
    mod = fit_clustered_ols("tonnes_est ~ C(w_state) - 1", ds)

    means = [mod.params[f"C(w_state)[{s}]"] for s in WEATHER_STATE_ORDER]
    cis = [1.96 * mod.bse[f"C(w_state)[{s}]"] for s in WEATHER_STATE_ORDER]
    n_hrs = [(ds["w_state"] == s).sum() for s in WEATHER_STATE_ORDER]
    dry_mean = means[0]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(
        range(len(WEATHER_STATE_ORDER)),
        means,
        yerr=cis,
        capsize=6,
        color=["#2b5c8f", "#6baed6", "#9ecae1", "#fd8d3c", "#d94801"],
        width=0.62,
        error_kw={"elinewidth": 2, "ecolor": "#333333"},
    )
    ax.axhline(dry_mean, color="#2b5c8f", linestyle="--", linewidth=1.2, alpha=0.6)

    for i, (m_val, ci_val, nh) in enumerate(zip(means, cis, n_hrs)):
        pct_diff = (m_val / dry_mean - 1) * 100
        txt = f"{m_val:.0f} t/hr" if i == 0 else f"{m_val:.0f} t/hr\n({pct_diff:+.0f}%)"
        ax.text(i, m_val + ci_val + 22, txt, ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.text(i, -65, f"n={nh}h", ha="center", va="top", fontsize=9.5, color="#555555")

    ax.set_xticks(range(len(WEATHER_STATE_ORDER)))
    ax.set_xticklabels(state_labels, fontsize=11)
    ax.set_ylabel("Mean Haulage Throughput (Tonnes / Hour)", fontsize=12, fontweight="bold")
    ax.set_title("Day-Shift Production Plummets During Rain and Lingers for 12+ Hours", fontsize=14, fontweight="bold", pad=16)
    ax.set_ylim(0, 920)
    ax.tick_params(axis="x", pad=22)
    fig.text(
        0.01,
        -0.02,
        "Note: Day Shift (07:00–16:59), Jun 2–Oct 27, 2025. Cycles aligned by midpoint. Error bars = 95% CIs clustered by calendar day.",
        fontsize=9,
        color="#555555",
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_production_by_weather.png", bbox_inches="tight", dpi=DPI)
    plt.close()


def plot_mechanism_decomposition(ds: pd.DataFrame, downtime: pd.DataFrame, legs_ds: pd.DataFrame) -> None:
    """Figure 2: Stopping (lockouts & standby) vs. Slowing (month-controlled leg delays)."""
    # Panel A: Downtime breakdown with Lockout split out from OPS_DOWN
    dt_hr = expand_downtime_hourly(downtime, cutoff=DOWNTIME_CUTOFF)
    dt_hr["cat"] = np.where(
        (dt_hr["status"] == "OPS_DOWN") & (dt_hr["reason"] == "Zone: Site/user lockout"),
        "OPS_DOWN: Lockout",
        np.where(dt_hr["status"] == "OPS_DOWN", "OPS_DOWN: Other", dt_hr["status"]),
    )
    dt_piv = dt_hr.pivot_table(index="hour_start", columns="cat", values="mins", aggfunc="sum", fill_value=0.0).reset_index()

    ds_dt = ds[ds["hour_start"] < DOWNTIME_CUTOFF].merge(dt_piv, on="hour_start", how="left")
    cats = ["OPS_DOWN: Lockout", "OPS_DOWN: Other", "STANDBY", "MECH_DOWN"]
    for c in cats:
        ds_dt[c] = ds_dt[c].fillna(0.0)
    ds_dt["Active / Unlogged"] = (FLEET_MINUTES_PER_HOUR - ds_dt[cats].sum(axis=1)).clip(lower=0.0)
    dt_agg = ds_dt.groupby("w_state")[["Active / Unlogged"] + cats].mean().reindex(WEATHER_STATE_ORDER)

    # Panel B: Month-controlled leg slowdown
    slow_df = estimate_leg_slowdowns(legs_ds)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.15, 1]})

    stack_cols = ["Active / Unlogged"] + cats
    stack_colors = ["#2b5c8f", "#d94801", "#fd8d3c", "#bdbdbd", "#636363"]
    bottom = np.zeros(len(WEATHER_STATE_ORDER))
    x_pos = np.arange(len(WEATHER_STATE_ORDER))

    for col, col_c in zip(stack_cols, stack_colors):
        vals = dt_agg[col].to_numpy()
        ax1.bar(x_pos, vals, bottom=bottom, label=col, color=col_c, width=0.6)
        bottom += vals

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["Dry", "Post\n12–24h", "Post\n0–12h", "Light\nRain", "Rain\n≥1mm"], fontsize=10.5)
    ax1.set_ylabel("Fleet Minutes / Hour (Max = 120)", fontsize=11.5, fontweight="bold")
    ax1.set_title("A. Stopping: Lockouts & Standby Dominate", fontsize=13, fontweight="bold", pad=12)
    ax1.set_ylim(0, 125)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9.5)

    y_states = WEATHER_STATE_ORDER[1:]
    y_pos = np.arange(len(y_states))
    for direction, col_c, offset, lbl in [
        ("empty", "#2b5c8f", -0.15, "Empty (Uphill)"),
        ("loaded", "#d94801", 0.15, "Loaded (Downhill)"),
    ]:
        sub = slow_df[slow_df["direction"] == direction].set_index("w_state").loc[y_states]
        ax2.errorbar(
            sub["pct_slowdown"],
            y_pos + offset,
            xerr=[sub["pct_slowdown"] - sub["ci_low"], sub["ci_high"] - sub["pct_slowdown"]],
            fmt="o",
            color=col_c,
            capsize=5,
            markersize=8,
            elinewidth=2,
            label=lbl,
        )

    ax2.axvline(0, color="#333333", linestyle="--", linewidth=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(["Post-Rain\n(12–24h)", "Post-Rain\n(0–12h)", "Light Rain\n(<1 mm/h)", "Rain ≥1mm\n(n=10–12 legs*)"], fontsize=10.5)
    ax2.set_xlabel("% Increase in Travel Time vs. Dry Baseline", fontsize=11.5, fontweight="bold")
    ax2.set_title("B. Slowing: Month-Controlled Leg Delays", fontsize=13, fontweight="bold", pad=12)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=10)

    fig.suptitle("Mechanism Decomposition: Fleet Stops Are Primary, Slower Driving Compounds Loss", fontsize=14.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_mechanism_decomposition.png", bbox_inches="tight", dpi=DPI)
    plt.close()


def plot_recovery_and_wetness(ds: pd.DataFrame) -> None:
    """Figure 3: Clock-time recovery vs. ET-driven Road Wetness Index (M_t)."""
    df = ds.copy()
    df["rec_bucket"] = pd.cut(
        df["hrs_since_rain"],
        bins=[-1, 0, 3, 6, 12, 24, 48, 10000],
        labels=["0_Raining", "1_Post_1_3h", "2_Post_4_6h", "3_Post_7_12h", "4_Post_13_24h", "5_Post_25_48h", "6_Dry_>48h"],
    )
    df["wet_bucket"] = pd.cut(
        df["wetness_mm"],
        bins=[-1, 0, 2, 5, 15, 10000],
        labels=["0_Dry", "1_Damp", "2_Wet", "3_Very_Wet", "4_Saturated"],
    )

    mod_rec = fit_clustered_ols('tonnes_est ~ C(rec_bucket, Treatment("6_Dry_>48h")) + C(hour) + C(dow) + C(month)', df)
    mod_wet = fit_clustered_ols('tonnes_est ~ C(wet_bucket, Treatment("0_Dry")) + C(hour) + C(dow) + C(month)', df)

    rec_order = ["0_Raining", "1_Post_1_3h", "2_Post_4_6h", "3_Post_7_12h", "4_Post_13_24h", "5_Post_25_48h"]
    rec_est = [mod_rec.params[f'C(rec_bucket, Treatment("6_Dry_>48h"))[T.{b}]'] for b in rec_order]
    rec_ci = [1.96 * mod_rec.bse[f'C(rec_bucket, Treatment("6_Dry_>48h"))[T.{b}]'] for b in rec_order]

    wet_order = ["1_Damp", "2_Wet", "3_Very_Wet", "4_Saturated"]
    wet_est = [mod_wet.params[f'C(wet_bucket, Treatment("0_Dry"))[T.{b}]'] for b in wet_order]
    wet_ci = [1.96 * mod_wet.bse[f'C(wet_bucket, Treatment("0_Dry"))[T.{b}]'] for b in wet_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    ax1.axhline(0, color="#333333", linestyle="--", linewidth=1.2)
    ax1.errorbar(range(len(rec_order)), rec_est, yerr=rec_ci, fmt="-o", color="#2b5c8f", capsize=5, markersize=8, linewidth=2.5)
    ax1.axvspan(-0.3, 2.3, color="#fd8d3c", alpha=0.12, label="Significant Loss (p < 0.01)")
    ax1.set_xticks(range(len(rec_order)))
    ax1.set_xticklabels(["Raining", "1–3h", "4–6h", "7–12h", "13–24h", "25–48h"], fontsize=10.5)
    ax1.set_xlabel("Hours Since Last Rain", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Adjusted Throughput Loss vs. Dry (Tonnes / Hr)", fontsize=11.5, fontweight="bold")
    ax1.set_title("A. Clock-Time Recovery (~6–12h to Baseline)", fontsize=13, fontweight="bold", pad=12)
    ax1.legend(loc="lower right", frameon=True, fontsize=9.5)

    ax2.axhline(0, color="#333333", linestyle="--", linewidth=1.2)
    ax2.bar(
        range(len(wet_order)),
        wet_est,
        yerr=wet_ci,
        capsize=6,
        color=["#9ecae1", "#6baed6", "#fd8d3c", "#d94801"],
        width=0.58,
        error_kw={"elinewidth": 2, "ecolor": "#333333"},
    )
    ax2.axvline(1.5, color="#d94801", linestyle=":", linewidth=1.8)
    ax2.text(1.58, 30, "Planner Threshold:\nM ≥ 5 mm", color="#d94801", fontsize=10, fontweight="bold", va="bottom")
    ax2.set_xticks(range(len(wet_order)))
    ax2.set_xticklabels(["Damp\n(0–2 mm)", "Wet\n(2–5 mm)", "Very Wet\n(5–15 mm)", "Saturated\n(>15 mm)"], fontsize=10.5)
    ax2.set_xlabel("Road Wetness Index: M_t = max(0, M_{t-1} + Rain - ET)", fontsize=11.5, fontweight="bold")
    ax2.set_title("B. ET-Driven Road Wetness Predicts Recovery Better", fontsize=13, fontweight="bold", pad=12)

    fig.suptitle("Post-Rain Recovery: Controlling for Hour, Day-of-Week & Month (95% Day-Clustered CIs)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_recovery_and_wetness.png", bbox_inches="tight", dpi=DPI)
    plt.close()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    data = load_mine_data()
    ds = build_hourly_panel(data, day_shift_only=True, include_downtime=False)
    legs_ds = prepare_legs(data.legs, enrich_weather(data.weather))
    legs_ds = legs_ds[legs_ds["is_day_shift"]].copy()

    plot_production_by_weather(ds)
    plot_mechanism_decomposition(ds, data.downtime, legs_ds)
    plot_recovery_and_wetness(ds)
    print(f"Exported all 3 figures ({DPI} DPI) to {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()