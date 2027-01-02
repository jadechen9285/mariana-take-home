from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path("data/raw")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["figure.dpi"] = 150


def load_data():
    weather = (
        pd.read_csv(DATA_DIR / "weather_hourly.csv", parse_dates=["hour_start"])
        .sort_values("hour_start")
        .reset_index(drop=True)
    )
    cycles = pd.read_csv(DATA_DIR / "haul_cycles.csv", parse_dates=["cycle_end"])
    legs = pd.read_csv(DATA_DIR / "haul_legs.csv", parse_dates=["leg_start"])
    downtime = pd.read_csv(DATA_DIR / "truck_downtime.csv", parse_dates=["start", "end"])
    return weather, cycles, legs, downtime


def main():
    weather, cycles, legs, downtime = load_data()

    # Weather features
    weather["rain_12h"] = weather["rain_mm"].rolling(12, min_periods=1).sum()
    weather["rain_24h"] = weather["rain_mm"].rolling(24, min_periods=1).sum()

    def classify_weather(row):
        if row["rain_mm"] >= 1.0:
            return "4_Rain_>=1mm"
        elif row["rain_mm"] > 0:
            return "3_Light_Rain_<1mm"
        elif row["rain_12h"] > 0:
            return "2_Post_Rain_0_12h"
        elif row["rain_24h"] > 0:
            return "1_Post_Rain_12_24h"
        return "0_Strictly_Dry"

    weather["w_state"] = weather.apply(classify_weather, axis=1)
    weather["is_day_shift"] = weather["hour_start"].dt.hour.between(7, 16)
    weather["hour"] = weather["hour_start"].dt.hour
    weather["dow"] = weather["hour_start"].dt.dayofweek
    weather["month"] = weather["hour_start"].dt.to_period("M").astype(str)
    weather["day"] = weather["hour_start"].dt.date

    # Water-balance road wetness index M_t
    m = np.zeros(len(weather))
    rain, et = weather["rain_mm"].values, weather["evapotranspiration_mm"].values
    for i in range(len(weather)):
        m[i] = max(0.0, (m[i - 1] if i > 0 else 0.0) + rain[i] - 1.0 * et[i])
    weather["wetness_mm"] = m

    # Hours since rain
    hrs_since, last_idx = [], None
    for i, r in enumerate(rain):
        if r > 0:
            last_idx = i
            hrs_since.append(0)
        else:
            hrs_since.append(999 if last_idx is None else i - last_idx)
    weather["hrs_since_rain"] = hrs_since

    # Cycles aligned by midpoint
    cycles["cycle_mid"] = cycles["cycle_end"] - pd.to_timedelta(cycles["total_s"] / 2.0, unit="s")
    cycles["hour_start"] = cycles["cycle_mid"].dt.floor("h")
    med_payload = cycles.loc[cycles["payload_t"] > 0, "payload_t"].median()
    cycles["tonnes_est"] = cycles["payload_t"].replace(0, np.nan).fillna(med_payload)

    hr_cycles = cycles.groupby("hour_start").agg(
        n_cycles=("total_s", "count"),
        tonnes_est=("tonnes_est", "sum"),
    ).reset_index()

    panel = weather.merge(hr_cycles, on="hour_start", how="left")
    panel[["n_cycles", "tonnes_est"]] = panel[["n_cycles", "tonnes_est"]].fillna(0)
    ds = panel[panel["is_day_shift"]].copy()

    states_order = [
        "0_Strictly_Dry",
        "1_Post_Rain_12_24h",
        "2_Post_Rain_0_12h",
        "3_Light_Rain_<1mm",
        "4_Rain_>=1mm",
    ]

    # --- FIGURE 1 ---
    state_labels = [
        "Strictly Dry\n(0mm in 24h)",
        "Post-Rain\n(12–24h)",
        "Post-Rain\n(0–12h)",
        "Light Rain\n(<1 mm/h)",
        "Mod/Heavy Rain\n(≥1 mm/h)",
    ]
    mod_f1 = smf.ols("tonnes_est ~ C(w_state) - 1", data=ds).fit(
        cov_type="cluster", cov_kwds={"groups": ds["day"]}
    )
    means = [mod_f1.params[f"C(w_state)[{s}]"] for s in states_order]
    cis = [1.96 * mod_f1.bse[f"C(w_state)[{s}]"] for s in states_order]
    n_hrs = [(ds["w_state"] == s).sum() for s in states_order]
    dry_mean = means[0]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(
        range(len(states_order)), means, yerr=cis, capsize=6,
        color=["#2b5c8f", "#6baed6", "#9ecae1", "#fd8d3c", "#d94801"],
        width=0.62, error_kw={"elinewidth": 2, "ecolor": "#333333"},
    )
    ax.axhline(dry_mean, color="#2b5c8f", linestyle="--", linewidth=1.2, alpha=0.6)
    for i, (m_val, ci_val, nh) in enumerate(zip(means, cis, n_hrs)):
        pct_diff = (m_val / dry_mean - 1) * 100
        txt = f"{m_val:.0f} t/hr" if i == 0 else f"{m_val:.0f} t/hr\n({pct_diff:+.0f}%)"
        ax.text(i, m_val + ci_val + 22, txt, ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.text(i, -65, f"n={nh}h", ha="center", va="top", fontsize=9.5, color="#555555")

    ax.set_xticks(range(len(states_order)))
    ax.set_xticklabels(state_labels, fontsize=11)
    ax.set_ylabel("Mean Haulage Throughput (Tonnes / Hour)", fontsize=12, fontweight="bold")
    ax.set_title("Day-Shift Production Plummets During Rain and Lingers for 12+ Hours", fontsize=14, fontweight="bold", pad=16)
    ax.set_ylim(0, 920)
    ax.tick_params(axis="x", pad=22)
    fig.text(0.01, -0.02, "Note: Day Shift (07:00–16:59), Jun 2–Oct 27, 2025. Cycles aligned by midpoint. Error bars = 95% CIs clustered by calendar day.", fontsize=9, color="#555555")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_production_by_weather.png", bbox_inches="tight", dpi=200)
    plt.close()

    # --- FIGURE 2 ---
    dt_cutoff = pd.Timestamp("2025-10-22 10:00:00")
    dt = downtime[(downtime["end"] > downtime["start"]) & (downtime["start"] < dt_cutoff)].copy()
    dt["end"] = dt["end"].clip(upper=dt_cutoff)

    records = []
    for row in dt.itertuples(index=False):
        curr = row.start.floor("h")
        while curr < row.end:
            nxt = curr + pd.Timedelta(hours=1)
            ov = (min(row.end, nxt) - max(row.start, curr)).total_seconds()
            if ov > 0:
                cat = (
                    "OPS_DOWN: Lockout"
                    if (row.status == "OPS_DOWN" and row.reason == "Zone: Site/user lockout")
                    else ("OPS_DOWN: Other" if row.status == "OPS_DOWN" else row.status)
                )
                records.append((curr, cat, ov / 60.0))
            curr = nxt

    dt_hr = pd.DataFrame(records, columns=["hour_start", "cat", "mins"])
    dt_piv = dt_hr.pivot_table(index="hour_start", columns="cat", values="mins", aggfunc="sum", fill_value=0).reset_index()
    ds_dt = ds[ds["hour_start"] < dt_cutoff].merge(dt_piv, on="hour_start", how="left")
    cats = ["OPS_DOWN: Lockout", "OPS_DOWN: Other", "STANDBY", "MECH_DOWN"]
    for c in cats:
        ds_dt[c] = ds_dt[c].fillna(0)
    ds_dt["Active / Unlogged"] = (120.0 - ds_dt[cats].sum(axis=1)).clip(lower=0)
    dt_agg = ds_dt.groupby("w_state")[["Active / Unlogged"] + cats].mean().reindex(states_order)

    legs_clean = legs[legs["baseline_s"].between(1, 600)].copy()
    legs_clean["hour_start"] = legs_clean["leg_start"].dt.floor("h")
    legs_clean = legs_clean.merge(weather[["hour_start", "w_state", "month", "is_day_shift", "day"]], on="hour_start", how="left")
    legs_clean["log_ratio"] = np.log(legs_clean["travel_s"] / legs_clean["baseline_s"])
    ds_legs = legs_clean[legs_clean["is_day_shift"]].copy()

    slow_res = []
    for direction in ["empty", "loaded"]:
        sub = ds_legs[ds_legs["direction"] == direction]
        mod = smf.ols("log_ratio ~ C(w_state) + C(month) + C(truck)", data=sub).fit(
            cov_type="cluster", cov_kwds={"groups": sub["day"]}
        )
        for s in states_order[1:]:
            c, se = mod.params[f"C(w_state)[T.{s}]"], mod.bse[f"C(w_state)[T.{s}]"]
            pct = (np.exp(c) - 1) * 100
            slow_res.append({
                "direction": direction, "w_state": s, "pct": pct,
                "err_lo": pct - (np.exp(c - 1.96 * se) - 1) * 100,
                "err_hi": (np.exp(c + 1.96 * se) - 1) * 100 - pct,
            })
    slow_df = pd.DataFrame(slow_res)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.15, 1]})
    stack_cols = ["Active / Unlogged", "OPS_DOWN: Lockout", "OPS_DOWN: Other", "STANDBY", "MECH_DOWN"]
    stack_colors = ["#2b5c8f", "#d94801", "#fd8d3c", "#bdbdbd", "#636363"]
    bottom = np.zeros(len(states_order))
    for col, col_c in zip(stack_cols, stack_colors):
        vals = dt_agg[col].values
        ax1.bar(np.arange(len(states_order)), vals, bottom=bottom, label=col, color=col_c, width=0.6)
        bottom += vals

    ax1.set_xticks(np.arange(len(states_order)))
    ax1.set_xticklabels(["Dry", "Post\n12–24h", "Post\n0–12h", "Light\nRain", "Rain\n≥1mm"], fontsize=10.5)
    ax1.set_ylabel("Fleet Minutes / Hour (Max = 120)", fontsize=11.5, fontweight="bold")
    ax1.set_title("A. Stopping: Lockouts & Standby Dominate", fontsize=13, fontweight="bold", pad=12)
    ax1.set_ylim(0, 125)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9.5)

    y_states = states_order[1:]
    y_pos = np.arange(len(y_states))
    for direction, col_c, offset, lbl in [("empty", "#2b5c8f", -0.15, "Empty (Uphill)"), ("loaded", "#d94801", 0.15, "Loaded (Downhill)")]:
        sub = slow_df[slow_df["direction"] == direction].set_index("w_state").loc[y_states]
        ax2.errorbar(sub["pct"], y_pos + offset, xerr=[sub["err_lo"], sub["err_hi"]], fmt="o", color=col_c, capsize=5, markersize=8, elinewidth=2, label=lbl)

    ax2.axvline(0, color="#333333", linestyle="--", linewidth=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(["Post-Rain\n(12–24h)", "Post-Rain\n(0–12h)", "Light Rain\n(<1 mm/h)", "Rain ≥1mm\n(n=10–12 legs*)"], fontsize=10.5)
    ax2.set_xlabel("% Increase in Travel Time vs. Dry Baseline", fontsize=11.5, fontweight="bold")
    ax2.set_title("B. Slowing: Month-Controlled Leg Delays", fontsize=13, fontweight="bold", pad=12)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=10)
    fig.suptitle("Mechanism Decomposition: Fleet Stops Are Primary, Slower Driving Compounds Loss", fontsize=14.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_mechanism_decomposition.png", bbox_inches="tight", dpi=200)
    plt.close()

    # --- FIGURE 3 ---
    def bucket_recovery(h):
        if h == 0: return "0_Raining"
        elif h <= 3: return "1_Post_1_3h"
        elif h <= 6: return "2_Post_4_6h"
        elif h <= 12: return "3_Post_7_12h"
        elif h <= 24: return "4_Post_13_24h"
        elif h <= 48: return "5_Post_25_48h"
        return "6_Dry_>48h"

    def bucket_wetness(m_val):
        if m_val == 0: return "0_Dry"
        elif m_val < 2: return "1_Damp"
        elif m_val < 5: return "2_Wet"
        elif m_val < 15: return "3_Very_Wet"
        return "4_Saturated"

    ds["rec_bucket"] = ds["hrs_since_rain"].apply(bucket_recovery)
    ds["wet_bucket"] = ds["wetness_mm"].apply(bucket_wetness)

    mod_rec = smf.ols('tonnes_est ~ C(rec_bucket, Treatment("6_Dry_>48h")) + C(hour) + C(dow) + C(month)', data=ds).fit(
        cov_type="cluster", cov_kwds={"groups": ds["day"]}
    )
    mod_wet = smf.ols('tonnes_est ~ C(wet_bucket, Treatment("0_Dry")) + C(hour) + C(dow) + C(month)', data=ds).fit(
        cov_type="cluster", cov_kwds={"groups": ds["day"]}
    )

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
    ax2.bar(range(len(wet_order)), wet_est, yerr=wet_ci, capsize=6, color=["#9ecae1", "#6baed6", "#fd8d3c", "#d94801"], width=0.58, error_kw={"elinewidth": 2, "ecolor": "#333333"})
    ax2.axvline(1.5, color="#d94801", linestyle=":", linewidth=1.8)
    ax2.text(1.58, 30, "Planner Threshold:\nM ≥ 5 mm", color="#d94801", fontsize=10, fontweight="bold", va="bottom")
    ax2.set_xticks(range(len(wet_order)))
    ax2.set_xticklabels(["Damp\n(0–2 mm)", "Wet\n(2–5 mm)", "Very Wet\n(5–15 mm)", "Saturated\n(>15 mm)"], fontsize=10.5)
    ax2.set_xlabel("Road Wetness Index: M_t = max(0, M_{t-1} + Rain - ET)", fontsize=11.5, fontweight="bold")
    ax2.set_title("B. ET-Driven Road Wetness Predicts Recovery Better", fontsize=13, fontweight="bold", pad=12)

    fig.suptitle("Post-Rain Recovery: Controlling for Hour, Day-of-Week & Month (95% Day-Clustered CIs)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_recovery_and_wetness.png", bbox_inches="tight", dpi=200)
    plt.close()

    print(f"Exported all 3 figures to {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()