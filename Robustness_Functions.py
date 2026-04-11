"""
Contains functions for running various robustness checks on the main event study results
"""

# Packages
import os

import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
import pandas as pd
import plotly.graph_objects as go
from linearmodels.panel import PanelOLS

# Local imports
from Processing_Functions import *
from Analysis_Functions import *

focus_analytes = [
    "IOC_winsorized",
    "VOC_winsorized",
    "arsenic_winsorized",
    "tthm_winsorized",
]
chem_labels = {
    "IOC_winsorized": "IOC",
    "VOC_winsorized": "VOC",
    "arsenic_winsorized": "Arsenic",
    "tthm_winsorized": "TTHM",
}
_time_points = [-3, -2, -1, 1, 2, 3, 4, 5]
_all_times = [-3, -2, -1, 0, 1, 2, 3, 4, 5]


def _build_event_df(df, treat_thresh, ctrl_lo, ctrl_hi):
    df = df.copy()
    df["total_population"] = df["total_population"] / 1000
    df.sort_values(["FIPS", "sample_year"], inplace=True)
    df["PDSI_lag1"] = df.groupby("FIPS")["PDSI"].shift(1)
    df["PDSI_lag2"] = df.groupby("FIPS")["PDSI"].shift(2)
    df["Treat_year"] = np.where(
        (df["PDSI"] <= treat_thresh)
        & (df["PDSI_lag1"] <= treat_thresh)
        & (df["PDSI_lag2"] >= ctrl_lo)
        & (df["PDSI_lag2"] <= ctrl_hi),
        df["sample_year"],
        np.nan,
    )
    df["Control_year"] = np.where(
        (df["PDSI"] >= ctrl_lo)
        & (df["PDSI"] <= ctrl_hi)
        & (df["PDSI_lag1"] >= ctrl_lo)
        & (df["PDSI_lag1"] <= ctrl_hi)
        & (df["PDSI_lag2"] >= ctrl_lo)
        & (df["PDSI_lag2"] <= ctrl_hi),
        df["sample_year"],
        np.nan,
    )
    df["ref_year"] = df["Treat_year"].fillna(df["Control_year"])
    event_years = df[df["ref_year"].notna()][["FIPS", "ref_year"]].drop_duplicates()
    df = df.merge(event_years, on="FIPS", suffixes=("", "_event"))
    df["relative_year"] = df["sample_year"] - df["ref_year_event"]
    df = df[df["relative_year"].isin([-5, -4, -3, -2, -1, 0, 1, 2, 3])]
    df["ref_year"] = df["ref_year_event"]
    df = df.drop(columns=["ref_year_event"])
    df["event_id"] = df["FIPS"].astype(str) + "_" + df["ref_year"].astype(str)
    df["group"] = np.where(
        df.groupby("event_id")["Treat_year"].transform(lambda x: x.notna().any()),
        "treat",
        np.where(
            df.groupby("event_id")["Control_year"].transform(lambda x: x.notna().any()),
            "control",
            None,
        ),
    )
    df = df[df["group"].notna()]
    ever_treated = df[df["Treat_year"].notna()]["FIPS"].unique()
    df = df[
        (df["group"] == "treat")
        | ((df["group"] == "control") & (~df["FIPS"].isin(ever_treated)))
    ].copy()
    df["x_axis"] = (df["sample_year"] - df["ref_year"]).map(
        {-5: -3, -4: -2, -3: -1, -2: 0, -1: 1, 0: 2, 1: 3, 2: 4, 3: 5}
    )
    df["Treat"] = (df["group"] == "treat").astype(int)
    return df


def _build_event_df_prolonged(df, treat_thresh, ctrl_lo, ctrl_hi):
    """Like _build_event_df but requires 3 consecutive drought years."""
    df = df.copy()
    df["total_population"] = df["total_population"] / 1000
    df.sort_values(["FIPS", "sample_year"], inplace=True)
    df["PDSI_lag1"] = df.groupby("FIPS")["PDSI"].shift(1)
    df["PDSI_lag2"] = df.groupby("FIPS")["PDSI"].shift(2)
    df["PDSI_lag3"] = df.groupby("FIPS")["PDSI"].shift(3)
    df["Treat_year"] = np.where(
        (df["PDSI"] <= treat_thresh)
        & (df["PDSI_lag1"] <= treat_thresh)
        & (df["PDSI_lag2"] <= treat_thresh)
        & (df["PDSI_lag3"] >= ctrl_lo)
        & (df["PDSI_lag3"] <= ctrl_hi),
        df["sample_year"],
        np.nan,
    )
    df["Control_year"] = np.where(
        (df["PDSI"] >= ctrl_lo)
        & (df["PDSI"] <= ctrl_hi)
        & (df["PDSI_lag1"] >= ctrl_lo)
        & (df["PDSI_lag1"] <= ctrl_hi)
        & (df["PDSI_lag2"] >= ctrl_lo)
        & (df["PDSI_lag2"] <= ctrl_hi),
        df["sample_year"],
        np.nan,
    )
    df["ref_year"] = df["Treat_year"].fillna(df["Control_year"])
    event_years = df[df["ref_year"].notna()][["FIPS", "ref_year"]].drop_duplicates()
    df = df.merge(event_years, on="FIPS", suffixes=("", "_event"))
    df["relative_year"] = df["sample_year"] - df["ref_year_event"]
    df = df[df["relative_year"].isin([-5, -4, -3, -2, -1, 0, 1, 2, 3])]
    df["ref_year"] = df["ref_year_event"]
    df = df.drop(columns=["ref_year_event"])
    df["event_id"] = df["FIPS"].astype(str) + "_" + df["ref_year"].astype(str)
    df["group"] = np.where(
        df.groupby("event_id")["Treat_year"].transform(lambda x: x.notna().any()),
        "treat",
        np.where(
            df.groupby("event_id")["Control_year"].transform(lambda x: x.notna().any()),
            "control",
            None,
        ),
    )
    df = df[df["group"].notna()]
    ever_treated = df[df["Treat_year"].notna()]["FIPS"].unique()
    df = df[
        (df["group"] == "treat")
        | ((df["group"] == "control") & (~df["FIPS"].isin(ever_treated)))
    ].copy()
    df["x_axis"] = (df["sample_year"] - df["ref_year"]).map(
        {-5: -3, -4: -2, -3: -1, -2: 0, -1: 1, 0: 2, 1: 3, 2: 4, 3: 5}
    )
    df["Treat"] = (df["group"] == "treat").astype(int)
    return df


def _run_ols_no_interact(df_ev, chemical):
    panel = df_ev.set_index(["FIPS", "sample_year"]).copy()
    for t in _time_points:
        panel[f"Treat_t{t}"] = ((panel["Treat"] == 1) & (panel["x_axis"] == t)).astype(
            int
        )
    panel[f"{chemical}_ihs"] = np.log(
        panel[chemical] + np.sqrt(panel[chemical] ** 2 + 1)
    )
    exog_cols = [f"Treat_t{t}" for t in _time_points] + features
    model = PanelOLS(
        dependent=panel[f"{chemical}_ihs"],
        exog=panel[exog_cols],
        entity_effects=True,
        time_effects=True,
    )
    return model.fit(cov_type="clustered", cluster_entity=True)


def _get_coefs_and_ci(results):
    coefs = [results.params[f"Treat_t{t}"] for t in _time_points]
    errors = [results.std_errors[f"Treat_t{t}"] * 1.96 for t in _time_points]
    return (
        np.array(coefs[:3] + [0.0] + coefs[3:]),
        np.array(errors[:3] + [0.0] + errors[3:]),
    )


def _make_placebo_df(df_final, seed_state):
    np.random.set_state(seed_state)
    all_ids = df_final["event_id"].unique()
    n_treat = df_final[df_final["group"] == "treat"]["event_id"].nunique()
    placebo_ids = set(np.random.choice(all_ids, size=n_treat, replace=False))
    df_p = df_final.copy()
    df_p["Treat"] = df_p["event_id"].isin(placebo_ids).astype(int)
    return df_p


def _add_ref_lines(fig):
    """Add standard zero line, drought onset, and treatment year markers."""
    fig.add_shape(
        type="line",
        x0=-3,
        x1=5,
        y0=0,
        y1=0,
        line=dict(color="black", width=0.8, dash="dash"),
        xref="x",
        yref="y",
    )
    fig.add_shape(
        type="line",
        x0=0,
        x1=0,
        y0=0,
        y1=1,
        line=dict(color="red", width=1.5, dash="dot"),
        xref="x",
        yref="paper",
    )
    fig.add_annotation(
        x=0, y=1.05, text="Drought Onset", showarrow=False, xref="x", yref="paper"
    )
    fig.add_shape(
        type="line",
        x0=2,
        x1=2,
        y0=0,
        y1=1,
        line=dict(color="red", width=1.5, dash="dot"),
        xref="x",
        yref="paper",
    )
    fig.add_annotation(
        x=2, y=1.05, text="Treatment Year", showarrow=False, xref="x", yref="paper"
    )


def Run_All_Robustness():
    # ── Load data ─────────────────────────────────────────────────────────────────
    df_gw_final = pd.read_csv("data/final-gw-data.csv")
    df_sw_final = pd.read_csv("data/final-sw-data.csv")
    df_raw = pd.read_csv("data/upd-data.csv")
    df_raw_gw = df_raw[df_raw["gw_sw_code"] == "GW"].copy()
    df_raw_sw = df_raw[df_raw["gw_sw_code"] == "SW"].copy()

    # ── Regressions ───────────────────────────────────────────────────────────────
    print("Baseline...")
    baseline_gw = {c: _run_ols_no_interact(df_gw_final, c) for c in focus_analytes}
    baseline_sw = {c: _run_ols_no_interact(df_sw_final, c) for c in focus_analytes}

    print("Strict threshold (treat ≤ -4, ctrl ∈ [-2, 2])...")
    strict_gw = {
        c: _run_ols_no_interact(_build_event_df(df_raw_gw, -4, -2, 2), c)
        for c in focus_analytes
    }
    strict_sw = {
        c: _run_ols_no_interact(_build_event_df(df_raw_sw, -4, -2, 2), c)
        for c in focus_analytes
    }

    print("Strong control (treat ≤ -3, ctrl ∈ [-1, 1])...")
    strong_gw = {
        c: _run_ols_no_interact(_build_event_df(df_raw_gw, -3, -1, 1), c)
        for c in focus_analytes
    }
    strong_sw = {
        c: _run_ols_no_interact(_build_event_df(df_raw_sw, -3, -1, 1), c)
        for c in focus_analytes
    }

    print("Prolonged drought (treat ≤ -3 for 3 consecutive yrs, ctrl ∈ [-2, 2])...")
    prolonged_gw = {
        c: _run_ols_no_interact(_build_event_df_prolonged(df_raw_gw, -3, -2, 2), c)
        for c in focus_analytes
    }
    prolonged_sw = {
        c: _run_ols_no_interact(_build_event_df_prolonged(df_raw_sw, -3, -2, 2), c)
        for c in focus_analytes
    }

    print("Strict + strong control (treat ≤ -4, ctrl ∈ [-1, 1])...")
    strict_strong_gw = {
        c: _run_ols_no_interact(_build_event_df(df_raw_gw, -4, -1, 1), c)
        for c in focus_analytes
    }
    strict_strong_sw = {
        c: _run_ols_no_interact(_build_event_df(df_raw_sw, -4, -1, 1), c)
        for c in focus_analytes
    }

    print("Placebo...")
    np.random.seed(3202026)
    _seed_gw = np.random.get_state()
    placebo_gw = {
        c: _run_ols_no_interact(_make_placebo_df(df_gw_final, _seed_gw), c)
        for c in focus_analytes
    }
    np.random.seed(3202026)
    _seed_sw = np.random.get_state()
    placebo_sw = {
        c: _run_ols_no_interact(_make_placebo_df(df_sw_final, _seed_sw), c)
        for c in focus_analytes
    }

    print("All regressions complete.")

    return {
        "baseline_gw": baseline_gw,
        "baseline_sw": baseline_sw,
        "strict_gw": strict_gw,
        "strict_sw": strict_sw,
        "strong_gw": strong_gw,
        "strong_sw": strong_sw,
        "prolonged_gw": prolonged_gw,
        "prolonged_sw": prolonged_sw,
        "strict_strong_gw": strict_strong_gw,
        "strict_strong_sw": strict_strong_sw,
        "placebo_gw": placebo_gw,
        "placebo_sw": placebo_sw,
    }

def show_all_robustness_results(results=None):

    if results is None:
        results = Run_All_Robustness()

    baseline_gw = results["baseline_gw"]
    baseline_sw = results["baseline_sw"]
    strict_gw = results["strict_gw"]
    strict_sw = results["strict_sw"]
    strong_gw = results["strong_gw"]
    strong_sw = results["strong_sw"]
    prolonged_gw = results["prolonged_gw"]
    prolonged_sw = results["prolonged_sw"]
    strict_strong_gw = results["strict_strong_gw"]
    strict_strong_sw = results["strict_strong_sw"]
    placebo_gw = results["placebo_gw"]
    placebo_sw = results["placebo_sw"]

    BASELINE_COLOR = "#4E79A7"
    OFFSET = 0.12

    _checks = [
        {
            "short": "Strict Threshold",
            "subtitle": "treat ≤ −4,  ctrl ∈ [−2, 2]",
            "gw": strict_gw,
            "sw": strict_sw,
            "color": "#d62728",
            "marker": "s",
        },
        {
            "short": "Strong Control",
            "subtitle": "treat ≤ −3,  ctrl ∈ [−1, 1]",
            "gw": strong_gw,
            "sw": strong_sw,
            "color": "#2ca02c",
            "marker": "^",
        },
        {
            "short": "Prolonged Drought",
            "subtitle": "treat ≤ −3 for 3 consecutive yrs,  ctrl ∈ [−2, 2]",
            "gw": prolonged_gw,
            "sw": prolonged_sw,
            "color": "#9467bd",
            "marker": "P",
        },
        {
            "short": "Strict + Strong Ctrl",
            "subtitle": "treat ≤ −4,  ctrl ∈ [−1, 1]",
            "gw": strict_strong_gw,
            "sw": strict_strong_sw,
            "color": "#e377c2",
            "marker": "X",
        },
        {
            "short": "Placebo",
            "subtitle": "random treatment assignment",
            "gw": placebo_gw,
            "sw": placebo_sw,
            "color": "#7f7f7f",
            "marker": "D",
        },
    ]

    for chem in focus_analytes:
        fig, axes = plt.subplots(5, 2, figsize=(12, 18))
        fig.suptitle(chem_labels[chem], fontsize=18, fontweight="bold", y=1.01)

        for row, chk in enumerate(_checks):
            for col, (water_label, base_dict, alt_dict) in enumerate(
                [
                    ("Groundwater (GW)", baseline_gw, chk["gw"]),
                    ("Surface Water (SW)", baseline_sw, chk["sw"]),
                ]
            ):
                ax = axes[row, col]
                base_c, base_e = _get_coefs_and_ci(base_dict[chem])
                alt_c, alt_e = _get_coefs_and_ci(alt_dict[chem])

                x_base = np.array(_all_times) - OFFSET
                x_alt = np.array(_all_times) + OFFSET

                ax.errorbar(
                    x_base,
                    base_c,
                    yerr=base_e,
                    fmt="o-",
                    color=BASELINE_COLOR,
                    linewidth=2,
                    markersize=4,
                    capsize=3,
                    capthick=1.2,
                    label="Baseline",
                    zorder=3,
                )
                ax.errorbar(
                    x_alt,
                    alt_c,
                    yerr=alt_e,
                    fmt=f"{chk['marker']}--",
                    color=chk["color"],
                    linewidth=2,
                    markersize=4,
                    capsize=3,
                    capthick=1.2,
                    label=chk["short"],
                    zorder=3,
                )

                ax.axhline(0, color="black", linewidth=0.8, linestyle="--", zorder=1)
                ax.axvline(
                    0, color="firebrick", linewidth=1, linestyle=":", alpha=0.7, zorder=2
                )
                ax.axvline(
                    2, color="firebrick", linewidth=1, linestyle=":", alpha=0.7, zorder=2
                )

                trans = blended_transform_factory(ax.transData, ax.transAxes)
                ax.text(
                    0,
                    1.01,
                    "Drought\nOnset",
                    transform=trans,
                    fontsize=7,
                    color="firebrick",
                    ha="center",
                    va="bottom",
                )
                ax.text(
                    2,
                    1.01,
                    "Treatment\nYear",
                    transform=trans,
                    fontsize=7,
                    color="firebrick",
                    ha="center",
                    va="bottom",
                )

                ax.set_xticks(_all_times)
                ax.set_xlim(-3.7, 5.7)
                ax.set_xlabel("Event Time", fontsize=11)
                if col == 0:
                    ax.set_ylabel("Coefficient (IHS)", fontsize=11)
                ax.set_title(
                    f"{water_label} — {chk['short']}\n({chk['subtitle']})",
                    fontsize=10,
                    fontweight="bold",
                )
                ax.legend(fontsize=9, framealpha=0.7, loc="best")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.tick_params(labelsize=10)

        plt.tight_layout()
        plt.show()

def Generate_Placebo_Figures(results, save_dir=None):

    if results is None:
        results = Run_All_Robustness()

    baseline_gw = results["baseline_gw"]
    baseline_sw = results["baseline_sw"]
    placebo_gw = results["placebo_gw"]
    placebo_sw = results["placebo_sw"]

    BASELINE_COLOR = "#4E79A7"
    PLACEBO_COLOR = "#7f7f7f"
    OFFSET = 0.1
    _LEGEND_H = dict(orientation="h", x=0.5, xanchor="center", y=-0.2, yanchor="top")
    _LAYOUT = dict(
        xaxis=dict(title="Time", tickvals=_all_times),
        font=dict(family="Times New Roman", size=18),
        margin=dict(t=40, r=30, b=80),
        template="plotly_white",
        height=500,
        width=700,
        legend=_LEGEND_H,
    )

    for chem in focus_analytes:
        chem_name = chem_labels[chem]
        chem_file = chem.replace("_winsorized", "")
        full_save_dir = f"{save_dir}/{chem_file}"
        os.makedirs(full_save_dir, exist_ok=True)

        for gw_or_sw in ["GW", "SW"]:
            water_label = "Groundwater (GW)" if gw_or_sw == "GW" else "Surface Water (SW)"
            base_res = baseline_gw[chem] if gw_or_sw == "GW" else baseline_sw[chem]
            alt_res = placebo_gw[chem] if gw_or_sw == "GW" else placebo_sw[chem]

            base_c, base_e = _get_coefs_and_ci(base_res)
            alt_c, alt_e = _get_coefs_and_ci(alt_res)

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=[t - OFFSET for t in _all_times],
                    y=list(base_c),
                    mode="lines+markers",
                    name="Baseline",
                    line=dict(color=BASELINE_COLOR, width=3),
                    error_y=dict(
                        type="data", array=list(base_e), visible=True, color=BASELINE_COLOR
                    ),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[t + OFFSET for t in _all_times],
                    y=list(alt_c),
                    mode="lines+markers",
                    name="Placebo",
                    line=dict(color=PLACEBO_COLOR, width=3, dash="dash"),
                    error_y=dict(
                        type="data", array=list(alt_e), visible=True, color=PLACEBO_COLOR
                    ),
                )
            )
            _add_ref_lines(fig)
            fig.update_layout(
                yaxis=dict(title="Coefficient", range=[-0.15, 0.15]), **_LAYOUT
            )
            
            if save_dir is not None:
                save_path = f"{full_save_dir}/placebo_robust_{chem_file}_{gw_or_sw}.png"
                fig.write_image(save_path, scale=3)

            print(f"Placebo: {chem_name} — {water_label}")
            fig.show()

def Generate_StrictStrong_Figures(results, save_dir=None):

    if results is None:
        results = Run_All_Robustness()

    baseline_gw = results["baseline_gw"]
    baseline_sw = results["baseline_sw"]
    strict_gw = results["strict_gw"]
    strict_sw = results["strict_sw"]
    strong_gw = results["strong_gw"]
    strong_sw = results["strong_sw"]

    BASELINE_COLOR = "#4E79A7"
    STRICT_COLOR = "#d62728"
    STRONG_COLOR = "#2ca02c"
    OFFSET = 0.1
    _LEGEND_H = dict(orientation="h", x=0.5, xanchor="center", y=-0.2, yanchor="top")
    _LAYOUT = dict(
        xaxis=dict(title="Time", tickvals=_all_times),
        font=dict(family="Times New Roman", size=18),
        margin=dict(t=40, r=30, b=80),
        template="plotly_white",
        height=500,
        width=700,
        legend=_LEGEND_H,
    )

    for chem in focus_analytes:
        chem_name = chem_labels[chem]
        chem_file = chem.replace("_winsorized", "")
        full_save_dir = f"{save_dir}/{chem_file}"
        os.makedirs(full_save_dir, exist_ok=True)

        for water_label, base_res, strict_res, strong_res in [
            ("Groundwater (GW)", baseline_gw[chem], strict_gw[chem], strong_gw[chem]),
            ("Surface Water (SW)", baseline_sw[chem], strict_sw[chem], strong_sw[chem]),
        ]:
            gw_sw = "GW" if "Ground" in water_label else "SW"

            base_c, base_e = _get_coefs_and_ci(base_res)
            strict_c, strict_e = _get_coefs_and_ci(strict_res)
            strong_c, strong_e = _get_coefs_and_ci(strong_res)

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=[t - OFFSET for t in _all_times],
                    y=list(strict_c),
                    mode="lines+markers",
                    name="Strict Treat (PDSI \u2264 -4)",
                    legendrank=2,
                    line=dict(color=STRICT_COLOR, width=2, dash="dash"),
                    marker=dict(symbol="square", size=7),
                    error_y=dict(
                        type="data", array=list(strict_e), visible=True, color=STRICT_COLOR
                    ),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=_all_times,
                    y=list(base_c),
                    mode="lines+markers",
                    name="Baseline",
                    legendrank=1,
                    line=dict(color=BASELINE_COLOR, width=4, dash="solid"),
                    marker=dict(symbol="circle", size=7),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[t + OFFSET for t in _all_times],
                    y=list(strong_c),
                    mode="lines+markers",
                    name="Strong Ctrl (PDSI in [-1, 1])",
                    legendrank=3,
                    line=dict(color=STRONG_COLOR, width=2, dash="dot"),
                    marker=dict(symbol="triangle-up", size=8),
                    error_y=dict(
                        type="data", array=list(strong_e), visible=True, color=STRONG_COLOR
                    ),
                )
            )
            _add_ref_lines(fig)
            fig.update_layout(
                yaxis=dict(title="Coefficient", range=[-0.3, 0.3]),
                **_LAYOUT,
            )
            
            if save_dir is not None:
                save_path = f"{full_save_dir}/strict_strong_combined_{chem_file}_{gw_sw}.png"
                fig.write_image(save_path, scale=3)

            print(f"Strict + Strong: {chem_name} — {water_label}")
            fig.show()