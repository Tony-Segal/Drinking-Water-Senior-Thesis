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


def _build_event_df(df, treat_thresh, ctrl_lo, ctrl_hi, n_drought_years=2):
    """Classify county-years as treat/control events using PDSI thresholds.

    Treatment: PDSI <= treat_thresh for n_drought_years consecutive years,
    preceded by a normal year (ctrl_lo <= PDSI_lag{n_drought_years} <= ctrl_hi).
    Control: PDSI stays within [ctrl_lo, ctrl_hi] for three consecutive years.
    Counties ever treated are excluded from the control group (clean controls).
    Returns a balanced event-window DataFrame ready for PanelOLS.

    n_drought_years: number of consecutive drought years required (default 2).
                     Pass 3 for the prolonged-drought robustness specification.
    """

    df = df.copy()
    df["total_population"] = df["total_population"] / 1000
    df.sort_values(["FIPS", "sample_year"], inplace=True)

    # Compute PDSI lags up to n_drought_years (control always needs at least lag 2)
    for i in range(1, n_drought_years + 1):
        df[f"PDSI_lag{i}"] = df.groupby("FIPS")["PDSI"].shift(i)

    # Find treat events: n_drought_years consecutive below-threshold years preceded by normal year
    treat_mask = df["PDSI"] <= treat_thresh
    for i in range(1, n_drought_years):
        treat_mask &= df[f"PDSI_lag{i}"] <= treat_thresh
    normal_lag = f"PDSI_lag{n_drought_years}"
    treat_mask &= (df[normal_lag] >= ctrl_lo) & (df[normal_lag] <= ctrl_hi)
    df["Treat_year"] = np.where(treat_mask, df["sample_year"], np.nan)

    # Find control events: always requires 3 consecutive normal years (lags 1 and 2)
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
    
    # Find years around each event
    df["ref_year"] = df["Treat_year"].fillna(df["Control_year"])
    event_years = df[df["ref_year"].notna()][["FIPS", "ref_year"]].drop_duplicates()
    df = df.merge(event_years, on="FIPS", suffixes=("", "_event"))
    df["relative_year"] = df["sample_year"] - df["ref_year_event"]
    
    # Keep only the 9-year event window around each event
    df = df[df["relative_year"].isin([-5, -4, -3, -2, -1, 0, 1, 2, 3])]
    df["ref_year"] = df["ref_year_event"]
    df = df.drop(columns=["ref_year_event"])
   
    # create unique event ids
    df["event_id"] = df["FIPS"].astype(str) + "_" + df["ref_year"].astype(str)
    
    # define treat/control groups based on event year classification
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

    # Exclude counties that were ever treated from the control group (clean controls)
    ever_treated = df[df["Treat_year"].notna()]["FIPS"].unique()
    df = df[
        (df["group"] == "treat")
        | ((df["group"] == "control") & (~df["FIPS"].isin(ever_treated)))
    ].copy()

    # Remap relative years so that x_axis=0 is the pre-treatment reference period
    df["x_axis"] = (df["sample_year"] - df["ref_year"]).map(
        {-5: -3, -4: -2, -3: -1, -2: 0, -1: 1, 0: 2, 1: 3, 2: 4, 3: 5}
    )
    df["Treat"] = (df["group"] == "treat").astype(int)
    
    return df



def _run_ols_no_interact(df_ev, chemical):
    """Fit a two-way FE PanelOLS event study without interaction terms.

    Used for all robustness specifications where only the main treatment effect
    is estimated. Returns fitted results with entity-clustered standard errors.
    """
    panel = df_ev.set_index(["FIPS", "sample_year"]).copy()
    # t=0 is the omitted reference period; indicators are created for all other periods
    for t in _time_points:
        panel[f"Treat_t{t}"] = ((panel["Treat"] == 1) & (panel["x_axis"] == t)).astype(
            int
        )

    # IHS transform handles zeros better than log while approximating log for large values
    panel[f"{chemical}_ihs"] = np.log(
        panel[chemical] + np.sqrt(panel[chemical] ** 2 + 1)
    )

    exog_cols = [f"Treat_t{t}" for t in _time_points] + features

    model = PanelOLS( # run panel regression
        dependent=panel[f"{chemical}_ihs"],
        exog=panel[exog_cols],
        entity_effects=True,
        time_effects=True,
    )

    return model.fit(cov_type="clustered", cluster_entity=True)


def _get_coefs_and_ci(results):
    """Extract event-study coefficients and 95% CI half-widths from fitted results.

    Returns two numpy arrays (coefs, errors), each length 9 with a zero spliced
    at position 3 for the omitted t=0 reference period.
    """
    coefs = [results.params[f"Treat_t{t}"] for t in _time_points]
    errors = [results.std_errors[f"Treat_t{t}"] * 1.96 for t in _time_points]
    return (
        np.array(coefs[:3] + [0.0] + coefs[3:]),
        np.array(errors[:3] + [0.0] + errors[3:]),
    )


def _make_placebo_df(df_final, seed_state):
    """Randomly reassign treatment to a placebo group of the same size.

    Restores a saved numpy random state before drawing so that placebo draws
    are reproducible across GW and SW calls when seeded identically.
    Returns a copy of df_final with the Treat column replaced by the placebo indicator.
    """
    np.random.set_state(seed_state)
    all_ids = df_final["event_id"].unique()

    # Draw the same number of placebo events as real treated events
    n_treat = df_final[df_final["group"] == "treat"]["event_id"].nunique()
    placebo_ids = set(np.random.choice(all_ids, size=n_treat, replace=False))

    df_p = df_final.copy()
    df_p["Treat"] = df_p["event_id"].isin(placebo_ids).astype(int) # reassign treatment
    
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
    """Run all robustness-check regressions and return results in a dictionary.

    Specifications included:
      - Baseline (from pre-built final datasets)
      - Strict threshold: treat <= -4, ctrl in [-2, 2]
      - Strong control: treat <= -3, ctrl in [-1, 1]
      - Prolonged drought: treat <= -3 for 3 consecutive years, ctrl in [-2, 2]
      - Strict + strong control: treat <= -4, ctrl in [-1, 1]
      - Placebo: random treatment assignment (seed 3202026)

    Returns a dict keyed by e.g. "baseline_gw", "strict_sw", "placebo_gw", etc.
    """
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
        c: _run_ols_no_interact(_build_event_df(df_raw_gw, -3, -2, 2, n_drought_years=3), c)
        for c in focus_analytes
    }
    prolonged_sw = {
        c: _run_ols_no_interact(_build_event_df(df_raw_sw, -3, -2, 2, n_drought_years=3), c)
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
    # Reset the seed before each draw so GW and SW placebo groups are drawn identically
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
    """Plot all robustness checks as a 5×2 matplotlib grid for each chemical.

    Each row is one robustness specification; columns are GW and SW.
    Baseline coefficients are shown in blue; the alternative spec is overlaid
    with a distinct color and marker. Calls Run_All_Robustness() if results
    are not provided.
    """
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

    # loop through chemicals
    for chem in focus_analytes:
        fig, axes = plt.subplots(5, 2, figsize=(12, 18))
        fig.suptitle(chem_labels[chem], fontsize=18, fontweight="bold", y=1.01)

        # loop through robustness checks and GW/SW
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
    """Generate and optionally save placebo vs. baseline event study figures.

    Produces one Plotly figure per chemical per water source (GW/SW), overlaying
    the baseline treatment effect against the placebo (random assignment) estimate.
    If save_dir is provided, figures are saved as PNGs under save_dir/<chemical>/.
    """
    if results is None:
        results = Run_All_Robustness()

    # Extract relevant results
    baseline_gw = results["baseline_gw"]
    baseline_sw = results["baseline_sw"]
    placebo_gw = results["placebo_gw"]
    placebo_sw = results["placebo_sw"]

    # Establish figure settings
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
        # Establish save directory for each chemical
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

            # Construct figure with Plotly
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
            
            # Save figure
            if save_dir is not None:
                save_path = f"{full_save_dir}/placebo_robust_{chem_file}_{gw_or_sw}.png"
                fig.write_image(save_path, scale=3)

            print(f"Placebo: {chem_name} — {water_label}")
            fig.show()


def Generate_StrictStrong_Figures(results, save_dir=None):
    """Generate and optionally save strict-threshold and strong-control figures.

    Produces one Plotly figure per chemical per water source (GW/SW), overlaying
    three series: baseline, strict treatment threshold (PDSI <= -4), and strong
    control window (PDSI in [-1, 1]). If save_dir is provided, figures are saved
    as PNGs under save_dir/<chemical>/.
    """
    if results is None:
        results = Run_All_Robustness()

    # Extract relevant results
    baseline_gw = results["baseline_gw"]
    baseline_sw = results["baseline_sw"]
    strict_gw = results["strict_gw"]
    strict_sw = results["strict_sw"]
    strong_gw = results["strong_gw"]
    strong_sw = results["strong_sw"]

    # Figure Settings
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
        # Establish save directory for each chemical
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

            # Construct figure with Plotly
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
            
            # Save figure
            if save_dir is not None:
                save_path = f"{full_save_dir}/strict_strong_combined_{chem_file}_{gw_sw}.png"
                fig.write_image(save_path, scale=3)

            print(f"Strict + Strong: {chem_name} — {water_label}")
            fig.show()