import os
import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS
from pyparsing import col
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import warnings
from linearmodels.panel.model import MissingValueWarning

warnings.filterwarnings("ignore", category=MissingValueWarning)

analytes = [
    "IOC_winsorized",
    "SOC_winsorized",
    "VOC_winsorized",
    "arsenic_winsorized",
    "copper_winsorized",
    "haa5_winsorized",
    "lead_winsorized",
    "nitrate_winsorized",
    "tthm_winsorized",
]
features = [
    "total_population",
    "hispanic_latino_pop_prop",
    "black_pop_prop",
    "bachelors_or_higher",
    "median_household_income",
]


_INTERACTION_MAP = {
    "latino": ("hispanic_latino_pop_prop", "hispanic_latino_pop_prop"),
    "black": ("black_pop_prop", "black_pop_prop"),
    "income": ("median_household_income", "median_household_income"),
}


def plot_event_study_dropdown(all_results, analytes, df, gw_or_sw, y_range=None, save_path=None):
    """Plot event study coefficients with a chemical dropdown. Interaction terms
    are auto-detected from model params; if present, both main and interaction
    series are shown with 95% CI error bars."""
    time_points = [-3, -2, -1, 1, 2, 3, 4, 5]
    all_times = [-3, -2, -1, 0, 1, 2, 3, 4, 5]
    offset = 0.1

    # Sample sizes
    n_treat_events = (
        df[df["group"] == "treat"][["FIPS", "ref_year"]].drop_duplicates().shape[0]
    )
    n_control_events = (
        df[df["group"] == "control"][["FIPS", "ref_year"]].drop_duplicates().shape[0]
    )

    # Auto-detect interaction suffix (e.g. "latino", "black", "income") from model params
    first_results = all_results[analytes[0]]
    interaction = next(
        (
            p[len("Treat_t-3_"):]
            for p in first_results.params.index
            if p.startswith("Treat_t-3_")
        ),
        None,
    )
    has_interaction = interaction is not None
    interaction_label = (
        interaction.replace("_", " ").title() + " Share" if has_interaction else None
    )

    # Color for interaction series — keyed by suffix
    _INTERACTION_COLORS = {
        "latino": "#F28E2B",   # orange
        "black":  "#E15759",   # red
        "income": "#AD21C0",   # purple
    }
    interaction_color = (
        _INTERACTION_COLORS.get(interaction, "#F28E2B") if has_interaction else None
    )

    def insert_ref(coefs, errors):
        return (
            [
                coefs[0],
                coefs[1],
                coefs[2],
                0,
                coefs[3],
                coefs[4],
                coefs[5],
                coefs[6],
                coefs[7],
            ],
            [
                errors[0],
                errors[1],
                errors[2],
                0,
                errors[3],
                errors[4],
                errors[5],
                errors[6],
                errors[7],
            ],
        )

    def make_subtitle(chemical):
        n_obs = int(all_results[chemical].nobs)
        return f"n={n_obs} obs | {n_treat_events} treat events, {n_control_events} control events"

    def fmt_chemical(col):
        name = col.replace("_winsorized_ihs", "").replace("_winsorized", "")
        return name.upper() if len(name) <= 4 else name.capitalize()

    fig = go.Figure()

    for idx, chemical in enumerate(analytes):
        results = all_results[chemical]

        base_coefs = [results.params[f"Treat_t{t}"] for t in time_points]
        base_errors = [results.std_errors[f"Treat_t{t}"] * 1.96 for t in time_points]
        base_coefs, base_errors = insert_ref(base_coefs, base_errors)

        x_base = [t - offset for t in all_times] if has_interaction else all_times

        fig.add_trace(
            go.Scatter(
                x=x_base,
                y=base_coefs,
                mode="lines+markers",
                name="Treatment Effect",
                visible=(idx == 0),
                line=dict(color="#4E79A7", width=3),
                error_y=dict(
                    type="data", array=base_errors, visible=True, color="#4E79A7"
                ),
            )
        )

        if has_interaction:
            inter_coefs = [
                results.params[f"Treat_t{t}_{interaction}"] for t in time_points
            ]
            inter_errors = [
                results.std_errors[f"Treat_t{t}_{interaction}"] * 1.96
                for t in time_points
            ]
            inter_coefs, inter_errors = insert_ref(inter_coefs, inter_errors)

            fig.add_trace(
                go.Scatter(
                    x=[t + offset for t in all_times],
                    y=inter_coefs,
                    mode="lines+markers",
                    name=f"Treatment × {interaction_label}",
                    visible=(idx == 0),
                    line=dict(color=interaction_color, width=3, dash="dot"),
                    marker=dict(symbol="square", size=7),
                    error_y=dict(
                        type="data", array=inter_errors, visible=True, color=interaction_color
                    ),
                )
            )

    # Dropdown
    traces_per_chemical = 2 if has_interaction else 1
    buttons = []
    for idx, chemical in enumerate(analytes):
        visible = [False] * (len(analytes) * traces_per_chemical)
        visible[idx * traces_per_chemical] = True
        if has_interaction:
            visible[idx * traces_per_chemical + 1] = True
        buttons.append(
            dict(
                label=chemical,
                method="update",
                args=[
                    {"visible": visible},
                    {
                        "title": f"Event Study: {fmt_chemical(chemical)} in {gw_or_sw} <br><sub>{make_subtitle(chemical)}</sub>"
                    },
                ],
            )
        )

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

    print(f"Event Study: {fmt_chemical(analytes[0])} in {gw_or_sw}")
    print(make_subtitle(analytes[0]))

    fig.update_layout(
        xaxis=dict(title="Time", tickvals=all_times),
        yaxis=dict(title="Coefficient", **({"range": y_range} if y_range is not None else {})),
        font=dict(family="Times New Roman", size=18),
        margin=dict(t=40, r=30, b=80),
        template="plotly_white",
        height=500,
        width=700,
        showlegend=has_interaction,
        legend=dict(
            orientation="h",
            x=0.5, xanchor="center",
            y=-0.2, yanchor="top",
            traceorder="normal",
        ),
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.write_image(save_path, scale=3)

    fig.show()




# ── Helper: run one PanelOLS regression ──────────────────────────────────────
def _run_event_study(
    df, chemical, interaction_col=None, interaction_suffix=None, interaction_scale=1
):
    """Run a two-way FE PanelOLS event study for one chemical. Optionally
    adds an interaction term (treatment × interaction_col). Returns fitted
    results with entity-clustered SEs."""
    valid_fips = df.groupby("FIPS")[chemical].apply(lambda x: x.notna().sum() >= 3)
    df_c = df[df["FIPS"].isin(valid_fips[valid_fips].index)].copy()
    panel = df_c.set_index(["FIPS", "sample_year"])

    for t in [-3, -2, -1, 1, 2, 3, 4, 5]:
        panel[f"Treat_t{t}"] = ((panel["Treat"] == 1) & (panel["x_axis"] == t)).astype(
            int
        )
        if interaction_col:
            panel[f"Treat_t{t}_{interaction_suffix}"] = (
                panel[f"Treat_t{t}"] * panel[interaction_col] / interaction_scale
            )

    panel[f"{chemical}_ihs"] = np.log(
        panel[chemical] + np.sqrt(panel[chemical] ** 2 + 1)
    )

    feat_cols = (
        [f for f in features if f != interaction_col] if interaction_col else features
    )
    exog_cols = (
        [f"Treat_t{t}" for t in [-3, -2, -1, 1, 2, 3, 4, 5]]
        + (
            [f"Treat_t{t}_{interaction_suffix}" for t in [-3, -2, -1, 1, 2, 3, 4, 5]]
            if interaction_col
            else []
        )
        + feat_cols
    )

    model = PanelOLS(
        dependent=panel[f"{chemical}_ihs"],
        exog=panel[exog_cols],
        entity_effects=True,
        time_effects=True,
    )
    return model.fit(cov_type="clustered", cluster_entity=True)


# ── Helper: run one PanelOLS regression ──────────────────────────────────────
def _run_event_study(
    df, chemical, interaction_col=None, interaction_suffix=None, interaction_scale=1
):
    """Run a two-way FE PanelOLS event study for one chemical. Optionally
    adds an interaction term (treatment × interaction_col). Returns fitted
    results with entity-clustered SEs."""
    valid_fips = df.groupby("FIPS")[chemical].apply(lambda x: x.notna().sum() >= 3)
    df_c = df[df["FIPS"].isin(valid_fips[valid_fips].index)].copy()
    panel = df_c.set_index(["FIPS", "sample_year"])

    for t in [-3, -2, -1, 1, 2, 3, 4, 5]:
        panel[f"Treat_t{t}"] = ((panel["Treat"] == 1) & (panel["x_axis"] == t)).astype(
            int
        )
        if interaction_col:
            panel[f"Treat_t{t}_{interaction_suffix}"] = (
                panel[f"Treat_t{t}"] * panel[interaction_col] / interaction_scale
            )

    panel[f"{chemical}_ihs"] = np.log(
        panel[chemical] + np.sqrt(panel[chemical] ** 2 + 1)
    )

    feat_cols = (
        [f for f in features if f != interaction_col] if interaction_col else features
    )
    exog_cols = (
        [f"Treat_t{t}" for t in [-3, -2, -1, 1, 2, 3, 4, 5]]
        + (
            [f"Treat_t{t}_{interaction_suffix}" for t in [-3, -2, -1, 1, 2, 3, 4, 5]]
            if interaction_col
            else []
        )
        + feat_cols
    )

    model = PanelOLS(
        dependent=panel[f"{chemical}_ihs"],
        exog=panel[exog_cols],
        entity_effects=True,
        time_effects=True,
    )
    return model.fit(cov_type="clustered", cluster_entity=True)


# ── Combined 8-panel dropdown plot ───────────────────────────────────────────
def plot_all_event_studies():
    """
    Runs all 8 regressions (GW/SW × Base/Latino/Black/Income) and plots them
    in a 4-row × 2-col subplot with a single chemical dropdown.

    Loads both GW and SW data from data/ automatically.
    """
    analytes = [
        "IOC_winsorized",
        "SOC_winsorized",
        "VOC_winsorized",
        "arsenic_winsorized",
        "copper_winsorized",
        "haa5_winsorized",
        "lead_winsorized",
        "nitrate_winsorized",
        "tthm_winsorized",
    ]
    income_scale = 100
    time_points = [-3, -2, -1, 1, 2, 3, 4, 5]
    all_times = [-3, -2, -1, 0, 1, 2, 3, 4, 5]
    offset = 0.1
    n_rows, n_cols = 4, 2

    COLOR_BASE = "#4E79A7"
    COLOR_INTER = "#F28E2B"

    def insert_ref(vals):
        return vals[:3] + [0.0] + vals[3:]

    def fmt_chemical(col):
        name = col.replace("_winsorized_ihs", "").replace("_winsorized", "")
        return name.upper() if len(name) <= 4 else name.capitalize()

    # ── Run all regressions ───────────────────────────────────────────────────
    print("Running regressions...")
    df_gw = pd.read_csv("data/final-gw-data.csv")
    df_sw = pd.read_csv("data/final-sw-data.csv")

    panels = [
        {
            "label": "GW — Base",
            "results": {c: _run_event_study(df_gw, c) for c in analytes},
        },
        {
            "label": "SW — Base",
            "results": {c: _run_event_study(df_sw, c) for c in analytes},
        },
        {
            "label": "GW — Latino",
            "results": {
                c: _run_event_study(df_gw, c, "hispanic_latino_pop_prop", "latino")
                for c in analytes
            },
        },
        {
            "label": "SW — Latino",
            "results": {
                c: _run_event_study(df_sw, c, "hispanic_latino_pop_prop", "latino")
                for c in analytes
            },
        },
        {
            "label": "GW — Black",
            "results": {
                c: _run_event_study(df_gw, c, "black_pop_prop", "black")
                for c in analytes
            },
        },
        {
            "label": "SW — Black",
            "results": {
                c: _run_event_study(df_sw, c, "black_pop_prop", "black")
                for c in analytes
            },
        },
        {
            "label": "GW — Income",
            "results": {
                c: _run_event_study(
                    df_gw,
                    c,
                    "median_household_income",
                    "income",
                    interaction_scale=income_scale,
                )
                for c in analytes
            },
        },
        {
            "label": "SW — Income",
            "results": {
                c: _run_event_study(
                    df_sw,
                    c,
                    "median_household_income",
                    "income",
                    interaction_scale=income_scale,
                )
                for c in analytes
            },
        },
    ]
    print("Done. Building plot...")

    # ── Build figure ──────────────────────────────────────────────────────────
    panel_meta = []
    for p in panels:
        first = p["results"][analytes[0]]
        inter = next(
            (
                par[len("Treat_t-3_") :]
                for par in first.params.index
                if par.startswith("Treat_t-3_")
            ),
            None,
        )
        inter_label = inter.replace("_", " ").title() + " Share" if inter else None
        panel_meta.append(
            {"inter": inter, "inter_label": inter_label, "n": 2 if inter else 1}
        )

    total_per_chem = sum(m["n"] for m in panel_meta)

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=[p["label"] for p in panels],
        horizontal_spacing=0.1,
        vertical_spacing=0.08,
    )

    positions = [(r + 1, c + 1) for r in range(n_rows) for c in range(n_cols)]

    for chem_idx, chemical in enumerate(analytes):
        vis = chem_idx == 0
        for p_idx, (p, meta, pos) in enumerate(zip(panels, panel_meta, positions)):
            row, col = pos
            res = p["results"][chemical]
            inter = meta["inter"]

            coefs = insert_ref([res.params[f"Treat_t{t}"] for t in time_points])
            errs = insert_ref(
                [res.std_errors[f"Treat_t{t}"] * 1.96 for t in time_points]
            )
            x_base = [t - offset for t in all_times] if inter else all_times

            fig.add_trace(
                go.Scatter(
                    x=x_base,
                    y=coefs,
                    mode="lines+markers",
                    name="Treatment Effect",
                    visible=vis,
                    showlegend=False,
                    line=dict(color=COLOR_BASE, width=2),
                    error_y=dict(
                        type="data", array=errs, visible=True, color=COLOR_BASE
                    ),
                ),
                row=row,
                col=col,
            )

            if inter:
                i_coefs = insert_ref(
                    [res.params[f"Treat_t{t}_{inter}"] for t in time_points]
                )
                i_errs = insert_ref(
                    [res.std_errors[f"Treat_t{t}_{inter}"] * 1.96 for t in time_points]
                )
                fig.add_trace(
                    go.Scatter(
                        x=[t + offset for t in all_times],
                        y=i_coefs,
                        mode="lines+markers",
                        name=f"× {meta['inter_label']}",
                        visible=vis,
                        showlegend=False,
                        line=dict(color=COLOR_INTER, width=2),
                        error_y=dict(
                            type="data", array=i_errs, visible=True, color=COLOR_INTER
                        ),
                    ),
                    row=row,
                    col=col,
                )

    # Dropdown
    buttons = []
    for chem_idx, chemical in enumerate(analytes):
        vis_arr = [False] * (len(analytes) * total_per_chem)
        start = chem_idx * total_per_chem
        for k in range(total_per_chem):
            vis_arr[start + k] = True
        buttons.append(
            dict(
                label=fmt_chemical(chemical),
                method="update",
                args=[
                    {"visible": vis_arr},
                    {"title.text": f"Event Studies: {fmt_chemical(chemical)}"},
                ],
            )
        )

    # Reference lines and vertical event marker annotations
    for i, (row, col) in enumerate(positions):
        ax = "" if i == 0 else str(i + 1)
        xax, yax = f"x{ax}", f"y{ax}"
        fig.add_shape(
            type="line",
            x0=-3,
            x1=5,
            y0=0,
            y1=0,
            line=dict(color="black", width=0.8, dash="dash"),
            xref=xax,
            yref=yax,
        )
        for xv, label, xanchor in [
            (0, "Drought Onset", "right"),
            (2, "Drought Treatment Year", "left"),
        ]:
            fig.add_shape(
                type="line",
                x0=xv,
                x1=xv,
                y0=0,
                y1=1,
                line=dict(color="red", width=1, dash="dot"),
                xref=xax,
                yref=f"{yax} domain",
            )
            fig.add_annotation(
                x=xv,
                y=1.01,
                xref=xax,
                yref=f"{yax} domain",
                text=label,
                showarrow=False,
                xanchor=xanchor,
                yanchor="top",
                font=dict(size=8, color="red"),
            )

    for row, col in positions:
        fig.update_xaxes(tickvals=all_times, title_text="Time", row=row, col=col)
    for row in range(1, n_rows + 1):
        fig.update_yaxes(title_text="Coefficient", col=1, row=row)

    fig.update_layout(
        title=dict(
            text=f"Event Studies: {fmt_chemical(analytes[0])}",
            font=dict(size=22),
            x=0.5,
            xanchor="center",
            y=0.91,
            yanchor="top",
        ),
        template="plotly_white",
        height=1350,
        width=950,
        margin=dict(t=200),
        showlegend=False,
        updatemenus=[
            dict(
                active=0,
                buttons=buttons,
                direction="down",
                x=0.5,
                xanchor="center",
                y=1.14,
                yanchor="bottom",
                bgcolor="white",
                bordercolor="gray",
            )
        ],
    )

    fig.show()

def run_event_study(
    chemical,
    gw_or_sw,
    winsorized=True,
    interaction=None,
    interaction_scale=1,
    y_range=None,
    save_path=None,
    dummy_percentile=None,
):
    """Run and plot a single-chemical event study for GW or SW data.

    chemical:          e.g. "nitrate" (or "nitrate_winsorized" with winsorized=False)
    gw_or_sw:          "GW" or "SW"
    winsorized:        if True, appends "_winsorized" to chemical name
    interaction:       None, or shorthand "latino" / "black" / "income",
                       or a (column_name, suffix) tuple for custom interactions
    interaction_scale: divide the interaction variable by this value before regression
                       (e.g. 10 to make income coefficients appear 10x larger)
    dummy_percentile:  if set, converts the interaction column to a binary variable
                       using a fixed percentile threshold computed from each county's
                       value at t=0 (the year before treatment). The classification is
                       fixed for the entire event study window, eliminating switching.
                       For "income": 1 if income at t=0 <= Nth percentile, else 0.
                       For "latino"/"black": 1 if proportion at t=0 >= Nth percentile, else 0.
                       e.g. dummy_percentile=10 for income flags the bottom 10%;
                            dummy_percentile=90 for latino flags the top 10%.
    """
    INTERACTION_MAP = {
        "latino": ("hispanic_latino_pop_prop", "latino"),
        "black": ("black_pop_prop", "black"),
        "income": ("median_household_income", "income"),
    }

    col_name = f"{chemical}_winsorized" if winsorized else chemical
    df = pd.read_csv(f"data/final-{gw_or_sw.lower()}-data.csv")

    df = df[df["median_household_income"] > 0]

    interaction_col, interaction_suffix = None, None
    if interaction is not None:
        if isinstance(interaction, str):
            interaction_col, interaction_suffix = INTERACTION_MAP[interaction]
        else:
            interaction_col, interaction_suffix = interaction

    if dummy_percentile is not None and interaction_col is not None:
        dummy_col = f"{interaction_suffix}_dummy"
        q = dummy_percentile / 100
        # Compute each county's baseline value at t=0 (year before treatment)
        baseline = (
            df[df["x_axis"] == 0]
            .groupby("FIPS")[interaction_col]
            .mean()
        )
        threshold = baseline.quantile(q)
        baseline_mapped = df["FIPS"].map(baseline)
        if interaction == "income":
            df[dummy_col] = (baseline_mapped <= threshold).astype(int)
        else:
            df[dummy_col] = (baseline_mapped >= threshold).astype(int)
        interaction_col = dummy_col

    results = _run_event_study(
        df,
        col_name,
        interaction_col=interaction_col,
        interaction_suffix=interaction_suffix,
        interaction_scale=interaction_scale,
    )
    
    plot_event_study_dropdown({col_name: results}, [col_name], df, gw_or_sw, y_range=y_range, save_path=save_path)

    return results.summary








def plot_threshold_sensitivity(
    df_raw,
    analytes,
    features,
    gw_or_sw,
    results_dict=None,
    interaction_suffix=None,
):
    """
    Threshold sensitivity analysis for event study across PDSI threshold configs.

    Parameters
    ----------
    df_raw : DataFrame
        Raw data already filtered by gw_sw_code.
    analytes : list
        Chemical analytes to plot.
    features : list
        Control features for the regression.
    gw_or_sw : str
        "GW" or "SW" (used in plot title only).
    results_dict : dict, optional
        Model results dict (e.g. base_results, latino_results). Used to
        auto-detect interaction_suffix from the first analyte's params.
        Ignored if interaction_suffix is explicitly provided.
        Pass None (default) for main effects only.
    interaction_suffix : str or None, optional
        Explicit interaction suffix ("latino", "black", "income").
        Overrides auto-detection from results_dict.
        None (default) = main effects only.
    """
    # Resolve interaction_suffix
    if interaction_suffix is None and results_dict is not None:
        first_params = results_dict[analytes[0]].params.index
        interaction_suffix = next(
            (p[len("Treat_t-3_"):] for p in first_params if p.startswith("Treat_t-3_")),
            None,
        )

    interact_col, exclude_feature = (
        _INTERACTION_MAP[interaction_suffix]
        if interaction_suffix in _INTERACTION_MAP
        else (None, None)
    )
    interaction_label = (
        interaction_suffix.replace("_", " ").title() + " Share"
        if interaction_suffix
        else None
    )
    print(f"Interaction: {interaction_suffix!r}  →  column: {interact_col!r}")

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
                df.groupby("event_id")["Control_year"].transform(
                    lambda x: x.notna().any()
                ),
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

    def _run_event_study(df_ev, chemical):
        panel = df_ev.set_index(["FIPS", "sample_year"]).copy()
        for t in [-3, -2, -1, 1, 2, 3, 4, 5]:
            panel[f"Treat_t{t}"] = (
                (panel["Treat"] == 1) & (panel["x_axis"] == t)
            ).astype(int)
            if interaction_suffix:
                panel[f"Treat_t{t}_{interaction_suffix}"] = (
                    panel[f"Treat_t{t}"] * panel[interact_col]
                )
        panel[f"{chemical}_ihs"] = np.log(
            panel[chemical] + np.sqrt(panel[chemical] ** 2 + 1)
        )
        exog_cols = [f"Treat_t{t}" for t in [-3, -2, -1, 1, 2, 3, 4, 5]]
        if interaction_suffix:
            exog_cols += [
                f"Treat_t{t}_{interaction_suffix}" for t in [-3, -2, -1, 1, 2, 3, 4, 5]
            ]
        exog_cols += [f for f in features if f != exclude_feature]
        model = PanelOLS(
            dependent=panel[f"{chemical}_ihs"],
            exog=panel[exog_cols],
            entity_effects=True,
            time_effects=True,
        )
        return model.fit(cov_type="clustered", cluster_entity=True)

    threshold_configs = [
        {"label": "Baseline (treat≤-3, ctrl∈[-2,2])", "treat": -3, "lo": -2, "hi": 2},
        {"label": "Strict (treat≤-4, ctrl∈[-2,2])", "treat": -4, "lo": -2, "hi": 2},
        {"label": "Loose (treat≤-2, ctrl∈[-1,1])", "treat": -2, "lo": -1, "hi": 1},
        {"label": "Wider gap (treat≤-3, ctrl∈[-1,1])", "treat": -3, "lo": -1, "hi": 1},
    ]
    CONFIG_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
    N_CONFIGS = len(threshold_configs)
    CONFIG_OFFSETS = np.linspace(-0.15, 0.15, N_CONFIGS)

    time_points = [-3, -2, -1, 1, 2, 3, 4, 5]
    all_times = [-3, -2, -1, 0, 1, 2, 3, 4, 5]
    traces_per_config = 2 if interaction_suffix else 1
    traces_per_chemical = N_CONFIGS * traces_per_config

    fig = go.Figure()
    for idx, chemical in enumerate(analytes):
        for ci, cfg in enumerate(threshold_configs):
            try:
                df_ev = _build_event_df(df_raw, cfg["treat"], cfg["lo"], cfg["hi"])
                res = _run_event_study(df_ev, chemical)
                n_t = df_ev[df_ev["group"] == "treat"]["event_id"].nunique()
                n_c = df_ev[df_ev["group"] == "control"]["event_id"].nunique()
                color = CONFIG_COLORS[ci]
                x_shifted = [t + CONFIG_OFFSETS[ci] for t in all_times]

                trace_specs = [("", "solid", " — main")]
                if interaction_suffix:
                    trace_specs.append(
                        (f"_{interaction_suffix}", "dash", f" — ×{interaction_label}")
                    )

                for suffix, dash, label_suffix in trace_specs:
                    coefs = [res.params[f"Treat_t{t}{suffix}"] for t in time_points]
                    errors = [
                        res.std_errors[f"Treat_t{t}{suffix}"] * 1.96
                        for t in time_points
                    ]
                    coefs = coefs[:3] + [0] + coefs[3:]
                    errors = errors[:3] + [0] + errors[3:]
                    fig.add_trace(
                        go.Scatter(
                            x=x_shifted,
                            y=coefs,
                            mode="lines+markers",
                            name=f"{cfg['label']}{label_suffix}<br>(T={n_t}, C={n_c})",
                            visible=(idx == 0),
                            line=dict(color=color, width=2, dash=dash),
                            error_y=dict(
                                type="data", array=errors, visible=True, color=color
                            ),
                        )
                    )
            except Exception as e:
                print(f"Failed [{chemical}] {cfg['label']}: {e}")

    buttons = []
    for idx, chemical in enumerate(analytes):
        visible = [False] * (len(analytes) * traces_per_chemical)
        for k in range(traces_per_chemical):
            visible[idx * traces_per_chemical + k] = True
        buttons.append(
            dict(
                label=chemical,
                method="update",
                args=[
                    {"visible": visible},
                    {"title": f"Threshold Sensitivity: {chemical} ({gw_or_sw})"},
                ],
            )
        )

    fig.add_hline(y=0, line=dict(color="black", width=0.8, dash="dash"))
    fig.add_vline(
        x=0, line=dict(color="red", width=1.5, dash="dot"), annotation_text="Drought Onset"
    )
    fig.add_vline(
        x=2,
        line=dict(color="red", width=1.5, dash="dot"),
        annotation_text="Treatment Year",
    )
    fig.update_layout(
        title=f"Threshold Sensitivity: {analytes[0]} ({gw_or_sw})",
        xaxis=dict(title="Time", tickvals=all_times),
        yaxis=dict(title="Coefficient"),
        template="plotly_white",
        height=500,
        width=1000,
        updatemenus=[
            dict(
                active=0,
                buttons=buttons,
                direction="down",
                x=0.01,
                xanchor="left",
                y=1.15,
                yanchor="top",
                bgcolor="white",
                bordercolor="gray",
            )
        ],
    )
    fig.show()