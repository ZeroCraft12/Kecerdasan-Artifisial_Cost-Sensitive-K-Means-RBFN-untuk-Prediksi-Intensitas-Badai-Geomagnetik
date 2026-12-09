"""Publication-quality 300-DPI figure exports for EDA, multi-horizon evaluation, case studies, and interpretability."""

from __future__ import annotations

from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import EXTREME_DST_THRESHOLD, FIGURES_DIR, HORIZONS
from src.data_prep import PreparedData
from src.evaluation import EvaluationBundle, MODEL_ORDER
from src.models import TrainedModelsBundle

MODEL_COLORS = {
    "Persistence Baseline": "#64748b",
    "Linear Regression": "#2563eb",
    "Random Forest Regressor": "#d97706",
}
MODEL_MARKERS = {
    "Persistence Baseline": "s",
    "Linear Regression": "o",
    "Random Forest Regressor": "^",
}


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_fig01_eda_timeline(prepared: PreparedData) -> str:
    """Plot 2015-2025 hourly Dst timeline shaded by chronological splits and storm thresholds."""
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    splits = prepared.splits_raw_nan

    split_meta = [
        ("train", "Train (2015-2021)", "#e0f2fe", "#0284c7"),
        ("val", "Validation (2022-2023)", "#fef3c7", "#d97706"),
        ("test", "Test (2024-2025)", "#fee2e2", "#dc2626"),
    ]
    for key, label, bg_color, line_color in split_meta:
        sdf = splits[key]
        ax.axvspan(sdf.index.min(), sdf.index.max(), color=bg_color, alpha=0.45)
        ax.plot(sdf.index, sdf["dst"], color=line_color, lw=0.65, label=label, alpha=0.9)

    ax.axhline(-50, color="#64748b", ls=":", lw=1.0, label="Moderate (-50 nT)")
    ax.axhline(-100, color="#334155", ls="--", lw=1.0, label="Intense (-100 nT)")
    ax.axhline(EXTREME_DST_THRESHOLD, color="#991b1b", ls="-.", lw=1.1, label="Train Min (-234 nT)")

    # Annotate key storm peaks
    ax.annotate(
        "St. Patrick's Day 2015\n(-234 nT)",
        xy=(pd.Timestamp("2015-03-17 22:00:00+00:00"), -234),
        xytext=(pd.Timestamp("2015-09-01"), -310),
        arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.9),
        fontsize=8.5,
        fontweight="bold",
    )
    ax.annotate(
        "May 2024 G5\n(-406 nT)",
        xy=(pd.Timestamp("2024-05-11 02:00:00+00:00"), -406),
        xytext=(pd.Timestamp("2021-10-01"), -405),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.9),
        fontsize=8.5,
        fontweight="bold",
        color="#991b1b",
    )
    ax.annotate(
        "Oct 2024 G4\n(-333 nT)",
        xy=(pd.Timestamp("2024-10-11 01:00:00+00:00"), -333),
        xytext=(pd.Timestamp("2024-11-15"), -355),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.9),
        fontsize=8.5,
        fontweight="bold",
        color="#991b1b",
    )

    ax.set_title("NASA OMNI2 Hourly Dst Index Timeline (2015-2025) & Chronological Splits")
    ax.set_ylabel("Dst Index (nT)")
    ax.set_xlabel("Date (UTC)")
    ax.set_ylim(-440, 90)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.9)

    out_path = FIGURES_DIR / "fig01_eda_dst_timeline_splits.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_fig02_dst_vs_kp10_and_ccf(prepared: PreparedData) -> str:
    """Plot 1-h Dst vs 3-h step-constant Kp*10 (left) and causal solar-wind CCF on Train (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    # Left panel: May 2024 48h window comparing hourly Dst vs 3h step Kp*10
    ax1 = axes[0]
    test_raw = prepared.splits_raw_nan["test"]
    sub = test_raw.loc["2024-05-10 06:00:00+00:00":"2024-05-12 06:00:00+00:00"]
    l1 = ax1.plot(sub.index, sub["dst"], color="#0f172a", lw=2.0, marker="o", ms=3, label="Dst (1-h continuous, nT)")
    ax1.set_ylabel("Dst Index (nT)", color="#0f172a")
    ax1.set_xlabel("UTC Time (May 2024 Storm)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %Hh"))
    ax1.tick_params(axis="x", rotation=25)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2 = ax1_r.step(sub.index, sub["kp_10"], where="post", color="#dc2626", lw=1.8, ls="--", label="Kp*10 (3-h step constant)")
    ax1_r.set_ylabel("Kp * 10 (discrete 3-h)", color="#dc2626")
    ax1_r.tick_params(axis="y", labelcolor="#dc2626")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", frameon=True, framealpha=0.9)
    ax1.set_title("Hourly Dst Continuity vs 3-Hour Step-Constant Kp*10")

    # Right panel: Causal Cross-Correlation Function on Train (2015-2021)
    ax2 = axes[1]
    ccf = prepared.eda_cross_correlation
    driver_styles = [
        ("bz_gsm", "Bz GSM", "#2563eb", "-"),
        ("bs", "Southward Bs = max(0,-Bz)", "#dc2626", "-"),
        ("vbs", "Vsw * Bs (mV/m proxy)", "#d97706", "-"),
        ("ey", "Electric Field Ey", "#059669", "--"),
        ("vsw", "Solar Wind Speed Vsw", "#7c3aed", "-."),
        ("pdyn", "Dynamic Pressure Pdyn", "#475569", ":"),
    ]
    for drv, lbl, col, ls in driver_styles:
        sub_ccf = ccf[ccf["driver"] == drv].sort_values("lag_hours")
        ax2.plot(sub_ccf["lag_hours"], sub_ccf["pearson_r_with_dst"], color=col, ls=ls, marker="o", ms=3.5, lw=1.8, label=lbl)

    ax2.axhline(0, color="#0f172a", lw=0.8)
    ax2.set_xticks(range(0, 13))
    ax2.set_ylim(-0.78, 0.50)
    ax2.set_xlabel("Causal Lag k (hours): corr(Driver(t - k), Dst(t))")
    ax2.set_ylabel("Pearson Correlation r (Train 2015-2021)")
    ax2.set_title("Causal Solar Wind-Dst Coupling Across Lags 0-12h")
    ax2.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig02_eda_dst_vs_kp10_and_ccf.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_fig03_multihorizon_degradation(eval_bundle: EvaluationBundle) -> str:
    """Plot Global Test and Storm-Only Test RMSE & R2 across horizons h=1..6 with 95% Bootstrap CI."""
    ci_df = eval_bundle.bootstrap_ci_test
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharex=True)

    panels = [
        (0, 0, "Global", "rmse", "Global Test (2024-2025): RMSE (nT)", "RMSE (nT)"),
        (0, 1, "Storm-Only", "rmse", "Storm-Only Test (Dst <= -75 +-24h): RMSE (nT)", "RMSE (nT)"),
        (1, 0, "Global", "r2", "Global Test (2024-2025): R2 Score", "R2"),
        (1, 1, "Storm-Only", "r2", "Storm-Only Test (Dst <= -75 +-24h): R2 Score", "R2"),
    ]

    for r_idx, c_idx, scope, metric, title, ylabel in panels:
        ax = axes[r_idx, c_idx]
        for model_name in MODEL_ORDER:
            sub = ci_df[
                (ci_df["scope"] == scope)
                & (ci_df["metric"] == metric)
                & (ci_df["model"] == model_name)
            ].sort_values("horizon")
            x = sub["horizon"].to_numpy()
            y_pt = sub["point_estimate"].to_numpy()
            y_lo = sub["ci95_low"].to_numpy()
            y_hi = sub["ci95_high"].to_numpy()

            col = MODEL_COLORS[model_name]
            mrk = MODEL_MARKERS[model_name]
            ax.plot(x, y_pt, color=col, marker=mrk, lw=2.0, ms=5.5, label=model_name)
            ax.fill_between(x, y_lo, y_hi, color=col, alpha=0.14)

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(HORIZONS)
        if r_idx == 1:
            ax.set_xlabel("Forecast Horizon h (hours ahead)")
        ax.legend(loc="best", frameon=True, framealpha=0.9)

    fig.suptitle("Multi-Horizon Forecasting Degradation & 95% Block Bootstrap CIs (Test 2024-2025)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = FIGURES_DIR / "fig03_multihorizon_degradation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_fig04_stratified_and_extrapolation(
    prepared: PreparedData,
    models_bundle: TrainedModelsBundle,
    eval_bundle: EvaluationBundle,
) -> str:
    """Plot Gonzalez stratified Test RMSE (left) and h=3 observed-vs-predicted extrapolation (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: Stratified RMSE at h=3 across 5 regimes including Extreme (< -234 nT)
    ax1 = axes[0]
    strat_h3 = eval_bundle.stratified_test[eval_bundle.stratified_test["horizon"] == 3].copy()
    strata_order = [
        "Quiet (> -30 nT)",
        "Weak (-50 to -30 nT]",
        "Moderate (-100 to -50 nT]",
        "Intense (<= -100 nT)",
        "Extreme (< -234 nT)",
    ]
    short_labels = ["Quiet\n(> -30)", "Weak\n(-50,-30]", "Moderate\n(-100,-50]", "Intense\n(<= -100)", "Extreme\n(< -234)"]
    x = np.arange(len(strata_order))
    width = 0.25

    for idx, model_name in enumerate(MODEL_ORDER):
        vals = []
        for s_name in strata_order:
            row = strat_h3[(strat_h3["stratum"] == s_name) & (strat_h3["model"] == model_name)]
            vals.append(float(row["rmse"].iloc[0]) if not row.empty else np.nan)
        bars = ax1.bar(x + (idx - 1) * width, vals, width=width, color=MODEL_COLORS[model_name], label=model_name, alpha=0.9)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels)
    ax1.set_ylabel("Test RMSE at h = 3h (nT)")
    ax1.set_title("Stratified Test RMSE by Storm Intensity (Gonzalez 1994 + Extreme)")
    ax1.legend(loc="upper left", frameon=True)

    # Right: Scatter Observed vs Predicted at h=3 highlighting extrapolation below -234 nT
    ax2 = axes[1]
    y_true = prepared.y["test"]["dst_t+3"].to_numpy(dtype=np.float64)
    pred_lr = models_bundle.preds_test["Linear Regression"][3]
    pred_rf = models_bundle.preds_test["Random Forest Regressor"][3]

    ax2.scatter(y_true, pred_lr, s=8, alpha=0.35, color=MODEL_COLORS["Linear Regression"], label=f"Linear Regression (min pred = {pred_lr.min():.1f} nT)")
    ax2.scatter(y_true, pred_rf, s=8, alpha=0.35, color=MODEL_COLORS["Random Forest Regressor"], label=f"Random Forest (min pred = {pred_rf.min():.1f} nT)")

    lims = [-430, 80]
    ax2.plot(lims, lims, "k--", lw=1.2, label="Perfect Forecast (y = x)")
    ax2.axvline(EXTREME_DST_THRESHOLD, color="#991b1b", ls="-.", lw=1.1, label="Train Min (-234 nT)")
    ax2.axhline(EXTREME_DST_THRESHOLD, color="#991b1b", ls=":", lw=1.0)
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("Observed Dst(t + 3h) (nT)")
    ax2.set_ylabel("Predicted Dst(t + 3h) (nT)")
    ax2.set_title("Extrapolation Behavior at h = 3h (Test 2024-2025)")
    ax2.legend(loc="upper left", frameon=True, markerscale=2.0, fontsize=8.3)

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig04_stratified_and_extrapolation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _plot_case_study(eval_bundle: EvaluationBundle, event_name: str, title_prefix: str, out_filename: str) -> str:
    """Shared helper to plot a 3-panel operational storm case study (Solar Wind, h=1/3, h=6)."""
    df_ev = eval_bundle.case_studies_2024[eval_bundle.case_studies_2024["event_name"] == event_name].copy()
    df_ev["target_dt"] = pd.to_datetime(df_ev["target_timestamp_utc"])

    h1 = df_ev[df_ev["horizon"] == 1].sort_values("target_dt")
    h3 = df_ev[df_ev["horizon"] == 3].sort_values("target_dt")
    h6 = df_ev[df_ev["horizon"] == 6].sort_values("target_dt")

    fig, axes = plt.subplots(3, 1, figsize=(12.2, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.35, 1.35]})

    # Top panel: Solar wind Bz & Vsw
    ax0 = axes[0]
    l_bz = ax0.plot(h1["target_dt"], h1["bz_gsm_at_target"], color="#2563eb", lw=1.4, label="IMF Bz GSM (nT)")
    ax0.axhline(0, color="#64748b", lw=0.7, ls="--")
    ax0.set_ylabel("Bz GSM (nT)", color="#2563eb")
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    l_v = ax0_r.plot(h1["target_dt"], h1["vsw_at_target"], color="#dc2626", lw=1.3, alpha=0.85, label="Solar Wind Speed Vsw (km/s)")
    ax0_r.set_ylabel("Vsw (km/s)", color="#dc2626")
    lines = l_bz + l_v
    ax0.legend(lines, [l.get_label() for l in lines], loc="upper left", ncol=2, frameon=True)
    ax0.set_title(f"{title_prefix}: Solar Wind Drivers & Multi-Horizon Dst Forecasts")

    # Middle panel: h=1 and h=3
    ax1 = axes[1]
    ax1.plot(h3["target_dt"], h3["dst_observed"], color="#0f172a", lw=2.2, label="Observed Dst")
    ax1.plot(h1["target_dt"], h1["pred_lr"], color=MODEL_COLORS["Linear Regression"], ls=":", lw=1.4, label="LR (h=1h)")
    ax1.plot(h3["target_dt"], h3["pred_lr"], color=MODEL_COLORS["Linear Regression"], ls="-", lw=1.7, label="LR (h=3h)")
    ax1.plot(h3["target_dt"], h3["pred_rf"], color=MODEL_COLORS["Random Forest Regressor"], ls="-", lw=1.7, label="RF (h=3h)")
    ax1.plot(h3["target_dt"], h3["pred_persistence"], color=MODEL_COLORS["Persistence Baseline"], ls="--", lw=1.2, alpha=0.85, label="Persistence (h=3h)")
    ax1.axhline(EXTREME_DST_THRESHOLD, color="#991b1b", ls="-.", lw=0.9, alpha=0.7, label="Train Min (-234 nT)")
    ax1.set_ylabel("Dst (nT)")
    ax1.set_title("Short & Medium Lead-Time Forecast (h = 1h, 3h)")
    ax1.legend(loc="lower left", ncol=3, frameon=True, fontsize=8.3)

    # Bottom panel: h=6
    ax2 = axes[2]
    ax2.plot(h6["target_dt"], h6["dst_observed"], color="#0f172a", lw=2.2, label="Observed Dst")
    ax2.plot(h6["target_dt"], h6["pred_persistence"], color=MODEL_COLORS["Persistence Baseline"], ls="--", lw=1.3, alpha=0.85, label="Persistence (h=6h)")
    ax2.plot(h6["target_dt"], h6["pred_lr"], color=MODEL_COLORS["Linear Regression"], ls="-", lw=1.8, label="Linear Regression (h=6h)")
    ax2.plot(h6["target_dt"], h6["pred_rf"], color=MODEL_COLORS["Random Forest Regressor"], ls="-", lw=1.8, label="Random Forest (h=6h)")
    ax2.axhline(EXTREME_DST_THRESHOLD, color="#991b1b", ls="-.", lw=0.9, alpha=0.7, label="Train Min (-234 nT)")
    ax2.set_ylabel("Dst (nT)")
    ax2.set_xlabel("Target Timestamp (UTC)")
    ax2.set_title("6-Hour Ahead Operational Forecast (h = 6h)")
    ymin = min(float(h6["dst_observed"].min()), float(h6["pred_lr"].min())) - 75.0
    ax2.set_ylim(ymin, 90)
    ax2.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.92, fontsize=8.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%Hh"))

    fig.tight_layout()
    out_path = FIGURES_DIR / out_filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_fig05_may2024(eval_bundle: EvaluationBundle) -> str:
    return _plot_case_study(
        eval_bundle,
        event_name="May_2024_G5",
        title_prefix="Case Study 1: May 2024 G5 Superstorm (Peak -406 nT)",
        out_filename="fig05_case_study_may2024_storm.png",
    )


def plot_fig06_oct2024(eval_bundle: EvaluationBundle) -> str:
    return _plot_case_study(
        eval_bundle,
        event_name="Oct_2024_G4",
        title_prefix="Case Study 2: October 2024 G4 Severe Storm (Peak -333 nT)",
        out_filename="fig06_case_study_oct2024_storm.png",
    )


def plot_fig07_feature_interpretability(models_bundle: TrainedModelsBundle) -> str:
    """Plot Top 12 RF Permutation Importance (Val) and Top 12 LR Standardized |coef| at h=3h."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))

    # Left: RF Permutation Importance on Validation (h=3)
    ax1 = axes[0]
    imp_h3 = (
        models_bundle.rf_importance_df[models_bundle.rf_importance_df["horizon"] == 3]
        .sort_values("perm_importance_mean", ascending=False)
        .head(12)
        .iloc[::-1]
    )
    ax1.barh(
        imp_h3["feature"],
        imp_h3["perm_importance_mean"],
        xerr=imp_h3["perm_importance_std"],
        color="#d97706",
        alpha=0.88,
        capsize=3,
    )
    ax1.set_xlabel("Permutation Importance (RMSE Increase on Val, nT)")
    ax1.set_title("Random Forest Top 12 Features (h = 3h, Validation)")

    # Right: LR Standardized Coefficients (h=3)
    ax2 = axes[1]
    coef_h3 = (
        models_bundle.lr_coef_df[models_bundle.lr_coef_df["horizon"] == 3]
        .sort_values("abs_coef_standardized", ascending=False)
        .head(12)
        .iloc[::-1]
    )
    colors = ["#dc2626" if v < 0 else "#2563eb" for v in coef_h3["coef_standardized"]]
    ax2.barh(coef_h3["feature"], coef_h3["coef_standardized"], color=colors, alpha=0.88)
    ax2.axvline(0, color="#0f172a", lw=0.9)
    ax2.set_xlabel("Standardized Coefficient (nT per 1 SD)")
    ax2.set_title("Linear Regression Top 12 Standardized Coefs (h = 3h)")

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig07_feature_interpretability.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_fig08_ablation(models_bundle: TrainedModelsBundle, eval_bundle: EvaluationBundle) -> str:
    """Plot ablation comparison: With vs Without Autoregressive Dst on Test (h=3 and h=6)."""
    abl = models_bundle.ablation_df
    glob_test = eval_bundle.global_test

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    horizons_abl = [3, 6]
    x = np.arange(len(horizons_abl))
    width = 0.19

    series_specs = [
        ("Linear Regression", "With Autoregressive Dst (53)", "LR (Full 53)", "#1d4ed8"),
        ("Linear Regression", "No Autoregressive Dst (45)", "LR (No Dst 45)", "#93c5fd"),
        ("Random Forest Regressor", "With Autoregressive Dst (53)", "RF (Full 53)", "#d97706"),
        ("Random Forest Regressor", "No Autoregressive Dst (45)", "RF (No Dst 45)", "#fcd34d"),
    ]

    for ax, metric_col, ylabel, title in [
        (axes[0], "test_rmse", "Test RMSE (nT)", "Ablation Impact on Test RMSE (h = 3h, 6h)"),
        (axes[1], "test_r2", "Test R2", "Ablation Impact on Test R2 (h = 3h, 6h)"),
    ]:
        for idx, (m_name, f_set, lbl, col) in enumerate(series_specs):
            vals = []
            for h in horizons_abl:
                row = abl[(abl["horizon"] == h) & (abl["model"] == m_name) & (abl["feature_set"] == f_set)]
                vals.append(float(row[metric_col].iloc[0]))
            bars = ax.bar(x + (idx - 1.5) * width, vals, width=width, color=col, label=lbl, edgecolor="#1e293b", linewidth=0.5)
            for b, v in zip(bars, vals):
                fmt = f"{v:.2f}" if metric_col == "test_rmse" else f"{v:.3f}"
                ax.text(b.get_x() + b.get_width() / 2, v + (0.35 if metric_col == "test_rmse" else 0.015), fmt, ha="center", va="bottom", fontsize=7.8)

        # Plot Persistence Baseline reference points
        pers_metric = "rmse" if metric_col == "test_rmse" else "r2"
        pers_vals = [
            float(glob_test[(glob_test["horizon"] == h) & (glob_test["model"] == "Persistence Baseline")][pers_metric].iloc[0])
            for h in horizons_abl
        ]
        ax.plot(x, pers_vals, color="#475569", ls="--", marker="s", lw=1.6, label="Persistence Baseline")

        ax.set_xticks(x)
        ax.set_xticklabels([f"h = {h}h" for h in horizons_abl])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if metric_col == "test_rmse":
            ax.set_ylim(0, 23.8)
        else:
            ax.set_ylim(0, 1.13)
        ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig08_ablation_with_vs_without_dst.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def generate_all_figures(
    prepared: PreparedData,
    models_bundle: TrainedModelsBundle,
    eval_bundle: EvaluationBundle,
) -> List[str]:
    """Generate and save all 8 300-DPI figures to artifacts/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _apply_clean_style()
    paths = [
        plot_fig01_eda_timeline(prepared),
        plot_fig02_dst_vs_kp10_and_ccf(prepared),
        plot_fig03_multihorizon_degradation(eval_bundle),
        plot_fig04_stratified_and_extrapolation(prepared, models_bundle, eval_bundle),
        plot_fig05_may2024(eval_bundle),
        plot_fig06_oct2024(eval_bundle),
        plot_fig07_feature_interpretability(models_bundle),
        plot_fig08_ablation(models_bundle, eval_bundle),
    ]
    return paths
