"""Generate only the charts used in the presentation slides."""

import os
import matplotlib
import config

# Must be set before importing pyplot or seaborn to prevent GUI hangs in terminal
if not config.SHOW_FIGURES:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns

def _finalize_figure(fig, filename=None):
    plt.tight_layout()
    if config.SAVE_FIGURES and filename:
        os.makedirs(config.FIGURES_DIR, exist_ok=True)
        out_path = os.path.join(config.FIGURES_DIR, filename)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"[SAVED] {out_path}", flush=True)
    if config.SHOW_FIGURES:
        print(f"[PLOT] Displaying {filename} (close window to continue)...", flush=True)
        plt.show()
    plt.close(fig)


def plot_crew_usage_by_year(df_master):
    """Slide 6: Boxplot + stripplot of external_crews_total by year with percentile callouts."""
    year_order = sorted(df_master[config.YEAR_COL].unique())
    percentiles = [50, 75, 90, 95]

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.boxplot(
        data=df_master, x=config.YEAR_COL, y=config.TARGET_COL,
        order=year_order, color="lightblue", width=0.5, showfliers=False, ax=ax,
    )
    sns.stripplot(
        data=df_master, x=config.YEAR_COL, y=config.TARGET_COL,
        order=year_order, color="steelblue", alpha=0.6, jitter=0.18, size=4.5, ax=ax,
    )

    y_max = df_master[config.TARGET_COL].max()
    ax.set_ylim(bottom=-(y_max * 0.04), top=y_max * 1.32)
    label_y = y_max * 1.29

    for x_pos, yr in enumerate(year_order):
        yr_vals = df_master.loc[df_master[config.YEAR_COL] == yr, config.TARGET_COL]
        pct_vals = np.percentile(yr_vals, percentiles)
        lines = [f"P{p}: {v:.0f}" for p, v in zip(percentiles, pct_vals)]
        ax.text(
            x_pos, label_y, "\n".join(lines), ha="center", va="top", fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "lightgray"},
        )

    ax.set_title(f"{config.TARGET_COL} Distribution by {config.YEAR_COL}")
    ax.set_xlabel(config.YEAR_COL)
    ax.set_ylabel(config.TARGET_COL)
    ax.grid(axis="y", alpha=0.3)
    _finalize_figure(fig, "slide_06_crew_usage_by_year.png")


def plot_outages_vs_crews(df_master):
    """Slide 10: Observed outages vs. external crews colored by territory."""
    plot_df = df_master.dropna(subset=[config.OUTAGE_ACTUAL_COL, config.TARGET_COL]).copy()
    pearson_r = plot_df[config.OUTAGE_ACTUAL_COL].corr(plot_df[config.TARGET_COL], method="pearson")
    spearman_rho = plot_df[config.OUTAGE_ACTUAL_COL].corr(plot_df[config.TARGET_COL], method="spearman")

    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    sns.scatterplot(
        data=plot_df,
        x=config.OUTAGE_ACTUAL_COL,
        y=config.TARGET_COL,
        hue=config.TERRITORY_COL,
        palette={"NY": "steelblue", "NE": "darkorange"},
        alpha=0.65,
        s=36,
        edgecolor="white",
        linewidth=0.35,
        ax=ax,
    )

    comma_fmt = mticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_major_formatter(comma_fmt)
    ax.yaxis.set_major_formatter(comma_fmt)
    ax.set_xlabel("Observed Outages (Peak Customers Out)")
    ax.set_ylabel("Total External Crews")
    ax.set_title(
        f"Observed Outages vs. Total External Crews (n={len(plot_df)})\n"
        f"Pearson r = {pearson_r:.2f} | Spearman ρ = {spearman_rho:.2f}",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(title="Territory", frameon=True)
    ax.grid(alpha=0.3)
    _finalize_figure(fig, "slide_10_outages_vs_crews.png")


def plot_bucket_sse_share(bucket_df, x_label, title, filename):
    """Slides 20 & 28: Per-bucket % of storms, % of SSE, and cumulative % SSE."""
    x = np.arange(len(bucket_df))
    bar_w = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.6))

    ax.bar(x - bar_w / 2, bucket_df["pct_of_storms"], width=bar_w, color="slategray", alpha=0.8, label="% of All Storms")
    ax.bar(x + bar_w / 2, bucket_df["pct_of_total_sse"], width=bar_w, color="firebrick", alpha=0.85, label="% of Total Squared Error (SSE)")
    ax.plot(x, bucket_df["cum_pct_sse"], color="navy", marker="o", linewidth=2.2, markersize=6.5, zorder=4, label="Cumulative % of Total SSE")

    for i, row in bucket_df.iterrows():
        ax.text(i - bar_w / 2, row["pct_of_storms"] + 1.5, f"{row['pct_of_storms']:.0f}%", ha="center", va="bottom", fontsize=8, color="dimgray")
        ax.text(i + bar_w / 2, row["pct_of_total_sse"] + 1.5, f"{row['pct_of_total_sse']:.0f}%", ha="center", va="bottom", fontsize=8, color="firebrick")
        if i >= 1:
            ax.annotate(
                f"{row['cum_pct_sse']:.0f}%",
                xy=(i, row["cum_pct_sse"]),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="navy",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            )

    ax.axhline(100, color="gray", linestyle=":", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(bucket_df["x_label"], fontsize=8.5)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 115)
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    _finalize_figure(fig, filename)


def plot_crew_bucket_errors(bucket_df):
    """Slide 21: RMSE, MAE, and Mean Bias within each actual crew bucket."""
    x = np.arange(len(bucket_df))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 5.6))

    ax.bar(x - w, bucket_df["rmse"], width=w, color="firebrick", alpha=0.85, label="RMSE")
    ax.bar(x, bucket_df["mae"], width=w, color="steelblue", alpha=0.85, label="MAE")
    ax.bar(x + w, bucket_df["bias_pred_minus_act"], width=w, color="darkorange", alpha=0.85, label="Mean Bias (Pred − Actual)")
    ax.axhline(0, color="black", linestyle="--", linewidth=1)

    y_lo = min(0.0, bucket_df["bias_pred_minus_act"].min())
    y_hi = max(bucket_df["rmse"].max(), bucket_df["bias_pred_minus_act"].max())
    y_span = y_hi - y_lo
    pad = 0.02 * y_span
    ax.set_ylim(y_lo - 0.14 * y_span, y_hi + 0.14 * y_span)

    for i, row in bucket_df.iterrows():
        ax.text(i - w, row["rmse"] + pad, f"{row['rmse']:.0f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i, row["mae"] + pad, f"{row['mae']:.0f}", ha="center", va="bottom", fontsize=7.5)
        b = row["bias_pred_minus_act"]
        ax.text(
            i + w, b + pad if b >= 0 else b - pad, f"{b:+.0f}",
            ha="center", va="bottom" if b >= 0 else "top", fontsize=7.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(bucket_df["x_label"], fontsize=8.5)
    ax.set_xlabel(f"Actual {config.TARGET_COL} Bucket (crews)")
    ax.set_ylabel("Crews")
    ax.set_title("RMSE, MAE & Mean Bias Within Each Crew Bucket")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    _finalize_figure(fig, "slide_21_crew_bucket_errors.png")


def plot_storm_type_sse_share(type_stats, title, filename):
    """Slides 22 & 27: Storm frequency vs. share of total squared error by storm_type."""
    xt = np.arange(len(type_stats))
    bar_w = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 5.4))

    ax.bar(xt - bar_w / 2, type_stats["pct_of_storms"], width=bar_w, color="slategray", alpha=0.8, label="% of All Storms")
    ax.bar(xt + bar_w / 2, type_stats["pct_of_total_sse"], width=bar_w, color="firebrick", alpha=0.85, label="% of Total Squared Error")
    for i, row in type_stats.iterrows():
        ax.text(i + bar_w / 2, row["pct_of_total_sse"] + 1.0, f"{row['pct_of_total_sse']:.0f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(xt)
    ax.set_xticklabels(type_stats[config.STORM_TYPE_COL], rotation=15)
    ax.set_xlabel(config.STORM_TYPE_COL)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, max(type_stats["pct_of_storms"].max(), type_stats["pct_of_total_sse"].max()) * 1.18)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    _finalize_figure(fig, filename)


def plot_top_bucket_storm_type_pie(df_bucketed):
    """Slide 23: Storm-type makeup pie chart within the top crew bucket."""
    top_bucket_id = int(df_bucketed["bucket_id"].max())
    top_df = df_bucketed[df_bucketed["bucket_id"] == top_bucket_id]
    counts = top_df[config.STORM_TYPE_COL].fillna("Missing").value_counts()
    total = int(counts.sum())

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    wedges, _, _ = ax.pie(
        counts.values,
        labels=None,
        colors=sns.color_palette("tab10", n_colors=len(counts)),
        startangle=90,
        counterclock=False,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 5 else "",
        pctdistance=0.68,
        wedgeprops={"edgecolor": "white", "linewidth": 1.2},
        textprops={"fontsize": 9.5, "color": "white", "fontweight": "bold"},
    )

    legend_labels = [f"{stype} (n={cnt}, {100.0 * cnt / total:.1f}%)" for stype, cnt in counts.items()]
    ax.legend(wedges, legend_labels, title="Storm Type", loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9.5)
    _finalize_figure(fig, "slide_23_top_bucket_storm_types.png")


def plot_uncertainty_tier_errors(unc_summary_df):
    """Slide 25: RMSE & MAE across Low / Medium / High uncertainty tiers."""
    x_idx = np.arange(len(unc_summary_df))
    bar_w = 0.35
    fig, ax = plt.subplots(figsize=(6.8, 5.4))

    ax.bar(x_idx - bar_w / 2, unc_summary_df["rmse"], width=bar_w, color="firebrick", alpha=0.85, label="RMSE")
    ax.bar(x_idx + bar_w / 2, unc_summary_df["mae"], width=bar_w, color="steelblue", alpha=0.85, label="MAE")

    bar_pad = unc_summary_df["rmse"].max() * 0.02
    for i, row in unc_summary_df.iterrows():
        ax.text(i - bar_w / 2, row["rmse"] + bar_pad, f"{row['rmse']:.0f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(i + bar_w / 2, row["mae"] + bar_pad, f"{row['mae']:.0f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(unc_summary_df["tier_label"])
    ax.set_title("RMSE & MAE by Uncertainty Tier")
    ax.set_ylabel("Error (crews)")
    ax.set_ylim(0, unc_summary_df["rmse"].max() * 1.18)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _finalize_figure(fig, "slide_25_uncertainty_tiers.png")


def plot_rmse_mae_by_group(stats_df, group_col, agg_rmse, agg_mae, title, filename, show_values=False):
    """Slides 44 & 45: Grouped RMSE vs. MAE bar chart with pooled reference lines."""
    x_idx = np.arange(len(stats_df))
    bar_w = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 5.4))

    ax.bar(x_idx - bar_w / 2, stats_df["rmse"], width=bar_w, color="firebrick", alpha=0.85, label="RMSE")
    ax.bar(x_idx + bar_w / 2, stats_df["mae"], width=bar_w, color="steelblue", alpha=0.85, label="MAE")
    ax.axhline(agg_rmse, color="firebrick", linestyle="--", linewidth=1.2, alpha=0.8, label=f"Pooled RMSE ({agg_rmse:.1f})")
    ax.axhline(agg_mae, color="steelblue", linestyle="--", linewidth=1.2, alpha=0.8, label=f"Pooled MAE ({agg_mae:.1f})")

    if show_values:
        pad = max(stats_df["rmse"].max(), agg_rmse) * 0.02
        for i, row in stats_df.iterrows():
            ax.text(i - bar_w / 2, row["rmse"] + pad, f"{row['rmse']:.1f}", ha="center", va="bottom", fontsize=8.5)
            ax.text(i + bar_w / 2, row["mae"] + pad, f"{row['mae']:.1f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_ylim(0, max(stats_df["rmse"].max(), agg_rmse) * 1.24)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(stats_df[group_col])
    ax.set_title(title)
    ax.set_xlabel(group_col)
    ax.set_ylabel("Error (crews)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    _finalize_figure(fig, filename)