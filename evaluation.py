"""Compute model metrics, baseline comparisons, buckets, uncertainty tiers, and outage model audit."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

import checks
import config


def summarize_overall_test_performance(df_test_results):
    pred_col = f"pred_{config.TARGET_COL}"
    y_true = df_test_results[config.TARGET_COL]
    y_pred = df_test_results[pred_col]

    metrics = {
        "rmse": root_mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "median_ae": float(df_test_results["abs_error"].median()),
        "mean_bias": float(df_test_results["error_pred_minus_actual"].mean()),
        "r2": r2_score(y_true, y_pred),
    }

    print(f"\n=== Overall Pooled 7-Fold Test Performance (Slide 19, n={len(df_test_results)}) ===")
    print(f"RMSE:            {metrics['rmse']:,.2f} crews")
    print(f"MAE:             {metrics['mae']:,.2f} crews")
    print(f"Median AE:       {metrics['median_ae']:,.2f} crews")
    print(f"Mean Bias (P-A): {metrics['mean_bias']:+,.2f} crews")
    print(f"R^2:             {metrics['r2']:.3f}")
    return metrics


def evaluate_rf_vs_mean_baseline(df_test_results):
    pred_col = f"pred_{config.TARGET_COL}"
    y_true = df_test_results[config.TARGET_COL].to_numpy()
    y_rf = df_test_results[pred_col].to_numpy()
    y_base = df_test_results["baseline_pred"].to_numpy()

    rf_rmse = root_mean_squared_error(y_true, y_rf)
    base_rmse = root_mean_squared_error(y_true, y_base)
    rf_mae = mean_absolute_error(y_true, y_rf)
    base_mae = mean_absolute_error(y_true, y_base)

    rf_abs = np.abs(y_true - y_rf)
    base_abs = np.abs(y_true - y_base)
    rf_med_ae = float(np.median(rf_abs))
    base_med_ae = float(np.median(base_abs))

    r2_oos = 1.0 - (rf_rmse ** 2) / (base_rmse ** 2)
    r2_standard = r2_score(y_true, y_rf)
    win_rate_pct = 100.0 * np.mean(rf_abs < base_abs)

    summary_df = pd.DataFrame(
        [
            {
                "metric": "RMSE (crews)",
                "rf_model": rf_rmse,
                "mean_baseline": base_rmse,
                "diff_rf_minus_base": rf_rmse - base_rmse,
                "skill_pct_reduction": 100.0 * (1.0 - rf_rmse / base_rmse),
            },
            {
                "metric": "MAE (crews)",
                "rf_model": rf_mae,
                "mean_baseline": base_mae,
                "diff_rf_minus_base": rf_mae - base_mae,
                "skill_pct_reduction": 100.0 * (1.0 - rf_mae / base_mae),
            },
            {
                "metric": "Median AE (crews)",
                "rf_model": rf_med_ae,
                "mean_baseline": base_med_ae,
                "diff_rf_minus_base": rf_med_ae - base_med_ae,
                "skill_pct_reduction": 100.0 * (1.0 - rf_med_ae / base_med_ae),
            },
        ]
    )

    print(f"\n=== RF vs. Fold-Train Mean Baseline (n={len(y_true)}) ===")
    print(summary_df.round(2).to_string(index=False))
    print(f"Out-of-Sample R^2: {r2_oos:.3f} | Standard R^2: {r2_standard:.3f} | Win rate: {win_rate_pct:.1f}%")

    # Paired storm-level bootstrap 95% CIs
    rng = np.random.default_rng(config.RANDOM_STATE)
    n_boot = config.BOOTSTRAP_RESAMPLES
    n = len(y_true)
    rf_sq = (y_true - y_rf) ** 2
    base_sq = (y_true - y_base) ** 2

    boot_rmse_gain = np.empty(n_boot)
    boot_mae_gain = np.empty(n_boot)
    boot_r2_oos = np.empty(n_boot)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        b_rf_mse = rf_sq[idx].mean()
        b_base_mse = base_sq[idx].mean()
        boot_rmse_gain[b] = np.sqrt(b_base_mse) - np.sqrt(b_rf_mse)
        boot_mae_gain[b] = base_abs[idx].mean() - rf_abs[idx].mean()
        boot_r2_oos[b] = 1.0 - (b_rf_mse / b_base_mse)

    print(f"\n=== Paired Bootstrap 95% CIs ({n_boot:,} resamples; > 0 favors RF) ===")
    print(
        f"RMSE gain: {(base_rmse - rf_rmse):+.2f} "
        f"[{np.percentile(boot_rmse_gain, 2.5):+.2f}, {np.percentile(boot_rmse_gain, 97.5):+.2f}]"
    )
    print(
        f"MAE gain:  {(base_mae - rf_mae):+.2f} "
        f"[{np.percentile(boot_mae_gain, 2.5):+.2f}, {np.percentile(boot_mae_gain, 97.5):+.2f}]"
    )
    print(
        f"OOS R^2:   {r2_oos:+.3f} "
        f"[{np.percentile(boot_r2_oos, 2.5):+.3f}, {np.percentile(boot_r2_oos, 97.5):+.3f}]"
    )

    # Per-year comparison
    year_rows = []
    for yr, g in df_test_results.groupby(config.YEAR_COL):
        yt = g[config.TARGET_COL].to_numpy()
        yrf = g[pred_col].to_numpy()
        yb = g["baseline_pred"].to_numpy()
        g_rf_rmse = root_mean_squared_error(yt, yrf)
        g_base_rmse = root_mean_squared_error(yt, yb)
        g_rf_mae = mean_absolute_error(yt, yrf)
        g_base_mae = mean_absolute_error(yt, yb)
        year_rows.append(
            {
                config.YEAR_COL: yr,
                "n_storms": len(g),
                "rf_rmse": g_rf_rmse,
                "base_rmse": g_base_rmse,
                "rmse_skill_pct": 100.0 * (1.0 - g_rf_rmse / g_base_rmse),
                "rf_mae": g_rf_mae,
                "base_mae": g_base_mae,
                "mae_skill_pct": 100.0 * (1.0 - g_rf_mae / g_base_mae),
                "r2_oos": 1.0 - (g_rf_rmse ** 2) / (g_base_rmse ** 2),
            }
        )

    year_comp_df = pd.DataFrame(year_rows)
    print("\n=== Per-Year RF vs. Mean Baseline ===")
    print(year_comp_df.round(2).to_string(index=False))
    return summary_df, year_comp_df


def _assign_non_zero_quantile_buckets(df, value_col, quantiles):
    if (df[value_col] < 0).any():
        raise ValueError(f"[CHECK FAILED] Negative values found in '{value_col}'.")

    df_out = df.copy()
    zero_mask = df_out[value_col] == 0
    nonzero_vals = df_out.loc[~zero_mask, value_col]

    df_out["bucket_id"] = np.nan
    if zero_mask.any():
        df_out.loc[zero_mask, "bucket_id"] = 0

    if len(nonzero_vals) > 0:
        bin_edges = [0.0]
        prev_edge = 0.0
        for q in quantiles:
            edge = float(np.quantile(nonzero_vals, q))
            if edge > prev_edge:
                bin_edges.append(edge)
                prev_edge = edge
        bin_edges[-1] = max(bin_edges[-1], float(nonzero_vals.max()))

        nz_codes = pd.cut(
            nonzero_vals,
            bins=bin_edges,
            labels=range(1, len(bin_edges)),
            right=True,
            include_lowest=False,
        )
        if nz_codes.isna().any():
            raise ValueError("[CHECK FAILED] Some non-zero rows failed bucket assignment.")
        df_out.loc[~zero_mask, "bucket_id"] = nz_codes.astype(int)

    if df_out["bucket_id"].isna().any():
        raise ValueError("[CHECK FAILED] Some rows were left unbucketed.")
    df_out["bucket_id"] = df_out["bucket_id"].astype(int)
    return df_out


def build_bucket_summary(df, actual_col, pred_col, quantiles, comma_labels=False):
    df_bucketed = _assign_non_zero_quantile_buckets(df, actual_col, quantiles)
    err = df_bucketed[pred_col] - df_bucketed[actual_col]
    df_bucketed["_err"] = err
    df_bucketed["_sq_err"] = err ** 2

    total_n = len(df_bucketed)
    total_sse = df_bucketed["_sq_err"].sum()
    fmt = ",.0f" if comma_labels else ".0f"

    rows = []
    for bid in sorted(df_bucketed["bucket_id"].unique()):
        sub = df_bucketed[df_bucketed["bucket_id"] == bid]
        lo, hi = sub[actual_col].min(), sub[actual_col].max()
        range_lbl = "0" if bid == 0 else (f"{lo:{fmt}}" if lo == hi else f"{lo:{fmt}}–{hi:{fmt}}")
        rows.append(
            {
                "bucket_id": bid,
                "range_label": range_lbl,
                "x_label": f"{range_lbl}\n(n={len(sub)})",
                "n_storms": len(sub),
                "pct_of_storms": 100.0 * len(sub) / total_n,
                "pct_of_total_sse": 100.0 * sub["_sq_err"].sum() / total_sse,
                "rmse": root_mean_squared_error(sub[actual_col], sub[pred_col]),
                "mae": mean_absolute_error(sub[actual_col], sub[pred_col]),
                "bias_pred_minus_act": sub["_err"].mean(),
            }
        )

    bucket_df = pd.DataFrame(rows)
    bucket_df["cum_pct_sse"] = bucket_df["pct_of_total_sse"].cumsum()
    checks.check_bucket_summary(bucket_df, total_n)
    return df_bucketed.drop(columns=["_err", "_sq_err"]), bucket_df


def build_group_error_summary(df, group_col, actual_col, pred_col, order=None, sort_by=None):
    df_tmp = df.copy()
    df_tmp[group_col] = df_tmp[group_col].fillna("Missing")
    df_tmp["_sq_err"] = (df_tmp[pred_col] - df_tmp[actual_col]) ** 2

    total_n = len(df_tmp)
    total_sse = df_tmp["_sq_err"].sum()
    groups = order if order is not None else sorted(df_tmp[group_col].unique())

    rows = []
    for g_val in groups:
        sub = df_tmp[df_tmp[group_col] == g_val]
        rows.append(
            {
                group_col: g_val,
                "n_storms": len(sub),
                "pct_of_storms": 100.0 * len(sub) / total_n,
                "pct_of_total_sse": 100.0 * sub["_sq_err"].sum() / total_sse,
                "rmse": root_mean_squared_error(sub[actual_col], sub[pred_col]),
                "mae": mean_absolute_error(sub[actual_col], sub[pred_col]),
            }
        )

    stats_df = pd.DataFrame(rows)
    if sort_by is not None:
        stats_df = stats_df.sort_values(sort_by, ascending=False).reset_index(drop=True)
    return stats_df


def evaluate_uncertainty_tiers(df_test_results):
    pred_col = f"pred_{config.TARGET_COL}"
    df_out = df_test_results.copy()

    if config.USE_UNCERTAINTY_TERTILES:
        q33, q67 = df_out["pi80_width"].quantile([1 / 3, 2 / 3])
    else:
        q33, q67 = config.FIXED_UNCERTAINTY_CUTOFFS

    if not (q33 < q67):
        raise ValueError(f"[CHECK FAILED] Uncertainty cutoffs must increase: q33={q33}, q67={q67}.")

    base_tiers = ["Low", "Medium", "High"]
    raw_tiers = pd.cut(
        df_out["pi80_width"],
        bins=[-np.inf, q33, q67, np.inf],
        labels=base_tiers,
        include_lowest=True,
        right=True,
    )
    if raw_tiers.isna().any():
        raise ValueError("[CHECK FAILED] Some storms were not assigned an uncertainty tier.")

    tier_counts = raw_tiers.value_counts()
    range_texts = {"Low": f"≤ {q33:.1f}", "Medium": f"{q33:.1f}–{q67:.1f}", "High": f"> {q67:.1f}"}
    label_map = {
        tier: f"{tier}\n({range_texts[tier]}, n={int(tier_counts[tier])})"
        for tier in base_tiers
    }
    tier_labels = [label_map[t] for t in base_tiers]
    df_out["uncertainty_tier"] = raw_tiers.cat.rename_categories(label_map)

    rows = []
    for label in tier_labels:
        sub = df_out[df_out["uncertainty_tier"] == label]
        rows.append(
            {
                "tier_label": label,
                "n_storms": len(sub),
                "rmse": root_mean_squared_error(sub[config.TARGET_COL], sub[pred_col]),
                "mae": mean_absolute_error(sub[config.TARGET_COL], sub[pred_col]),
            }
        )

    unc_summary_df = pd.DataFrame(rows)
    print("\n=== Performance by Tree Uncertainty Tier (Slide 25) ===")
    print(unc_summary_df.assign(tier_label=unc_summary_df["tier_label"].str.replace("\n", " ")).round(1).to_string(index=False))
    return df_out, unc_summary_df


def evaluate_outage_model(df_master):
    df_out = df_master[df_master[config.YEAR_COL] >= config.OUTAGE_START_YEAR].copy()
    df_out = df_out.dropna(subset=[config.OUTAGE_ACTUAL_COL, config.OUTAGE_PRED_COL]).copy()

    print(
        f"\n=== Internal Outage Model Audit ({config.OUTAGE_START_YEAR}+, n={len(df_out)}, Slides 27-28) ==="
    )
    print(
        f"Outage RMSE: {root_mean_squared_error(df_out[config.OUTAGE_ACTUAL_COL], df_out[config.OUTAGE_PRED_COL]):,.1f} | "
        f"MAE: {mean_absolute_error(df_out[config.OUTAGE_ACTUAL_COL], df_out[config.OUTAGE_PRED_COL]):,.1f}"
    )

    _, outage_bucket_df = build_bucket_summary(
        df_out,
        actual_col=config.OUTAGE_ACTUAL_COL,
        pred_col=config.OUTAGE_PRED_COL,
        quantiles=config.NON_ZERO_QUANTILES,
        comma_labels=True,
    )
    outage_type_df = build_group_error_summary(
        df_out,
        group_col=config.STORM_TYPE_COL,
        actual_col=config.OUTAGE_ACTUAL_COL,
        pred_col=config.OUTAGE_PRED_COL,
        sort_by="pct_of_total_sse",
    )
    return len(df_out), outage_bucket_df, outage_type_df