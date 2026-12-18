"""Validation checks that print status and halt execution on failure."""

import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# Data preparation checks
# ------------------------------------------------------------------
def check_required_columns(df, required_cols, name):
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"[CHECK FAILED] {name} is missing columns: {missing}")
    print(f"[CHECK OK] {name}: all {len(required_cols)} required columns present.")


def check_unique_id(df, id_col, name):
    n_dups = int(df.duplicated(subset=[id_col]).sum())
    if n_dups > 0:
        raise ValueError(f"[CHECK FAILED] {name} has {n_dups} duplicate '{id_col}' values.")
    print(f"[CHECK OK] {name}: {len(df)} rows, all '{id_col}' values unique.")


def check_no_nans(df, cols, name):
    nan_counts = df[cols].isna().sum()
    bad = nan_counts[nan_counts > 0]
    if len(bad) > 0:
        raise ValueError(f"[CHECK FAILED] {name} has unexpected NaNs:\n{bad}")
    print(f"[CHECK OK] {name}: 0 NaNs across {len(cols)} checked columns.")


def check_storms_cleaned(storms_raw, storms_clean, id_col):
    n_removed = len(storms_raw) - len(storms_clean)
    n_exact_dups = int(storms_clean.duplicated().sum())
    if n_exact_dups > 0:
        raise ValueError(f"[CHECK FAILED] storms_clean still has {n_exact_dups} duplicate rows.")
    check_unique_id(storms_clean, id_col, "storms_clean")
    print(f"[CHECK OK] storms_clean: removed {n_removed} exact duplicate rows.")


def check_forecasts_raw(fcst_48, expected_vendors, weather_vars, id_col):
    found_vendors = set(fcst_48["vendor"].unique())
    if found_vendors != set(expected_vendors):
        raise ValueError(
            f"[CHECK FAILED] Expected vendors {expected_vendors}, found {sorted(found_vendors)}."
        )

    n_key_dups = int(fcst_48.duplicated(subset=[id_col, "vendor", "lead_hours"]).sum())
    if n_key_dups > 0:
        raise ValueError(
            f"[CHECK FAILED] forecasts (48h) has {n_key_dups} duplicate (storm_id, vendor, lead_hours) rows."
        )

    check_no_nans(fcst_48, weather_vars, "forecasts (48h pre-pivot)")


def check_all_vendors_not_missing(df, weather_vars, vendors):
    for var in weather_vars:
        cols = [f"{var}_{v}" for v in vendors]
        all_missing = df[cols].isna().all(axis=1)
        if all_missing.any():
            n_bad = int(all_missing.sum())
            raise ValueError(
                f"[CHECK FAILED] {n_bad} storm(s) are missing all {len(vendors)} vendors for '{var}'."
            )
    print("[CHECK OK] Every storm has at least 1 vendor forecast for every weather variable.")


def check_outage_estimates_2021_plus(df, year_col, start_year, outage_cols):
    df_recent = df[df[year_col] >= start_year]
    if len(df_recent) == 0:
        raise ValueError(f"[CHECK FAILED] No rows found for {year_col} >= {start_year}.")
    check_no_nans(df_recent, outage_cols, f"outage estimates ({start_year}+)")


def check_merged_row_counts(df_merged, storms_clean, fcst_wide, model_estimates):
    counts = {
        "storms_clean": len(storms_clean),
        "fcst_wide": len(fcst_wide),
        "model_estimates": len(model_estimates),
        "df_merged": len(df_merged),
    }
    if len(set(counts.values())) != 1:
        raise ValueError(f"[CHECK FAILED] Inner merge changed row counts: {counts}")
    print(f"[CHECK OK] Inner merge preserved all {len(df_merged)} storms across all 3 datasets.")


def check_master_dataset(df, year_col, all_years, territory_col, valid_territories, required_cols):
    check_required_columns(df, required_cols, "df_master")
    check_no_nans(df, required_cols, "df_master")

    found_territories = set(df[territory_col].unique())
    if found_territories != valid_territories:
        raise ValueError(f"[CHECK FAILED] Unexpected territories: {sorted(found_territories)}")

    found_years = set(df[year_col].unique())
    if found_years != set(all_years):
        raise ValueError(f"[CHECK FAILED] Expected years {all_years}, found {sorted(found_years)}")

    print(
        f"[CHECK OK] df_master: {len(df)} storms, "
        f"years {min(all_years)}-{max(all_years)}, territories {sorted(found_territories)}."
    )


def check_rotating_splits(df, year_col, split_cols):
    n_folds = len(split_cols)
    valid_labels = {"train", "val", "test"}

    for col in split_cols:
        found = set(df[col].unique())
        if found != valid_labels:
            raise ValueError(f"[CHECK FAILED] {col} has unexpected labels: {found}")

    labels_per_year = df.groupby(year_col)[split_cols].nunique()
    if not (labels_per_year == 1).all().all():
        raise ValueError("[CHECK FAILED] Inconsistent split labels found within a single storm_year.")

    if not ((df[split_cols] == "test").sum(axis=1) == 1).all():
        raise ValueError("[CHECK FAILED] Every storm must be 'test' in exactly 1 fold.")
    if not ((df[split_cols] == "val").sum(axis=1) == 1).all():
        raise ValueError("[CHECK FAILED] Every storm must be 'val' in exactly 1 fold.")
    if not ((df[split_cols] == "train").sum(axis=1) == (n_folds - 2)).all():
        raise ValueError(f"[CHECK FAILED] Every storm must be 'train' in exactly {n_folds - 2} folds.")

    print(f"[CHECK OK] {n_folds}-fold rotating splits verified across {len(df)} storms.")


# ------------------------------------------------------------------
# Modeling & evaluation checks
# ------------------------------------------------------------------
def check_fold_data(fold_data, feature_cols, year_col, df_master):
    for split_col, fd in fold_data.items():
        X_train, X_val, X_test = fd["X_train"], fd["X_val"], fd["X_test"]

        if not (list(X_train.columns) == list(X_val.columns) == list(X_test.columns) == feature_cols):
            raise ValueError(f"[CHECK FAILED] Feature column mismatch in {split_col}.")

        for split_name, X_part in [("train", X_train), ("val", X_val), ("test", X_test)]:
            if X_part.isna().any().any():
                raise ValueError(f"[CHECK FAILED] NaNs found in X_{split_name} for {split_col}.")
            if not all(pd.api.types.is_numeric_dtype(X_part[c]) for c in X_part.columns):
                raise ValueError(f"[CHECK FAILED] Non-numeric feature in X_{split_name} for {split_col}.")

        idx_tr, idx_va, idx_te = set(X_train.index), set(X_val.index), set(X_test.index)
        if not (idx_tr.isdisjoint(idx_va) and idx_tr.isdisjoint(idx_te) and idx_va.isdisjoint(idx_te)):
            raise ValueError(f"[CHECK FAILED] Index overlap between train/val/test in {split_col}.")
        if len(idx_tr) + len(idx_va) + len(idx_te) != len(df_master):
            raise ValueError(f"[CHECK FAILED] Fold row count does not sum to df_master in {split_col}.")

        val_years = list(df_master.loc[X_val.index, year_col].unique())
        test_years = list(df_master.loc[X_test.index, year_col].unique())
        if val_years != [fd["val_year"]] or test_years != [fd["test_year"]]:
            raise ValueError(f"[CHECK FAILED] Year mismatch in {split_col}: val={val_years}, test={test_years}.")

    print(f"[CHECK OK] fold_data verified for {len(fold_data)} folds ({len(feature_cols)} numeric features).")


def check_cv_results(results_df, expected_n_combos):
    if len(results_df) != expected_n_combos:
        raise ValueError(f"[CHECK FAILED] Expected {expected_n_combos} CV rows, got {len(results_df)}.")
    if results_df["global_val_rmse"].isna().any():
        raise ValueError("[CHECK FAILED] NaNs found in global_val_rmse.")
    print(f"[CHECK OK] Hyperparameter tuning completed all {len(results_df)} combinations.")


def check_tree_mean_matches_predict(tree_preds, point_preds):
    if not np.allclose(tree_preds.mean(axis=1), point_preds):
        raise ValueError("[CHECK FAILED] Mean across individual trees did not match RF point predictions.")


def check_model_reload(model, reloaded_model, X_sample, model_path):
    if not np.allclose(model.predict(X_sample), reloaded_model.predict(X_sample)):
        raise ValueError(f"[CHECK FAILED] Reloaded model predictions differed for {model_path}.")

def check_pooled_predictions(df_test, df_val, df_master, pred_col, unc_cols, pooled_val_rmse, expected_val_rmse):
    for name, df_res in [("df_test_results", df_test), ("df_val_results", df_val)]:
        if len(df_res) != len(df_master):
            raise ValueError(
                f"[CHECK FAILED] {name} has {len(df_res)} rows, expected {len(df_master)}."
            )
        if not df_res.index.is_unique:
            n_dup_idx = int(df_res.index.duplicated().sum())
            raise ValueError(
                f"[CHECK FAILED] {name} has {n_dup_idx} duplicate index values."
            )
        check_no_nans(df_res, [pred_col] + unc_cols, name)

    if not np.isclose(pooled_val_rmse, expected_val_rmse, rtol=1e-6):
        raise ValueError(
            f"[CHECK FAILED] Pooled val RMSE ({pooled_val_rmse:.4f}) != CV RMSE ({expected_val_rmse:.4f})."
        )
    print(f"[CHECK OK] Pooled test & val predictions verified ({len(df_test)} storms; val RMSE matches CV).")


def check_bucket_summary(bucket_df, expected_total_n):
    total_bucket_n = int(bucket_df["n_storms"].sum())
    if total_bucket_n != expected_total_n:
        raise ValueError(f"[CHECK FAILED] Bucket storm sum ({total_bucket_n}) != {expected_total_n}.")
    if not np.isclose(bucket_df["cum_pct_sse"].iloc[-1], 100.0):
        raise ValueError("[CHECK FAILED] Cumulative % SSE across buckets does not sum to 100%.")
    print(f"[CHECK OK] Bucket summary verified ({len(bucket_df)} buckets, n={total_bucket_n}, SSE=100%).")