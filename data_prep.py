"""Load, clean, impute, merge, and split the storm, forecast, and outage datasets."""

import os
import pandas as pd

import checks
import config


def load_and_clean_storms(filepath):
    storms_raw = pd.read_csv(filepath)
    storms_clean = storms_raw.drop_duplicates().copy()

    storms_clean[config.YEAR_COL] = pd.to_datetime(storms_clean["start_date"]).dt.year
    storms_clean["territory_NE"] = (storms_clean[config.TERRITORY_COL] == "NE").astype(int)

    checks.check_storms_cleaned(storms_raw, storms_clean, config.ID_COL)
    return storms_clean


def _label_missing_vendors(df, weather_vars, vendors):
    missing_flags = {}
    for vendor in vendors:
        vendor_cols = [f"{var}_{vendor}" for var in weather_vars]
        missing_flags[vendor] = df[vendor_cols].isna().any(axis=1)

    labels = []
    for i in range(len(df)):
        missing = [v for v in vendors if missing_flags[v].iloc[i]]
        labels.append(",".join(missing) if missing else "none")
    return labels


def load_and_clean_forecasts(filepath):
    fcst_raw = pd.read_csv(filepath)
    fcst_48 = fcst_raw[fcst_raw["lead_hours"] == config.LEAD_HOURS].copy()

    checks.check_forecasts_raw(
        fcst_48,
        expected_vendors=config.VENDORS,
        weather_vars=config.WEATHER_VARS,
        id_col=config.ID_COL,
    )

    # Pivot so each vendor's 48h forecast is in its own column (12 features)
    fcst_wide = fcst_48.pivot(
        index=config.ID_COL,
        columns="vendor",
        values=config.WEATHER_VARS,
    )
    fcst_wide.columns = [f"{var}_{vendor}" for var, vendor in fcst_wide.columns]
    fcst_wide = fcst_wide.reset_index()

    # Track missing vendors before imputation
    fcst_wide["impute_vendor"] = _label_missing_vendors(
        fcst_wide, config.WEATHER_VARS, config.VENDORS
    )
    n_imputed = int((fcst_wide["impute_vendor"] != "none").sum())
    pct_imputed = 100.0 * n_imputed / len(fcst_wide)
    print(f"[INFO] Forecasts missing >=1 vendor: {n_imputed}/{len(fcst_wide)} ({pct_imputed:.1f}%).")

    # Impute missing vendor forecasts with the same-storm mean of available vendors
    checks.check_all_vendors_not_missing(fcst_wide, config.WEATHER_VARS, config.VENDORS)
    for var in config.WEATHER_VARS:
        cols = [f"{var}_{v}" for v in config.VENDORS]
        row_mean = fcst_wide[cols].mean(axis=1)
        for col in cols:
            fcst_wide[col] = fcst_wide[col].fillna(row_mean)

    checks.check_no_nans(fcst_wide, config.FORECAST_COLS, "forecasts (post-imputation)")
    checks.check_unique_id(fcst_wide, config.ID_COL, "forecasts_wide")
    return fcst_wide


def load_model_estimates(filepath):
    model_estimates = pd.read_csv(filepath)
    checks.check_unique_id(model_estimates, config.ID_COL, "model_estimates")
    return model_estimates


def add_rotating_year_splits(df, year_col, all_years):
    n_folds = len(all_years)
    fold_plan = [
        (all_years[i], all_years[(i + 1) % n_folds])
        for i in range(n_folds)
    ]
    split_cols = []

    for test_yr, val_yr in fold_plan:
        col_name = f"split_test{test_yr}_val{val_yr}"
        split_cols.append(col_name)

        train_yrs = [yr for yr in all_years if yr not in (test_yr, val_yr)]
        df[col_name] = None
        df.loc[df[year_col] == test_yr, col_name] = "test"
        df.loc[df[year_col] == val_yr, col_name] = "val"
        df.loc[df[year_col].isin(train_yrs), col_name] = "train"

    checks.check_rotating_splits(df, year_col, split_cols)
    return df, fold_plan, split_cols


def prepare_master_dataset(save_csv=True):
    storms_clean = load_and_clean_storms(config.STORMS_PATH)
    fcst_wide = load_and_clean_forecasts(config.FORECASTS_PATH)
    model_estimates = load_model_estimates(config.MODEL_ESTIMATES_PATH)

    df_master = (
        storms_clean
        .merge(fcst_wide, on=config.ID_COL, how="inner")
        .merge(model_estimates, on=config.ID_COL, how="inner")
    )

    checks.check_merged_row_counts(df_master, storms_clean, fcst_wide, model_estimates)
    checks.check_outage_estimates_2021_plus(
        df_master,
        year_col=config.YEAR_COL,
        start_year=config.OUTAGE_START_YEAR,
        outage_cols=[config.OUTAGE_PRED_COL, config.OUTAGE_RESTORE_PRED_COL],
    )

    df_master, fold_plan, split_cols = add_rotating_year_splits(
        df_master, config.YEAR_COL, config.ALL_YEARS
    )

    required_cols = (
        [config.ID_COL, config.YEAR_COL, config.TARGET_COL, config.TERRITORY_COL]
        + config.MODEL_FEATURE_COLS
        + split_cols
    )
    checks.check_master_dataset(
        df_master,
        year_col=config.YEAR_COL,
        all_years=config.ALL_YEARS,
        territory_col=config.TERRITORY_COL,
        valid_territories=config.VALID_TERRITORIES,
        required_cols=required_cols,
    )

    if save_csv:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        df_master.to_csv(config.MASTER_SPLITS_PATH, index=False)
        print(f"[SAVED] {config.MASTER_SPLITS_PATH} ({len(df_master)} rows, {df_master.shape[1]} cols)")

    return df_master, fold_plan, split_cols