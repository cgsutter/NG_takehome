"""Project-wide configuration constants."""

import os

# Input data paths
STORMS_PATH = "data/candidate/storms.csv"
FORECASTS_PATH = "data/candidate/forecasts.csv"
MODEL_ESTIMATES_PATH = "data/candidate/model_estimates.csv"

# Refactored output directory (separate from original files for easy comparison)
OUTPUT_DIR = "outputs_refactored"
MODEL_DIR = os.path.join(OUTPUT_DIR, "saved_models")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

MASTER_SPLITS_PATH = os.path.join(OUTPUT_DIR, "df_master_splits_rotating.csv")
CV_RESULTS_PATH = os.path.join(OUTPUT_DIR, "rf_cv_results_rotating.csv")
TEST_PREDS_PATH = os.path.join(OUTPUT_DIR, "rf_test_all_years_predictions.csv")
VAL_PREDS_PATH = os.path.join(OUTPUT_DIR, "rf_val_all_years_predictions.csv")
FOLD_METRICS_PATH = os.path.join(OUTPUT_DIR, "rf_fold_summary_metrics.csv")
IMPORTANCE_PATH = os.path.join(OUTPUT_DIR, "rf_feature_importances_7fold.csv")

# Plot behavior
SAVE_FIGURES = True
SHOW_FIGURES = False

# Core column names
ID_COL = "storm_id"
YEAR_COL = "storm_year"
TARGET_COL = "external_crews_total"
TERRITORY_COL = "territory"
STORM_TYPE_COL = "storm_type"

# Forecast settings & weather variables
LEAD_HOURS = 48
VENDORS = ["A", "B", "C"]
WEATHER_VARS = [
    "fcst_wind_gust_mph",
    "fcst_snowfall_in",
    "fcst_rainfall_in",
    "fcst_low_temp_f",
]
FORECAST_COLS = [
    f"{var}_{vendor}"
    for var in WEATHER_VARS
    for vendor in VENDORS
]

# Exact 13 ML model input features
MODEL_FEATURE_COLS = FORECAST_COLS + ["territory_NE"]

# Cross-validation years & valid categories
ALL_YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
VALID_TERRITORIES = {"NY", "NE"}

# Internal outage model audit settings (Slides 27-28)
OUTAGE_START_YEAR = 2021
OUTAGE_ACTUAL_COL = "peak_customers_out"
OUTAGE_PRED_COL = "pred_peak_customers_out"
OUTAGE_RESTORE_PRED_COL = "pred_hours_to_95pct_restore"

# Random Forest tuning & training settings
N_ESTIMATORS = 500
RANDOM_STATE = 42
CRITERION = "squared_error"
RF_PARAM_GRID = {
    "max_depth": [5, 8, None], # 
    "max_features": ["sqrt", 0.5, 1.0], #
    "min_samples_leaf": [1, 5, 10], #
}

# Evaluation settings
NON_ZERO_QUANTILES = [0.25, 0.50, 0.75, 0.90, 1.0]
BOOTSTRAP_RESAMPLES = 5000
USE_UNCERTAINTY_TERTILES = True
FIXED_UNCERTAINTY_CUTOFFS = (40.0, 120.0)