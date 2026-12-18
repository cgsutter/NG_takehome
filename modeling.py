"""Build CV folds, tune Random Forest hyperparameters, and train final fold models."""

import itertools
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

import checks
import config


def build_fold_data(df_master, fold_plan, split_cols):
    fold_data = {}

    for (test_yr, val_yr), split_col in zip(fold_plan, split_cols):
        train_df = df_master[df_master[split_col] == "train"]
        val_df = df_master[df_master[split_col] == "val"]
        test_df = df_master[df_master[split_col] == "test"]

        fold_data[split_col] = {
            "test_year": test_yr,
            "val_year": val_yr,
            "X_train": train_df[config.MODEL_FEATURE_COLS].copy(),
            "y_train": train_df[config.TARGET_COL].copy(),
            "X_val": val_df[config.MODEL_FEATURE_COLS].copy(),
            "y_val": val_df[config.TARGET_COL].copy(),
            "X_test": test_df[config.MODEL_FEATURE_COLS].copy(),
            "y_test": test_df[config.TARGET_COL].copy(),
        }

    checks.check_fold_data(fold_data, config.MODEL_FEATURE_COLS, config.YEAR_COL, df_master)
    return fold_data


def _evaluate_param_set_7fold(fold_data, split_cols, max_depth, max_features, min_samples_leaf, n_total):
    all_val_actuals = []
    all_val_preds = []
    fold_val_rmses = {}
    fold_train_rmses = []

    for split_col in split_cols:
        fd = fold_data[split_col]

        model = RandomForestRegressor(
            n_estimators=config.N_ESTIMATORS,
            max_depth=max_depth,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            criterion=config.CRITERION,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(fd["X_train"], fd["y_train"])

        val_preds = model.predict(fd["X_val"])
        train_preds = model.predict(fd["X_train"])

        all_val_actuals.append(fd["y_val"].to_numpy())
        all_val_preds.append(val_preds)

        fold_val_rmses[f"rmse_val{fd['val_year']}"] = root_mean_squared_error(fd["y_val"], val_preds)
        fold_train_rmses.append(root_mean_squared_error(fd["y_train"], train_preds))

    y_val_all = np.concatenate(all_val_actuals)
    y_pred_all = np.concatenate(all_val_preds)
    if len(y_pred_all) != n_total:
        raise ValueError(f"[CHECK FAILED] Expected {n_total} pooled val predictions, got {len(y_pred_all)}.")

    global_val_rmse = root_mean_squared_error(y_val_all, y_pred_all)
    mean_train_rmse = float(np.mean(fold_train_rmses))

    metrics = {
        "global_val_rmse": global_val_rmse,
        "mean_train_rmse": mean_train_rmse,
        "train_val_gap": global_val_rmse - mean_train_rmse,
        "n_val_obs": len(y_pred_all),
    }
    metrics.update(fold_val_rmses)
    return metrics


def run_hyperparameter_tuning(df_master, fold_data, split_cols, save_csv=True):
    grid_keys = list(config.RF_PARAM_GRID.keys())
    param_combos = [
        dict(zip(grid_keys, values))
        for values in itertools.product(*config.RF_PARAM_GRID.values())
    ]

    print(
        f"\nRunning {len(param_combos)} hyperparameter combinations "
        f"({len(param_combos) * len(split_cols)} total fits)..."
    )

    results = []
    for combo_id, params in enumerate(param_combos, start=1):
        metrics = _evaluate_param_set_7fold(
            fold_data=fold_data,
            split_cols=split_cols,
            max_depth=params["max_depth"],
            max_features=params["max_features"],
            min_samples_leaf=params["min_samples_leaf"],
            n_total=len(df_master),
        )

        row = {
            "combo_id": combo_id,
            "n_features": len(config.MODEL_FEATURE_COLS),
            "criterion": config.CRITERION,
            "max_depth": "None" if params["max_depth"] is None else params["max_depth"],
            "max_features": params["max_features"],
            "min_samples_leaf": params["min_samples_leaf"],
            "n_estimators": config.N_ESTIMATORS,
            **metrics,
        }
        results.append(row)

        print(
            f"[{combo_id:02d}/{len(param_combos)}] "
            f"depth={str(row['max_depth']):>4} | feat={str(row['max_features']):>4} | "
            f"leaf={row['min_samples_leaf']:>2} -> val_rmse={row['global_val_rmse']:,.1f}", flush = True
        )

    results_df = (
        pd.DataFrame(results)
        .sort_values("global_val_rmse", ascending=True)
        .reset_index(drop=True)
    )
    results_df.insert(0, "rank", range(1, len(results_df) + 1))

    checks.check_cv_results(results_df, len(param_combos))

    if save_csv:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        results_df.to_csv(config.CV_RESULTS_PATH, index=False)
        print(f"[SAVED] {config.CV_RESULTS_PATH}")

    best = results_df.iloc[0]
    print(
        f"\nWinning hyperparameters: max_depth={best['max_depth']}, "
        f"max_features={best['max_features']}, min_samples_leaf={int(best['min_samples_leaf'])} "
        f"(global_val_rmse={best['global_val_rmse']:,.2f})"
    )
    return results_df


def get_best_params(results_df):
    best_row = results_df.iloc[0]
    max_depth = None if str(best_row["max_depth"]) == "None" else int(best_row["max_depth"])
    max_features = (
        "sqrt" if best_row["max_features"] == "sqrt" else float(best_row["max_features"])
    )
    min_samples_leaf = int(best_row["min_samples_leaf"])

    best_params = {
        "n_estimators": config.N_ESTIMATORS,
        "max_depth": max_depth,
        "max_features": max_features,
        "min_samples_leaf": min_samples_leaf,
        "criterion": config.CRITERION,
        "random_state": config.RANDOM_STATE,
        "n_jobs": -1,
    }
    return best_params, float(best_row["global_val_rmse"])


def _extract_tree_uncertainty(model, X_df, y_series, point_preds):
    X_arr = X_df.to_numpy()
    tree_preds = np.column_stack([tree.predict(X_arr) for tree in model.estimators_])
    checks.check_tree_mean_matches_predict(tree_preds, point_preds)

    p10 = np.percentile(tree_preds, 10, axis=1)
    p50 = np.percentile(tree_preds, 50, axis=1)
    p90 = np.percentile(tree_preds, 90, axis=1)
    tree_std = tree_preds.std(axis=1)
    pi80_width = p90 - p10

    y_arr = y_series.to_numpy()
    in_p10_p90 = (y_arr >= p10) & (y_arr <= p90)

    return {
        "pred_p10": p10,
        "pred_p50": p50,
        "pred_p90": p90,
        "pred_tree_std": tree_std,
        "pi80_width": pi80_width,
        "in_p10_p90": in_p10_p90,
    }


def _build_prediction_slice(df_master, index, actuals, preds, unc_dict, split_col, baseline_preds=None):
    pred_col = f"pred_{config.TARGET_COL}"
    err = preds - actuals.to_numpy()

    df_slice = df_master.loc[index].copy()
    df_slice[pred_col] = preds
    for col_name, values in unc_dict.items():
        df_slice[col_name] = values
    if baseline_preds is not None:
        df_slice["baseline_pred"] = baseline_preds
    df_slice["error_pred_minus_actual"] = err
    df_slice["abs_error"] = np.abs(err)
    df_slice["sq_error"] = err ** 2
    df_slice["eval_fold"] = split_col
    return df_slice


def _summarize_feature_importances(fold_importances):
    imp_matrix = pd.concat(fold_importances, axis=1)
    imp_summary = pd.DataFrame(
        {
            "feature": imp_matrix.index,
            "mean_importance_pct": (imp_matrix.mean(axis=1) * 100).values,
            "std_importance_pct": (imp_matrix.std(axis=1) * 100).values,
        }
    ).sort_values("mean_importance_pct", ascending=False).reset_index(drop=True)

    def get_var_group(col_name):
        if col_name.endswith(("_A", "_B", "_C")):
            return col_name.rsplit("_", 1)[0]
        return col_name

    imp_summary["var_group"] = imp_summary["feature"].apply(get_var_group)
    group_imp = (
        imp_summary.groupby("var_group", as_index=False)["mean_importance_pct"]
        .sum()
        .sort_values("mean_importance_pct", ascending=False)
        .reset_index(drop=True)
    )
    return imp_summary.drop(columns=["var_group"]), group_imp


def train_and_evaluate_final_models(
    df_master, fold_data, split_cols, best_params, expected_val_rmse, save_outputs=True
):
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    pred_col = f"pred_{config.TARGET_COL}"

    test_frames = []
    val_frames = []
    fold_metrics_rows = []
    fold_importances = []

    for idx, split_col in enumerate(split_cols, start=1):
        print(f"[MODEL] Training final fold {idx}/{len(split_cols)}: {split_col}...", flush=True)

        fd = fold_data[split_col]
        model = RandomForestRegressor(**best_params)
        model.fit(fd["X_train"], fd["y_train"])

        model_path = os.path.join(config.MODEL_DIR, f"rf_best_{split_col}.joblib")
        if save_outputs:
            joblib.dump(model, model_path)
            reloaded = joblib.load(model_path)
            checks.check_model_reload(model, reloaded, fd["X_train"].iloc[:5], model_path)

        train_preds = model.predict(fd["X_train"])
        val_preds = model.predict(fd["X_val"])
        test_preds = model.predict(fd["X_test"])

        test_unc = _extract_tree_uncertainty(model, fd["X_test"], fd["y_test"], test_preds)
        val_unc = _extract_tree_uncertainty(model, fd["X_val"], fd["y_val"], val_preds)

        # Leak-free naive baseline: mean of this fold's training target
        baseline_test_preds = np.full(len(fd["y_test"]), float(fd["y_train"].mean()))
        test_err = test_preds - fd["y_test"].to_numpy()

        fold_metrics_rows.append(
            {
                "split_col": split_col,
                "test_year": fd["test_year"],
                "val_year": fd["val_year"],
                "n_train": len(fd["y_train"]),
                "n_val": len(fd["y_val"]),
                "n_test": len(fd["y_test"]),
                "train_rmse": root_mean_squared_error(fd["y_train"], train_preds),
                "train_mae": mean_absolute_error(fd["y_train"], train_preds),
                "val_rmse": root_mean_squared_error(fd["y_val"], val_preds),
                "val_mae": mean_absolute_error(fd["y_val"], val_preds),
                "test_rmse": root_mean_squared_error(fd["y_test"], test_preds),
                "test_mae": mean_absolute_error(fd["y_test"], test_preds),
                "test_median_ae": float(np.median(np.abs(test_err))),
                "test_bias_pred_minus_act": float(np.mean(test_err)),
                "test_r2": r2_score(fd["y_test"], test_preds),
                "test_med_pi80_width": float(np.median(test_unc["pi80_width"])),
                "test_p10_p90_cov_pct": float(100.0 * np.mean(test_unc["in_p10_p90"])),
                "baseline_test_rmse": root_mean_squared_error(fd["y_test"], baseline_test_preds),
                "baseline_test_mae": mean_absolute_error(fd["y_test"], baseline_test_preds),
                "model_path": model_path,
            }
        )

        fold_importances.append(
            pd.Series(model.feature_importances_, index=config.MODEL_FEATURE_COLS, name=split_col)
        )

        test_frames.append(
            _build_prediction_slice(
                df_master, fd["X_test"].index, fd["y_test"], test_preds, test_unc, split_col, baseline_test_preds
            )
        )
        val_frames.append(
            _build_prediction_slice(
                df_master, fd["X_val"].index, fd["y_val"], val_preds, val_unc, split_col
            )
        )

    df_test_results = pd.concat(test_frames).sort_index()
    df_val_results = pd.concat(val_frames).sort_index()
    fold_metrics_df = pd.DataFrame(fold_metrics_rows)
    imp_summary, group_imp = _summarize_feature_importances(fold_importances)

    pooled_val_rmse = root_mean_squared_error(df_val_results[config.TARGET_COL], df_val_results[pred_col])
    unc_cols = ["pred_p10", "pred_p50", "pred_p90", "pred_tree_std", "pi80_width", "in_p10_p90"]
    checks.check_pooled_predictions(
        df_test_results, df_val_results, df_master, pred_col, unc_cols, pooled_val_rmse, expected_val_rmse
    )

    if save_outputs:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        df_test_results.to_csv(config.TEST_PREDS_PATH, index=False)
        df_val_results.to_csv(config.VAL_PREDS_PATH, index=False)
        fold_metrics_df.to_csv(config.FOLD_METRICS_PATH, index=False)
        imp_summary.to_csv(config.IMPORTANCE_PATH, index=False)
        print(f"[SAVED] Prediction, fold-metric, and importance CSVs in '{config.OUTPUT_DIR}/'.")

    print("\n=== Mean Feature Importance Across 7 Fold Models (Slide 26) ===")
    print(imp_summary.round(2).to_string(index=False))
    print("\n=== Grouped Mean Feature Importance (Slide 26) ===")
    print(group_imp.round(2).to_string(index=False))

    return df_test_results, df_val_results, fold_metrics_df, imp_summary, group_imp