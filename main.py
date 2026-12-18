"""Main entry point running the full National Grid crew request pipeline."""

import config
import data_prep
import evaluation
import modeling
import plotting


def main():
    # 1. Data loading, cleaning, vendor imputation, and 7-fold rotating splits
    df_master, fold_plan, split_cols = data_prep.prepare_master_dataset(save_csv=True)

    # 2. Data audit plots (Slides 6 & 10)
    plotting.plot_crew_usage_by_year(df_master)
    plotting.plot_outages_vs_crews(df_master)

    # 3. 7-fold cross-validation hyperparameter tuning & final model training
    fold_data = modeling.build_fold_data(df_master, fold_plan, split_cols)
    cv_results_df = modeling.run_hyperparameter_tuning(df_master, fold_data, split_cols, save_csv=True)
    best_params, expected_val_rmse = modeling.get_best_params(cv_results_df)

    df_test_results, _, _, _, _ = modeling.train_and_evaluate_final_models(
        df_master=df_master,
        fold_data=fold_data,
        split_cols=split_cols,
        best_params=best_params,
        expected_val_rmse=expected_val_rmse,
        save_outputs=True,
    )

    # 4. Model evaluation & baseline comparison (Slides 19, 20-23, 25, 44-45)
    pred_col = f"pred_{config.TARGET_COL}"
    overall = evaluation.summarize_overall_test_performance(df_test_results)
    evaluation.evaluate_rf_vs_mean_baseline(df_test_results)

    df_crew_bucketed, crew_bucket_df = evaluation.build_bucket_summary(
        df_test_results,
        actual_col=config.TARGET_COL,
        pred_col=pred_col,
        quantiles=config.NON_ZERO_QUANTILES,
        comma_labels=False,
    )
    storm_type_stats = evaluation.build_group_error_summary(
        df_test_results,
        group_col=config.STORM_TYPE_COL,
        actual_col=config.TARGET_COL,
        pred_col=pred_col,
        sort_by="pct_of_total_sse",
    )
    year_stats = evaluation.build_group_error_summary(
        df_test_results,
        group_col=config.YEAR_COL,
        actual_col=config.TARGET_COL,
        pred_col=pred_col,
        order=config.ALL_YEARS,
    )
    region_stats = evaluation.build_group_error_summary(
        df_test_results,
        group_col=config.TERRITORY_COL,
        actual_col=config.TARGET_COL,
        pred_col=pred_col,
        order=["NY", "NE"],
    )
    _, unc_summary_df = evaluation.evaluate_uncertainty_tiers(df_test_results)

    # 5. Internal outage model audit for 2021+ (Slides 27-28)
    n_outage, outage_bucket_df, outage_type_df = evaluation.evaluate_outage_model(df_master)

    # 6. Presentation figures (Slides 20-23, 25, 27-28, 44-45)
    plotting.plot_bucket_sse_share(
        crew_bucket_df,
        x_label=f"Actual {config.TARGET_COL} Bucket (crews)",
        title="Per-Bucket & Cumulative Share of Total Squared Error",
        filename="slide_20_crew_bucket_sse.png",
    )
    plotting.plot_crew_bucket_errors(crew_bucket_df)
    plotting.plot_storm_type_sse_share(
        storm_type_stats,
        title="Storm Frequency vs. Share of Total Squared Error (RMSE Driver)",
        filename="slide_22_crew_storm_type_sse.png",
    )
    plotting.plot_top_bucket_storm_type_pie(df_crew_bucketed)
    plotting.plot_uncertainty_tier_errors(unc_summary_df)

    plotting.plot_storm_type_sse_share(
        outage_type_df,
        title=f"Storm Frequency vs. Share of Total Squared Error (RMSE Driver)\nOutage Model ({config.OUTAGE_START_YEAR}+, n={n_outage})",
        filename="slide_27_outage_storm_type_sse.png",
    )
    plotting.plot_bucket_sse_share(
        outage_bucket_df,
        x_label=f"Actual {config.OUTAGE_ACTUAL_COL} Bucket",
        title=f"Per-Bucket & Cumulative Share of Total Squared Error\nOutage Model ({config.OUTAGE_START_YEAR}+, n={n_outage})",
        filename="slide_28_outage_bucket_sse.png",
    )

    plotting.plot_rmse_mae_by_group(
        year_stats,
        group_col=config.YEAR_COL,
        agg_rmse=overall["rmse"],
        agg_mae=overall["mae"],
        title="RMSE vs. MAE Across Test Years",
        filename="slide_44_rmse_mae_by_year.png",
        show_values=False,
    )
    plotting.plot_rmse_mae_by_group(
        region_stats,
        group_col=config.TERRITORY_COL,
        agg_rmse=overall["rmse"],
        agg_mae=overall["mae"],
        title="RMSE vs. MAE by Region",
        filename="slide_45_rmse_mae_by_region.png",
        show_values=True,
    )


if __name__ == "__main__":
    main()