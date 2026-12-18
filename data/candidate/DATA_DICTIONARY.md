# Data Dictionary

All data is synthetic.

## storms.csv (one row per storm)

| Field | Description |
| --- | --- |
| storm_id | Storm identifier |
| territory | NY or NE |
| start_date | First day of the storm |
| storm_type | thunderstorm, nor'easter, snow, wind, wintry_mix |
| obs_wind_gust_mph | Observed peak gust, recorded after the storm |
| obs_snowfall_in | Observed snowfall, inches |
| obs_rainfall_in | Observed rainfall, inches |
| obs_low_temp_f / obs_high_temp_f | Observed temperature range, °F |
| peak_customers_out | Maximum customers without power at once |
| hours_to_95pct_restore | Hours from storm start until 95% of customers restored. Blank if restoration is still in progress |
| external_crews_total | External crews used. 0 means none were requested |
| ny_coc_mr, ny_external_line, ny_internal_held_line, ny_company_held_tree | Crew breakdown. Recorded for NY only. NE records a single external total |
| restoration_cost_usd | Total restoration cost, finalized after the storm |

## forecasts.csv (one row per storm × vendor × lead time)

| Field | Description |
| --- | --- |
| storm_id | Joins to storms.csv |
| vendor | A, B or C |
| lead_hours | Hours before the storm the forecast was issued (24, 48, 72) |
| fcst_wind_gust_mph, fcst_snowfall_in, fcst_rainfall_in, fcst_low_temp_f | Forecasted values |

## model_estimates.csv (one row per storm)

| Field | Description |
| --- | --- |
| storm_id | Joins to storms.csv |
| forecast_vendor_used | Vendor whose forecast fed the current outage model |
| pred_peak_customers_out | Current model's pre-storm prediction of peak customers out |
| pred_hours_to_95pct_restore | Current model's pre-storm prediction of restoration hours |

The current model was introduced in 2021, so earlier storms have no estimates.
