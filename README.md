# National Grid Crew Request Project

Predicts external crews requested (`external_crews_total`) 48 hours ahead of a storm using 3-vendor weather forecasts, territory (`NY`/`NE`), and 7-fold rotating year cross-validation (`2019–2025`).

## Run
`python main.py`

## Scripts
* `main.py` — Runs the full pipeline end-to-end.
* `config.py` — Stores paths, column names, CV years, and Random Forest settings.
* `data_prep.py` — Cleans, imputes missing vendor forecasts, merges datasets, and creates 7-fold year splits.
* `checks.py` — Validates data, splits, and outputs (prints status and halts on failure).
* `modeling.py` — Tunes hyperparameters, trains final 7-fold models, and extracts tree uncertainty and feature importances.
* `evaluation.py` — Computes test metrics, baseline/bootstrap comparisons, error breakdowns, and 2021+ outage model audit.
* `plotting.py` — Generates and saves presentation figures.

## Outputs
All CSVs, trained `.joblib` models, and `.png` figures are saved to `outputs_refactored/`.

---
*Disclaimer: This code and README were written/refactored with the help of AI (Gemini).*