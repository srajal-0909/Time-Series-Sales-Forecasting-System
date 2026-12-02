# Time-Series Sales Forecasting System

A retail sales analytics and forecasting pipeline built with Python, SQL (SQLite), Pandas, Scikit-learn, XGBoost, and PyTorch. The system aggregates transaction-level SuperStore-style orders in SQL, engineers causal lag/rolling/cyclical time-series features, compares classical regression models against a multi-layer PyTorch LSTM on a chronological 90-day holdout, and produces a 30-day recursive future sales forecast.

## Project Structure

```text
.
├── main.py                        # CLI entrypoint (init-db, eda, train, run-all)
├── notebooks/
│   └── sales_forecasting.ipynb    # Executed walkthrough with SQL EDA, LSTM & forecast plots
├── requirements.txt
├── sql/
│   ├── schema.sql                 # Normalized stores, products, and orders tables
│   ├── eda_queries.sql            # Category, region, monthly, and day-of-week SQL queries
│   └── daily_sales_query.sql      # Daily aggregation + causal SQL window baselines
├── src/
│   ├── config.py                  # Horizon lengths, LSTM window size, paths
│   ├── db.py                      # SQLite connection and SQL runner
│   ├── generate_data.py           # Generates 3 years of retail orders (58,473 orders)
│   ├── features.py                # Continuous calendar reindexing, cyclical & lag/rolling features
│   ├── lstm_model.py              # PyTorch SalesLSTM + sequence builder + recursive forecaster
│   ├── evaluate.py                # MAE, RMSE, MAPE, R^2 and diagnostic visualizations
│   └── train.py                   # Chronological train/val/test training & 30-day forecast
├── tests/
│   └── test_forecasting.py        # Causal lag tests, single-step parity, LSTM & metric checks
├── data/                          # Generated SQLite database (sales.db)
├── models/                        # Saved tabular model, PyTorch LSTM weights & scaler
└── reports/                       # Metrics CSV/JSON, 30-day forecast CSV, and figures
```

## Data and Time-Series Preprocessing

- **SQL Storage & Aggregation (`sql/schema.sql`, `sql/daily_sales_query.sql`)**:
  `src/generate_data.py` populates `data/sales.db` with 58,473 orders spanning 1,096 days (`2022-01-01` to `2024-12-31`) across 8 regional stores and 9 product lines. `sql/daily_sales_query.sql` aggregates daily sales, order counts, units sold, and causal SQL window baselines (`LAG`, 7-day rolling mean).
- **Feature Engineering (`src/features.py`)**:
  - `ensure_continuous_daily_index()` enforces a gap-free daily calendar index.
  - `engineer_time_series_features()` computes trend index (`day_idx`), cyclical encodings (`dow_sin`/`cos`, `month_sin`/`cos`, `doy_sin`/`cos`), retail calendar indicators (`is_weekend`, `is_q4_peak`, `is_jan_dip`), and strictly past-looking lag/rolling features (`lag_1`, `lag_2`, `lag_3`, `lag_7`, `lag_14`, `lag_28`, 7/14/28-day rolling means and standard deviations, and 7-day EWM).
  - `build_single_step_features()` shares the exact feature computation for recursive multi-step forecasting.

## Modeling and Chronological Evaluation

Data is split strictly chronologically (never randomly shuffled):
- **Train / Validation**: `978` days (`2022-01-29` to `2024-10-02`, with last 60 days held as validation for LSTM early-stopping checkpoint selection)
- **Holdout Test**: `90` days (`2024-10-03` to `2024-12-31`)

### Test Set Results (90-Day Holdout)

| Model | MAE ($) | RMSE ($) | MAPE (%) | R² |
| :--- | :---: | :---: | :---: | :---: |
| Linear Regression (Ridge) | 4,045.22 | 5,105.00 | 16.14% | 0.3477 |
| Random Forest | 4,321.17 | 5,328.22 | 17.19% | 0.2895 |
| PyTorch LSTM (2-layer, seq=28) | 4,343.41 | 5,423.87 | 16.14% | 0.2637 |
| XGBoost | 4,598.01 | 5,746.94 | 17.90% | 0.1734 |
| Seasonal Naive (Lag-7) | 5,674.54 | 6,838.30 | 22.26% | -0.1704 |

All learned models outperform the `Lag-7` seasonal naive baseline across every metric. Ridge Linear Regression and the PyTorch LSTM achieve the lowest MAPE (`16.14%`), as tree ensembles (`Random Forest`, `XGBoost`) cannot extrapolate smoothly above historical Q4 peaks when an underlying upward trend is present. In the 30-day forward forecast (`2025-01-01` to `2025-01-30`), both Ridge and LSTM capture the post-holiday January contraction and weekly day-of-week rhythm.

Diagnostic plots in `reports/figures/`:
- `test_forecasts.png`
- `model_comparison.png`
- `future_forecast.png`
- `lstm_training_loss.png`

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full pipeline (database build, SQL EDA, model comparison, LSTM training, 30-day forecast):

```bash
python main.py run-all
```

Or run individual commands:

```bash
python main.py init-db
python main.py eda
python main.py train
```

Run unit tests:

```bash
python -m pytest -v
```
