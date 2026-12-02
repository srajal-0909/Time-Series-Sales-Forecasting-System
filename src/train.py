import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import (
    DB_PATH,
    FIGURES_DIR,
    FORECAST_HORIZON_DAYS,
    LSTM_SEQ_LEN,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_HORIZON_DAYS,
    VAL_HORIZON_DAYS,
)
from src.db import load_daily_sales
from src.evaluate import (
    compute_regression_metrics,
    plot_future_forecast,
    plot_lstm_loss,
    plot_metric_comparison,
    plot_test_forecasts,
)
from src.features import (
    TABULAR_FEATURES,
    TARGET_COL,
    build_single_step_features,
    engineer_time_series_features,
    ensure_continuous_daily_index,
)
from src.lstm_model import (
    forecast_lstm_future,
    predict_lstm_series,
    train_lstm_forecaster,
)


def recursive_tabular_forecast(
    model,
    history_sales: list[float],
    future_dates: list[pd.Timestamp],
    origin_date: pd.Timestamp,
) -> list[float]:
    buf = list(history_sales)
    preds: list[float] = []
    for dt in future_dates:
        row_df = build_single_step_features(buf, dt, origin_date)
        yhat = float(max(0.0, model.predict(row_df)[0]))
        preds.append(yhat)
        buf.append(yhat)
    return preds


def run_training_and_forecast(db_path: Path = DB_PATH) -> dict:
    raw_daily = ensure_continuous_daily_index(load_daily_sales(db_path=db_path))
    origin_date = raw_daily["order_date"].min()
    feat_df = engineer_time_series_features(raw_daily, origin_date=origin_date, drop_na=True)

    n_total = len(feat_df)
    test_start = n_total - TEST_HORIZON_DAYS
    val_start = test_start - VAL_HORIZON_DAYS

    train_df = feat_df.iloc[:val_start].reset_index(drop=True)
    val_df = feat_df.iloc[val_start:test_start].reset_index(drop=True)
    train_val_df = feat_df.iloc[:test_start].reset_index(drop=True)
    test_df = feat_df.iloc[test_start:].reset_index(drop=True)

    print(
        f"Time-series rows: {n_total} | Train: {len(train_df)} "
        f"({train_df['order_date'].min().date()}..{train_df['order_date'].max().date()}) | "
        f"Val: {len(val_df)} | Test: {len(test_df)} "
        f"({test_df['order_date'].min().date()}..{test_df['order_date'].max().date()})"
    )

    X_train_full = train_val_df[TABULAR_FEATURES]
    y_train_full = train_val_df[TARGET_COL].to_numpy()
    X_test = test_df[TABULAR_FEATURES]
    y_test = test_df[TARGET_COL].to_numpy()

    tabular_models = {
        "Linear Regression": Pipeline(
            [("scaler", StandardScaler()), ("reg", Ridge(alpha=5.0, random_state=RANDOM_STATE))]
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=260,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    preds_by_model: dict[str, np.ndarray] = {
        "Seasonal Naive (Lag-7)": test_df["lag_7"].to_numpy()
    }
    fitted_tabular = {}
    for name, mdl in tabular_models.items():
        mdl.fit(X_train_full, y_train_full)
        preds_by_model[name] = np.maximum(0.0, mdl.predict(X_test))
        fitted_tabular[name] = mdl

    # Train PyTorch LSTM using chronological raw_daily series aligned to train/val/test dates
    val_cutoff_date = val_df["order_date"].min()
    test_cutoff_date = test_df["order_date"].min()

    raw_train = raw_daily[raw_daily["order_date"] < val_cutoff_date].reset_index(drop=True)
    raw_val_with_ctx = raw_daily[
        (raw_daily["order_date"] >= val_cutoff_date - pd.Timedelta(days=LSTM_SEQ_LEN))
        & (raw_daily["order_date"] < test_cutoff_date)
    ].reset_index(drop=True)
    raw_test_with_ctx = raw_daily[
        raw_daily["order_date"] >= test_cutoff_date - pd.Timedelta(days=LSTM_SEQ_LEN)
    ].reset_index(drop=True)

    lstm_model, lstm_scaler, lstm_hist = train_lstm_forecaster(
        train_sales=raw_train[TARGET_COL].to_numpy(dtype=np.float32),
        train_dates=raw_train["order_date"],
        val_sales_with_ctx=raw_val_with_ctx[TARGET_COL].to_numpy(dtype=np.float32),
        val_dates_with_ctx=raw_val_with_ctx["order_date"],
        origin_date=origin_date,
        seq_len=LSTM_SEQ_LEN,
        epochs=90,
        seed=RANDOM_STATE,
    )
    lstm_test_preds = predict_lstm_series(
        lstm_model,
        lstm_scaler,
        raw_test_with_ctx[TARGET_COL].to_numpy(dtype=np.float32),
        raw_test_with_ctx["order_date"],
        origin_date=origin_date,
        seq_len=LSTM_SEQ_LEN,
    )
    preds_by_model["PyTorch LSTM"] = lstm_test_preds

    metric_rows = []
    for name, pred in preds_by_model.items():
        m = compute_regression_metrics(y_test, pred)
        metric_rows.append({"model": name, **m})

    metrics_df = pd.DataFrame(metric_rows).sort_values("rmse").reset_index(drop=True)
    print("\nTest Set Evaluation (90-Day Holdout):")
    print(metrics_df.to_string(index=False))

    # Best tabular model + LSTM future 30-day recursive forecast
    best_tabular_name = metrics_df[metrics_df["model"].isin(tabular_models.keys())].iloc[0]["model"]
    best_tabular_model = fitted_tabular[best_tabular_name]

    last_date = raw_daily["order_date"].max()
    future_dates = list(pd.date_range(last_date + pd.Timedelta(days=1), periods=FORECAST_HORIZON_DAYS, freq="D"))
    hist_sales = raw_daily[TARGET_COL].astype(float).tolist()
    hist_dates = raw_daily["order_date"].tolist()

    future_best_tab = recursive_tabular_forecast(
        best_tabular_model, hist_sales, future_dates, origin_date
    )
    future_lstm = forecast_lstm_future(
        lstm_model, lstm_scaler, hist_sales, hist_dates, future_dates, origin_date, seq_len=LSTM_SEQ_LEN
    )

    future_df = pd.DataFrame(
        {
            "order_date": future_dates,
            f"{best_tabular_name}_forecast": np.round(future_best_tab, 2),
            "PyTorch_LSTM_forecast": np.round(future_lstm, 2),
        }
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    future_df.to_csv(REPORTS_DIR / "future_30d_forecast.csv", index=False)

    test_pred_df = pd.DataFrame({"order_date": test_df["order_date"], "actual_sales": y_test})
    for name, pred in preds_by_model.items():
        test_pred_df[name] = np.round(pred, 2)
    test_pred_df.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    plot_test_forecasts(
        test_df["order_date"], y_test, preds_by_model, out_path=FIGURES_DIR / "test_forecasts.png"
    )
    plot_metric_comparison(metrics_df, out_path=FIGURES_DIR / "model_comparison.png")
    plot_future_forecast(
        raw_daily["order_date"].tail(90).reset_index(drop=True),
        raw_daily[TARGET_COL].tail(90).to_numpy(),
        pd.Series(future_dates),
        {
            best_tabular_name: np.asarray(future_best_tab),
            "PyTorch LSTM": np.asarray(future_lstm),
        },
        out_path=FIGURES_DIR / "future_forecast.png",
    )
    plot_lstm_loss(lstm_hist, out_path=FIGURES_DIR / "lstm_training_loss.png")

    joblib.dump(best_tabular_model, MODELS_DIR / "best_tabular_model.joblib")
    torch.save(lstm_model.state_dict(), MODELS_DIR / "lstm_weights.pt")
    joblib.dump(lstm_scaler, MODELS_DIR / "lstm_scaler.joblib")

    summary = {
        "best_model": str(metrics_df.iloc[0]["model"]),
        "best_tabular_model": best_tabular_name,
        "origin_date": origin_date.strftime("%Y-%m-%d"),
        "train_val_days": len(train_val_df),
        "test_days": len(test_df),
        "forecast_horizon_days": FORECAST_HORIZON_DAYS,
        "metrics": metric_rows,
    }
    with open(REPORTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    run_training_and_forecast()
