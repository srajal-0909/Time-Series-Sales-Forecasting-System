import numpy as np
import pandas as pd
import torch

from src.db import load_daily_sales
from src.evaluate import compute_regression_metrics
from src.features import (
    TABULAR_FEATURES,
    build_single_step_features,
    engineer_time_series_features,
    ensure_continuous_daily_index,
)
from src.generate_data import build_sales_database
from src.lstm_model import SalesLSTM


def test_continuous_index_and_causal_lags():
    dates = pd.to_datetime(["2024-01-01", "2024-01-03"])
    df = pd.DataFrame({"order_date": dates, "total_sales": [100.0, 200.0]})
    cont = ensure_continuous_daily_index(df)
    assert len(cont) == 3
    assert cont.loc[1, "total_sales"] == 0.0

    # Create 35-day series to test lag_1 / lag_7 alignment without future leakage
    full = pd.DataFrame(
        {
            "order_date": pd.date_range("2024-01-01", periods=35, freq="D"),
            "total_sales": np.arange(1, 36, dtype=float) * 10.0,
        }
    )
    feats = engineer_time_series_features(full, drop_na=True)
    assert len(feats) == 7
    assert list(TABULAR_FEATURES)
    # Row 0 corresponds to day index 28 (sales = 290.0), so lag_1 must equal 280.0
    assert feats.loc[0, "total_sales"] == 290.0
    assert feats.loc[0, "lag_1"] == 280.0
    assert feats.loc[0, "lag_7"] == 220.0


def test_single_step_feature_builder_matches_batch_features():
    full = pd.DataFrame(
        {
            "order_date": pd.date_range("2024-01-01", periods=35, freq="D"),
            "total_sales": np.linspace(500.0, 1200.0, 35),
        }
    )
    origin = full["order_date"].min()
    batch = engineer_time_series_features(full, origin_date=origin, drop_na=True)
    last_row = batch.iloc[-1]

    single = build_single_step_features(
        sales_history=full["total_sales"].iloc[:-1].tolist(),
        target_date=full["order_date"].iloc[-1],
        origin_date=origin,
    ).iloc[0]

    for col in TABULAR_FEATURES:
        assert np.isclose(last_row[col], single[col], atol=1e-6), f"Mismatch in {col}"


def test_lstm_forward_shape_and_metrics(tmp_path):
    db_file = tmp_path / "mini_sales.db"
    stats = build_sales_database(
        db_path=db_file, start_date="2024-01-01", end_date="2024-03-01", seed=9
    )
    assert stats["days"] == 61
    daily = load_daily_sales(db_path=db_file)
    assert len(daily) == 61

    model = SalesLSTM()
    x_seq = torch.randn(4, 28, 7)
    x_cal = torch.randn(4, 7)
    out = model(x_seq, x_cal)
    assert out.shape == (4,)

    m = compute_regression_metrics([100.0, 200.0], [110.0, 190.0])
    assert m["mae"] == 10.0
    assert m["rmse"] == 10.0
    assert m["mape_pct"] == 7.5
