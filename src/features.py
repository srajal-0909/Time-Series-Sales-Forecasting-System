import numpy as np
import pandas as pd

TARGET_COL = "total_sales"

TABULAR_FEATURES = [
    "day_idx",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_q4_peak",
    "is_jan_dip",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_28",
    "ewm_mean_7",
]


def ensure_continuous_daily_index(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex daily sales to a gap-free calendar frequency."""
    out = df.copy()
    out["order_date"] = pd.to_datetime(out["order_date"])
    out = out.sort_values("order_date").drop_duplicates("order_date")

    full_idx = pd.date_range(out["order_date"].min(), out["order_date"].max(), freq="D")
    out = out.set_index("order_date").reindex(full_idx)
    out.index.name = "order_date"

    for col in ["total_sales", "order_count", "units_sold", "total_profit"]:
        if col in out.columns:
            out[col] = out[col].fillna(0.0)
    if "avg_discount" in out.columns:
        out["avg_discount"] = out["avg_discount"].fillna(0.0)

    return out.reset_index()


def _calendar_features(dates: pd.Series, origin_date: pd.Timestamp) -> pd.DataFrame:
    dt = pd.to_datetime(dates)
    dow = dt.dt.dayofweek
    month = dt.dt.month
    doy = dt.dt.dayofyear

    return pd.DataFrame(
        {
            "day_idx": (dt - origin_date).dt.days.astype(float),
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
            "month_sin": np.sin(2.0 * np.pi * month / 12.0),
            "month_cos": np.cos(2.0 * np.pi * month / 12.0),
            "doy_sin": np.sin(2.0 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2.0 * np.pi * doy / 365.25),
            "is_weekend": (dow >= 5).astype(int),
            "is_q4_peak": month.isin([11, 12]).astype(int),
            "is_jan_dip": (month == 1).astype(int),
        },
        index=dates.index,
    )


def engineer_time_series_features(
    df: pd.DataFrame,
    origin_date: pd.Timestamp | None = None,
    drop_na: bool = True,
) -> pd.DataFrame:
    """
    Create calendar, cyclical, lag, and rolling window features strictly from
    past observations (shift(1)) to prevent future leakage.
    """
    clean_df = ensure_continuous_daily_index(df)
    if origin_date is None:
        origin_date = clean_df["order_date"].min()

    cal = _calendar_features(clean_df["order_date"], origin_date)
    out = pd.concat([clean_df, cal], axis=1)

    s = out[TARGET_COL].astype(float)
    past = s.shift(1)

    for lag in (1, 2, 3, 7, 14, 28):
        out[f"lag_{lag}"] = s.shift(lag)

    out["rolling_mean_7"] = past.rolling(window=7, min_periods=7).mean()
    out["rolling_std_7"] = past.rolling(window=7, min_periods=7).std(ddof=0)
    out["rolling_mean_14"] = past.rolling(window=14, min_periods=14).mean()
    out["rolling_mean_28"] = past.rolling(window=28, min_periods=28).mean()
    out["rolling_std_28"] = past.rolling(window=28, min_periods=28).std(ddof=0)
    out["ewm_mean_7"] = past.ewm(span=7, adjust=False).mean()

    if drop_na:
        out = out.dropna(subset=TABULAR_FEATURES + [TARGET_COL]).reset_index(drop=True)
    return out


def build_single_step_features(
    sales_history: list[float],
    target_date: pd.Timestamp,
    origin_date: pd.Timestamp,
) -> pd.DataFrame:
    """
    Build a 1-row feature DataFrame for recursive multi-step future forecasting
    using the trailing observed/predicted sales history.
    """
    if len(sales_history) < 28:
        raise ValueError("Need at least 28 days of history to build lag/rolling features.")

    hist = np.asarray(sales_history, dtype=float)
    cal = _calendar_features(pd.Series([pd.Timestamp(target_date)]), origin_date).iloc[0].to_dict()

    ewm_val = float(pd.Series(hist).ewm(span=7, adjust=False).mean().iloc[-1])
    row = {
        **cal,
        "lag_1": float(hist[-1]),
        "lag_2": float(hist[-2]),
        "lag_3": float(hist[-3]),
        "lag_7": float(hist[-7]),
        "lag_14": float(hist[-14]),
        "lag_28": float(hist[-28]),
        "rolling_mean_7": float(np.mean(hist[-7:])),
        "rolling_std_7": float(np.std(hist[-7:], ddof=0)),
        "rolling_mean_14": float(np.mean(hist[-14:])),
        "rolling_mean_28": float(np.mean(hist[-28:])),
        "rolling_std_28": float(np.std(hist[-28:], ddof=0)),
        "ewm_mean_7": ewm_val,
    }
    return pd.DataFrame([row])[TABULAR_FEATURES]
