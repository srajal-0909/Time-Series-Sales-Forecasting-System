from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.config import FIGURES_DIR


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and R^2 on aligned actual and predicted series."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(root_mean_squared_error(y_t, y_p))
    nonzero = np.abs(y_t) > 1e-6
    mape = float(np.mean(np.abs((y_t[nonzero] - y_p[nonzero]) / y_t[nonzero])) * 100.0)
    r2 = float(r2_score(y_t, y_p))
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "r2": round(r2, 4),
    }


def plot_test_forecasts(
    test_dates: pd.Series,
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    out_path: Path = FIGURES_DIR / "test_forecasts.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))

    ax.plot(test_dates, y_true, label="Actual Sales", color="#111111", linewidth=2.0)
    styles = {
        "Linear Regression": ("#7f8c8d", "--"),
        "Random Forest": ("#2e8b57", "-."),
        "XGBoost": ("#2c5f8a", "-"),
        "PyTorch LSTM": ("#c0392b", "-"),
    }
    for name, pred in preds_by_model.items():
        if name == "Seasonal Naive (Lag-7)":
            continue
        color, ls = styles.get(name, ("#555555", "-"))
        ax.plot(test_dates, pred, label=name, color=color, linestyle=ls, linewidth=1.45, alpha=0.9)

    ax.set_title("90-Day Holdout Test Set: Actual vs. Predicted Daily Sales")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Sales ($)")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_metric_comparison(
    metrics_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "model_comparison.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2))
    models = metrics_df["model"]
    x = np.arange(len(models))

    for ax, col, title in [
        (axes[0], "mae", "MAE ($)"),
        (axes[1], "rmse", "RMSE ($)"),
        (axes[2], "mape_pct", "MAPE (%)"),
    ]:
        bars = ax.bar(x, metrics_df[col], color="#2c5f8a")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=22, ha="right", fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}" if col != "mape_pct" else f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_future_forecast(
    recent_dates: pd.Series,
    recent_sales: np.ndarray,
    future_dates: pd.Series,
    future_preds: dict[str, np.ndarray],
    out_path: Path = FIGURES_DIR / "future_forecast.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.0, 4.6))

    ax.plot(recent_dates, recent_sales, label="Observed History (Last 90 Days)", color="#111111", linewidth=1.8)
    for name, vals in future_preds.items():
        ax.plot(future_dates, vals, label=f"30-Day Forecast ({name})", linewidth=1.8)

    ax.axvline(recent_dates.iloc[-1], color="#666666", linestyle="--", linewidth=1.1, label="Forecast Start")
    ax.set_title("30-Day Future Daily Sales Forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Predicted Daily Sales ($)")
    ax.legend(loc="best", frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_lstm_loss(
    history: list[dict],
    out_path: Path = FIGURES_DIR / "lstm_training_loss.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(df["epoch"], df["train_loss"], label="Train Loss", linewidth=1.8)
    ax.plot(df["epoch"], df["val_loss"], label="Validation Loss", linewidth=1.8)
    ax.set_title("PyTorch LSTM Training & Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Smooth L1 Loss")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
