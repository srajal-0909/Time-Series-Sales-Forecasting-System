import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.config import LSTM_SEQ_LEN, RANDOM_STATE
from src.features import _calendar_features

SEQ_CAL_COLS = ["dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend", "is_q4_peak"]
TARGET_CAL_COLS = ["dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend", "is_q4_peak", "is_jan_dip"]


class SalesLSTM(nn.Module):
    """
    PyTorch multi-layer LSTM for daily sales forecasting that combines a
    lookback sequence of past sales/calendar states with target-day calendar features.
    """

    def __init__(
        self,
        seq_input_size: int = 1 + len(SEQ_CAL_COLS),
        cal_input_size: int = len(TARGET_CAL_COLS),
        hidden_size: int = 48,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=seq_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size + cal_input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, seq_x: torch.Tensor, target_cal: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(seq_x)
        last_hidden = out[:, -1, :]
        combined = torch.cat([last_hidden, target_cal], dim=1)
        return self.head(combined).squeeze(-1)


def build_lstm_sequences(
    sales: np.ndarray,
    dates: pd.Series,
    scaler: StandardScaler,
    origin_date: pd.Timestamp,
    seq_len: int = LSTM_SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    """
    Construct sliding windows (seq_len -> next day) without future leakage.
    """
    scaled_sales = scaler.transform(sales.reshape(-1, 1)).ravel()
    cal_df = _calendar_features(dates, origin_date)
    seq_cal = cal_df[SEQ_CAL_COLS].to_numpy(dtype=np.float32)
    tgt_cal = cal_df[TARGET_CAL_COLS].to_numpy(dtype=np.float32)

    X_seq, X_cal, y_raw, out_dates = [], [], [], []
    for i in range(seq_len, len(sales)):
        s_window = scaled_sales[i - seq_len : i, None].astype(np.float32)
        c_window = seq_cal[i - seq_len : i]
        X_seq.append(np.hstack([s_window, c_window]))
        X_cal.append(tgt_cal[i])
        y_raw.append(sales[i])
        out_dates.append(dates.iloc[i])

    return (
        np.asarray(X_seq, dtype=np.float32),
        np.asarray(X_cal, dtype=np.float32),
        np.asarray(y_raw, dtype=np.float32),
        pd.Series(out_dates).reset_index(drop=True),
    )


def train_lstm_forecaster(
    train_sales: np.ndarray,
    train_dates: pd.Series,
    val_sales_with_ctx: np.ndarray,
    val_dates_with_ctx: pd.Series,
    origin_date: pd.Timestamp,
    seq_len: int = LSTM_SEQ_LEN,
    epochs: int = 90,
    batch_size: int = 32,
    lr: float = 3e-3,
    seed: int = RANDOM_STATE,
) -> tuple[SalesLSTM, StandardScaler, list[dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = StandardScaler()
    scaler.fit(train_sales.reshape(-1, 1))

    X_tr_seq, X_tr_cal, y_tr_raw, _ = build_lstm_sequences(
        train_sales, train_dates, scaler, origin_date, seq_len=seq_len
    )
    X_va_seq, X_va_cal, y_va_raw, _ = build_lstm_sequences(
        val_sales_with_ctx, val_dates_with_ctx, scaler, origin_date, seq_len=seq_len
    )

    y_tr_scaled = scaler.transform(y_tr_raw.reshape(-1, 1)).ravel().astype(np.float32)
    y_va_scaled = scaler.transform(y_va_raw.reshape(-1, 1)).ravel().astype(np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(X_tr_seq),
        torch.from_numpy(X_tr_cal),
        torch.from_numpy(y_tr_scaled),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = SalesLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.SmoothL1Loss()

    va_seq_t = torch.from_numpy(X_va_seq)
    va_cal_t = torch.from_numpy(X_va_cal)

    best_val_loss = float("inf")
    best_state = None
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for b_seq, b_cal, b_y in train_loader:
            optimizer.zero_grad()
            preds = model(b_seq, b_cal)
            loss = criterion(preds, b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * b_y.size(0)
            seen += b_y.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_pred_scaled = model(va_seq_t, va_cal_t)
            va_loss = float(criterion(va_pred_scaled, torch.from_numpy(y_va_scaled)).item())

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / max(1, seen), 5),
                "val_loss": round(va_loss, 5),
            }
        )
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, scaler, history


@torch.no_grad()
def predict_lstm_series(
    model: SalesLSTM,
    scaler: StandardScaler,
    sales_with_ctx: np.ndarray,
    dates_with_ctx: pd.Series,
    origin_date: pd.Timestamp,
    seq_len: int = LSTM_SEQ_LEN,
) -> np.ndarray:
    model.eval()
    X_seq, X_cal, _, _ = build_lstm_sequences(
        sales_with_ctx, dates_with_ctx, scaler, origin_date, seq_len=seq_len
    )
    preds_scaled = model(torch.from_numpy(X_seq), torch.from_numpy(X_cal)).numpy()
    preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    return np.maximum(0.0, preds)


@torch.no_grad()
def forecast_lstm_future(
    model: SalesLSTM,
    scaler: StandardScaler,
    history_sales: list[float],
    history_dates: list[pd.Timestamp],
    future_dates: list[pd.Timestamp],
    origin_date: pd.Timestamp,
    seq_len: int = LSTM_SEQ_LEN,
) -> list[float]:
    """Recursive multi-step forecast using the trailing seq_len days."""
    model.eval()
    sales_buf = list(history_sales[-seq_len:])
    dates_buf = list(history_dates[-seq_len:])
    preds: list[float] = []

    for next_dt in future_dates:
        win_sales = np.asarray(sales_buf[-seq_len:], dtype=np.float32)
        scaled_win = scaler.transform(win_sales.reshape(-1, 1)).ravel()[:, None].astype(np.float32)
        win_cal = _calendar_features(pd.Series(dates_buf[-seq_len:]), origin_date)[SEQ_CAL_COLS].to_numpy(
            dtype=np.float32
        )
        seq_tensor = torch.from_numpy(np.hstack([scaled_win, win_cal])[None, :, :])

        tgt_cal = _calendar_features(pd.Series([next_dt]), origin_date)[TARGET_CAL_COLS].to_numpy(
            dtype=np.float32
        )
        cal_tensor = torch.from_numpy(tgt_cal)

        pred_scaled = model(seq_tensor, cal_tensor).numpy()
        pred_val = float(max(0.0, scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()[0]))
        preds.append(pred_val)
        sales_buf.append(pred_val)
        dates_buf.append(next_dt)

    return preds
