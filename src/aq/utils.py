from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


def seed_everything(seed: int = 42) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(math.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


@dataclass(frozen=True)
class SplitIndex:
    train_end: int
    val_end: int
    test_end: int


def json_safe_float(x: float) -> float | None:
    """Finite floats for JSON; NaN/Inf -> None (valid JSON)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return float(x)


def training_history_payload(
    train_mse: list[float],
    val_rmse: list[float],
    *,
    best_epoch: int | None,
    best_val_rmse: float,
    val_mse: list[float] | None = None,
    early_stop: str | None = None,
) -> dict[str, object]:
    """Per-epoch curves + validation argmin for metrics JSON."""
    bv = json_safe_float(best_val_rmse)
    out: dict[str, object] = {
        "train_mse": [json_safe_float(v) for v in train_mse],
        "val_rmse": [json_safe_float(v) for v in val_rmse],
        "n_epochs": len(train_mse),
        "best_epoch": best_epoch,
        "best_val_rmse": bv,
    }
    if val_mse is not None:
        out["val_mse"] = [json_safe_float(v) for v in val_mse]
    if early_stop:
        out["early_stop"] = early_stop
    return out


def time_split_index(n: int, train_ratio: float = 0.7, val_ratio: float = 0.1) -> SplitIndex:
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return SplitIndex(train_end=train_end, val_end=val_end, test_end=n)


def time_split_index_for_windows(
    T: int,
    lookback: int,
    horizon: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
) -> SplitIndex:
    """
    按「预测起点」落在时间轴上的位置切分窗口（避免仅用窗口条数比例与日历错位）。

    窗口 k 对应预测起点 t = lookback + k，标签为 y[t : t+horizon]。
    训练：t + horizon <= T*train_ratio；验证：起点在训练段之后且标签落在验证时间界内；测试为剩余。
    """
    n_w = T - lookback - horizon + 1
    if n_w <= 0:
        return SplitIndex(train_end=0, val_end=0, test_end=0)
    T_tr = max(lookback + horizon, int(T * train_ratio))
    T_va = max(T_tr, int(T * (train_ratio + val_ratio)))

    train_k_last = -1
    for k in range(n_w):
        t = lookback + k
        if t + horizon <= T_tr:
            train_k_last = k

    val_k_last = train_k_last
    for k in range(train_k_last + 1, n_w):
        t = lookback + k
        if t + horizon <= T_va:
            val_k_last = k

    train_end = train_k_last + 1
    val_end = val_k_last + 1
    return SplitIndex(train_end=train_end, val_end=val_end, test_end=n_w)


def sliding_windows(
    x: np.ndarray,
    y: np.ndarray,
    lookback: int,
    horizon: int,
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """
    x: [T, F]
    y: [T] or [T, 1]
    returns (Xw: [lookback, F], yw: [horizon])
    """
    T = x.shape[0]
    y1 = y.reshape(-1)
    for t in range(lookback, T - horizon + 1):
        Xw = x[t - lookback : t]
        yw = y1[t : t + horizon]
        yield Xw, yw

