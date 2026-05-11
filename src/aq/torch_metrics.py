from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn


def horizon_weight_tensor(horizon: int, mode: str | None, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    """[1, H, 1] 权重；mode=decay 时近步权重大、远步小。"""
    if not mode or mode in ("none", "uniform"):
        return None
    if mode == "decay":
        w = torch.linspace(1.0, 1.0 / max(horizon, 1), steps=horizon, device=device, dtype=dtype)
        return w.view(1, horizon, 1)
    raise ValueError(f"unknown horizon_weight_mode={mode!r}")


def masked_regression_loss(
    pred: torch.Tensor,
    true: torch.Tensor,
    *,
    loss: str = "mse",
    huber_delta: float = 1.0,
    horizon_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    在 ``true`` 有限的位置上回归损失；避免 NaN 标签污染 autograd。
    ``loss``: mse | huber
    ``horizon_weights``: 形状 [1,H,1] 与 pred [B,H,N] 广播。
    """
    mask = torch.isfinite(true)
    safe_true = torch.where(mask, true, pred)
    r = pred - safe_true
    if loss == "mse":
        err = r * r
    elif loss == "huber":
        ar = torch.abs(r)
        err = torch.where(ar <= huber_delta, 0.5 * r * r, huber_delta * (ar - 0.5 * huber_delta))
    else:
        raise ValueError(f"unknown loss={loss!r}")

    if horizon_weights is not None:
        w = horizon_weights.to(dtype=err.dtype, device=err.device)
        m = mask.to(dtype=err.dtype)
        num = (err * m * w).sum()
        den = (m * w).sum()
        if den <= 0:
            return torch.full((), float("nan"), device=pred.device, dtype=pred.dtype)
        return num / den

    err = err[mask]
    if err.numel() == 0:
        return torch.full((), float("nan"), device=pred.device, dtype=pred.dtype)
    return err.mean()


def masked_mse(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    return masked_regression_loss(pred, true, loss="mse")


@torch.no_grad()
def dataset_masked_loss_from_numpy(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: str,
    batch_size: int,
    pred_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    loss: str = "mse",
    huber_delta: float = 1.0,
    horizon_weight_mode: str | None = None,
    horizon: int | None = None,
) -> float:
    """全量验证/测试：与训练同一 masked 目标（numpy 面板）。"""
    model.eval()
    tot = 0.0
    tot_w = 0.0
    H = y.shape[1] if y.ndim == 3 else 1
    hw = None
    if horizon_weight_mode and horizon_weight_mode not in ("none", "uniform"):
        dev = torch.device(device)
        hw = horizon_weight_tensor(int(horizon or H), horizon_weight_mode, device=dev, dtype=torch.float32)

    for s in range(0, len(X), batch_size):
        xb = torch.tensor(X[s : s + batch_size], dtype=torch.float32, device=device)
        yb = torch.tensor(y[s : s + batch_size], dtype=torch.float32, device=device)
        out = pred_fn(xb)
        mask = torch.isfinite(yb)
        safe_true = torch.where(mask, yb, out)
        r = out - safe_true
        if loss == "mse":
            err = r * r
        elif loss == "huber":
            ar = torch.abs(r)
            err = torch.where(ar <= huber_delta, 0.5 * r * r, huber_delta * (ar - 0.5 * huber_delta))
        else:
            raise ValueError(loss)
        if hw is not None:
            w = hw.to(device=out.device, dtype=out.dtype)
            m = mask.to(dtype=out.dtype)
            tot += float((err * m * w).sum().item())
            tot_w += float((m * w).sum().item())
        else:
            err = err[mask]
            if err.numel() == 0:
                continue
            tot += float(err.sum().item())
            tot_w += float(mask.sum().item())
    if tot_w <= 0:
        return float("nan")
    return tot / tot_w


def dataset_masked_mse_from_numpy(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: str,
    batch_size: int,
    pred_fn: Callable[[torch.Tensor], torch.Tensor],
) -> float:
    return dataset_masked_loss_from_numpy(
        model, X, y, device, batch_size, pred_fn, loss="mse", huber_delta=1.0, horizon_weight_mode=None, horizon=None
    )
