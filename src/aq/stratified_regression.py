"""
测试集分层与重抽样指标（纯 numpy，供论文评估脚本复用）。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


def _finite_mask(yt: np.ndarray, yp: np.ndarray) -> np.ndarray:
    return np.isfinite(yt) & np.isfinite(yp)


def overall_metrics(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float | None]:
    """yt, yp 同形；mask 可选，与 yt 同形。"""
    m = _finite_mask(yt, yp) if mask is None else (mask & _finite_mask(yt, yp))
    if m.sum() == 0:
        return {"n": 0.0, "rmse": None, "mae": None, "median_ae": None, "abs_err_q90": None, "abs_err_q95": None}
    d = (yt[m] - yp[m]).astype(np.float64)
    ae = np.abs(d)
    return {
        "n": float(m.sum()),
        "rmse": float(np.sqrt(np.mean(d * d))),
        "mae": float(np.mean(ae)),
        "median_ae": float(np.median(ae)),
        "abs_err_q90": float(np.quantile(ae, 0.90)),
        "abs_err_q95": float(np.quantile(ae, 0.95)),
    }


def per_station_metrics(yt: np.ndarray, yp: np.ndarray, mask: np.ndarray | None = None) -> dict[str, dict[str, float | None]]:
    """yt, yp: [W,H,N]；按站点 n 聚合。"""
    W, H, N = yt.shape
    out: dict[str, dict[str, float | None]] = {}
    base = _finite_mask(yt, yp) if mask is None else (mask & _finite_mask(yt, yp))
    for n in range(N):
        m = base[:, :, n]
        key = f"station_{n}"
        out[key] = overall_metrics(yt[:, :, n], yp[:, :, n], m)
    return out


def per_group_metrics(
    yt: np.ndarray,
    yp: np.ndarray,
    group_ids_per_station: Sequence[str],
    mask: np.ndarray | None = None,
    *,
    max_groups: int = 80,
    name: str = "group",
) -> dict[str, dict[str, float | None]]:
    """
    group_ids_per_station: 长度 N，与最后一维对齐。
    返回各分组（字符串化）上的 RMSE/MAE/MedAE 等。
    """
    W, H, N = yt.shape
    if len(group_ids_per_station) != N:
        raise ValueError("group_ids_per_station 长度须为 N")
    base = _finite_mask(yt, yp) if mask is None else (mask & _finite_mask(yt, yp))
    gid = np.array([str(g) if g is not None else "" for g in group_ids_per_station], dtype=object)
    uniq = list(np.unique(gid))
    if len(uniq) > max_groups:
        # 合并长尾为 __OTHER__
        counts = {u: int(np.sum(gid == u)) for u in uniq}
        uniq_sorted = sorted(uniq, key=lambda u: counts[u], reverse=True)
        keep = set(uniq_sorted[: max_groups - 1])
        gid2 = np.array([g if g in keep else "__OTHER__" for g in gid], dtype=object)
        uniq = list(np.unique(gid2))
    else:
        gid2 = gid

    g_broadcast = gid2.astype(str)[None, None, :]
    g_broadcast = np.broadcast_to(g_broadcast, (W, H, N))
    out: dict[str, dict[str, float | None]] = {}
    for g in uniq:
        lab = str(g) if str(g) else "(empty)"
        m = base & (g_broadcast == str(g))
        out[f"{name}:{lab}"] = overall_metrics(yt, yp, m)
    return out


def calendar_strata_indices(
    dates: Sequence[Any],
    lookback: int,
    val_end: int,
    W: int,
    H: int,
    N: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    对每个测试窗口 w、步 k，预测目标时刻在 dates 中的下标:
      t = lookback + val_end + w + k
    返回 hour (0..23), weekday (0..6)，形状 [W,H,N]（沿 N 重复）。
    """
    w = np.arange(W, dtype=np.int64)[:, None]
    k = np.arange(H, dtype=np.int64)[None, :]
    t_flat = lookback + val_end + w + k
    t_flat = np.clip(t_flat, 0, len(dates) - 1)
    darr = np.asarray(dates, dtype=object)
    ts = pd.to_datetime(darr[t_flat.ravel()])
    hod = ts.hour.to_numpy(dtype=np.int32).reshape(W, H)
    dow = ts.dayofweek.to_numpy(dtype=np.int32).reshape(W, H)
    hod = np.broadcast_to(hod[:, :, None], (W, H, N))
    dow = np.broadcast_to(dow[:, :, None], (W, H, N))
    return hod, dow


def per_hour_metrics(yt: np.ndarray, yp: np.ndarray, hours: np.ndarray, mask: np.ndarray | None = None) -> dict[str, dict[str, float | None]]:
    base = _finite_mask(yt, yp) if mask is None else (mask & _finite_mask(yt, yp))
    out: dict[str, dict[str, float | None]] = {}
    for h in range(24):
        m = base & (hours == h)
        out[f"hour:{h:02d}"] = overall_metrics(yt, yp, m)
    return out


def per_weekday_metrics(yt: np.ndarray, yp: np.ndarray, dow: np.ndarray, mask: np.ndarray | None = None) -> dict[str, dict[str, float | None]]:
    base = _finite_mask(yt, yp) if mask is None else (mask & _finite_mask(yt, yp))
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    out: dict[str, dict[str, float | None]] = {}
    for d in range(7):
        m = base & (dow == d)
        out[f"weekday:{names[d]}"] = overall_metrics(yt, yp, m)
    return out


def miss_exposure_bucket(
    X_te: np.ndarray,
    mask: np.ndarray,
    *,
    n_buckets: int = 4,
) -> np.ndarray:
    """
    X_te: [W,L,N,F]，使用最后一维 y_miss 通道在回看窗上的均值作为缺失暴露度，形状 [W,N]。
    按训练无关的全局分位数分桶为 0..n_buckets-1（四分位）。
    """
    miss = X_te[..., -1]  # [W,L,N]
    exp = np.mean(miss, axis=1).astype(np.float64)  # [W,N]
    valid = mask.any(axis=1)
    vals = exp[valid]
    if vals.size == 0:
        return np.zeros((X_te.shape[0], X_te.shape[2]), dtype=np.int32)
    if n_buckets <= 1:
        return np.zeros_like(exp, dtype=np.int32)
    qv = np.quantile(vals, np.linspace(0.0, 1.0, n_buckets + 1)[1:-1])
    b = np.sum(exp[..., None] > qv.reshape(1, 1, -1), axis=2).astype(np.int32)
    return np.clip(b, 0, n_buckets - 1)


def per_miss_bucket_metrics(
    yt: np.ndarray,
    yp: np.ndarray,
    bucket_w_n: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, dict[str, float | None]]:
    """bucket_w_n: [W,N]，广播到 [W,H,N]。"""
    W, H, N = yt.shape
    b = bucket_w_n[:, None, :]
    b = np.broadcast_to(b, (W, H, N))
    base = _finite_mask(yt, yp) if mask is None else (mask & _finite_mask(yt, yp))
    out: dict[str, dict[str, float | None]] = {}
    for bi in range(int(bucket_w_n.max()) + 1):
        m = base & (b == bi)
        out[f"miss_bucket:{bi}"] = overall_metrics(yt, yp, m)
    return out


def bootstrap_window_rmse_mae(
    yt: np.ndarray,
    yp: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """
    对测试窗口下标有放回抽样，每次在抽中的窗口上合并 (H,N) 计算 RMSE/MAE。

    实现：先按窗口预聚合 SSE / |误差| / 有效点数，bootstrap 只对长度 W 的向量重抽样，
    避免每次迭代分配整块 (W,H,N) 掩码切片导致内存峰值与碎片问题。

    与「每次重抽窗口再对展平后的 (H,N) 点求 RMSE」在数学上等价（RMSE 为 sqrt(总 SSE / 总有效点数)）。
    """
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap 须 >= 1")
    W, H, N = yt.shape
    m0 = _finite_mask(yt, yp) if mask is None else (mask & _finite_mask(yt, yp))
    diff = yt.astype(np.float64, copy=False) - yp.astype(np.float64, copy=False)
    sq = diff * diff
    md = m0.astype(np.float64)
    sse_w = np.sum(np.where(m0, sq, 0.0), axis=(1, 2))
    ae_w = np.sum(np.where(m0, np.abs(diff), 0.0), axis=(1, 2))
    cnt_w = np.sum(md, axis=(1, 2))
    del diff, sq, md

    rng = np.random.default_rng(seed)
    rmses: list[float] = []
    maes: list[float] = []
    for _ in range(n_bootstrap):
        j = rng.integers(0, W, size=W, endpoint=False)
        c = float(np.sum(cnt_w[j]))
        if c <= 0:
            continue
        s = float(np.sum(sse_w[j]))
        rmses.append(float(np.sqrt(s / c)))
        maes.append(float(np.sum(ae_w[j]) / c))
    def summ(xs: list[float]) -> dict[str, float | None]:
        if not xs:
            return {"mean": None, "std": None, "p025": None, "p975": None}
        a = np.array(xs, dtype=np.float64)
        return {
            "mean": float(np.mean(a)),
            "std": float(np.std(a)),
            "p025": float(np.quantile(a, 0.025)),
            "p975": float(np.quantile(a, 0.975)),
        }

    return {"rmse": summ(rmses), "mae": summ(maes), "n_bootstrap": int(n_bootstrap), "seed": int(seed)}


def summarize_stratified_block(
    name: str,
    strata_dict: dict[str, dict[str, float | None]],
    *,
    top_k: int = 12,
    sort_key: str = "rmse",
) -> dict[str, Any]:
    """把分层表压成可写入 JSON 的摘要（按 rmse 排序取 top）。"""
    rows = []
    for k, v in strata_dict.items():
        if v.get("n", 0) and v.get(sort_key) is not None:
            rows.append({"stratum": k, **{kk: v.get(kk) for kk in ("n", "rmse", "mae", "median_ae", "abs_err_q90")}})
    rows.sort(key=lambda r: -(r.get(sort_key) or -1))
    return {"name": name, "top_by_rmse": rows[:top_k], "n_strata": len(strata_dict)}
