from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import amp as torch_amp
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tqdm import trange

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aq.config import get_paths, stage_output_dir  # noqa: E402
from aq.panel_cache import panel_cache_digest, panel_cache_path, save_panel_npz, try_load_panel_npz  # noqa: E402
from aq.plotting import save_training_curve_mse_and_rmse, setup_matplotlib_chinese  # noqa: E402
from aq.torch_metrics import (
    dataset_masked_loss_from_numpy,
    dataset_masked_mse_from_numpy,
    horizon_weight_tensor,
    masked_regression_loss,
)  # noqa: E402
from aq.train_dataloader import numpy_loader  # noqa: E402
from aq.utils import (
    ensure_dir,
    mae,
    rmse,
    seed_everything,
    time_split_index,
    time_split_index_for_windows,
    training_history_payload,
)  # noqa: E402


@dataclass(frozen=True)
class StageBConfig:
    # Scale-up knobs (Route B)
    n_stations: int = 100
    target: str = "PM2.5"
    # dataset granularity: "day" uses station_day.csv, "hour" uses station_hour.csv
    granularity: str = "day"
    # optionally keep only the last K timestamps (useful for station_hour to avoid huge window tensors)
    max_time: int | None = None
    lookback: int = 21
    horizon: int = 1
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    max_epochs: int = 20
    batch_size: int = 64
    lr: float = 5e-4
    hidden: int = 64
    seed: int = 42
    # Keep a date if at least this fraction of stations have a valid target.
    # For large N, keep this low; missing labels are handled by masked loss.
    min_target_ratio_for_date: float = 0.05
    # Build a sparse "weak graph" by connecting each station to at most
    # k_city same-city neighbors (weight=1) and then k_state same-state neighbors (weight=0.5).
    k_city: int = 8
    k_state: int = 4
    # windows: 按滑窗条数比例切分；time: 按时间轴 T 上预测落点切分（与论文「日历」更一致）
    split: str = "windows"


FEATURES = [
    # include target itself as an autoregressive signal (safe: only past window is used)
    "PM2.5",
    "PM10",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
]


def _build_weak_graph_topk(meta: pd.DataFrame, cfg: StageBConfig) -> np.ndarray:
    """
    meta: index=StationId (already aligned to station_ids), has columns City/State.
    Returns dense adjacency A in R^{N x N} with mostly zeros (top-k neighbors).
    """
    city = meta["City"].fillna("").astype(str).to_numpy()
    state = meta["State"].fillna("").astype(str).to_numpy()
    N = len(meta)

    # pre-group indices for fast neighbor lookup
    by_city: dict[str, list[int]] = {}
    by_state: dict[str, list[int]] = {}
    for i in range(N):
        if city[i]:
            by_city.setdefault(city[i], []).append(i)
        if state[i]:
            by_state.setdefault(state[i], []).append(i)

    A = np.zeros((N, N), dtype=float)

    for i in range(N):
        # same city neighbors
        if city[i] and city[i] in by_city:
            neigh = [j for j in by_city[city[i]] if j != i]
            for j in neigh[: max(0, int(cfg.k_city))]:
                A[i, j] = 1.0
                A[j, i] = 1.0

        # same state fallback neighbors
        if state[i] and state[i] in by_state:
            neigh = [j for j in by_state[state[i]] if j != i and A[i, j] == 0.0]
            for j in neigh[: max(0, int(cfg.k_state))]:
                A[i, j] = 0.5
                A[j, i] = 0.5

    # self loops
    A = A + np.eye(N, dtype=float)

    # normalize: D^{-1/2} A D^{-1/2}
    d = np.sum(A, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(d, 1e-8)))
    return d_inv_sqrt @ A @ d_inv_sqrt


def build_station_panel(cfg: StageBConfig, paths) -> tuple[np.ndarray, np.ndarray, list[str], list[pd.Timestamp], np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      X: [T, N, F]
      y_scaled: [T, N]  (scaled target at time t; train-fitted; NaNs preserved)
      station_ids: list[str] length N
      dates: list[Timestamp] length T
      A_norm: [N, N] normalized adjacency
      y_mean, y_std: train-fitted per-station stats (nan-aware), shape [N]
    """
    if cfg.granularity not in {"day", "hour"}:
        raise SystemExit(f"Invalid granularity={cfg.granularity!r} (expected 'day' or 'hour')")
    csv_name = "station_day.csv" if cfg.granularity == "day" else "station_hour.csv"
    time_col = "Date" if cfg.granularity == "day" else "Datetime"
    df = pd.read_csv(paths.datasets / csv_name, low_memory=False)
    st = pd.read_csv(paths.datasets / "stations.csv")
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df[df[time_col].notna()].copy()
    df = df.merge(st[["StationId", "City", "State"]], on="StationId", how="left")

    # pick stations with most non-null target
    top = (
        df.groupby("StationId")[cfg.target]
        .apply(lambda s: s.notna().sum())
        .sort_values(ascending=False)
        .head(cfg.n_stations)
    )
    station_ids = top.index.tolist()
    df = df[df["StationId"].isin(station_ids)].copy()

    # build date index:
    # For large N, do NOT force an "intersection" of stations (it collapses T to 0 quickly).
    # Keep dates where at least a small fraction have valid target; missing labels are handled
    # by masked loss downstream.
    pivot_target = df.pivot_table(index=time_col, columns="StationId", values=cfg.target, aggfunc="mean")
    min_cnt = int(math.ceil(cfg.n_stations * float(cfg.min_target_ratio_for_date)))
    min_cnt = max(1, min_cnt)
    keep = pivot_target.notna().sum(axis=1) >= min_cnt
    pivot_target = pivot_target.loc[keep].sort_index()
    if cfg.max_time is not None:
        pivot_target = pivot_target.iloc[-int(cfg.max_time) :]
    dates = pivot_target.index.to_list()

    # features per station
    feats = []
    for c in FEATURES:
        if c in df.columns:
            pv = df.pivot_table(index=time_col, columns="StationId", values=c, aggfunc="mean").reindex(index=dates, columns=station_ids)
            feats.append(pv.to_numpy(dtype=float))
    if not feats:
        raise SystemExit("No feature columns found in station_day.csv")

    X = np.stack(feats, axis=-1)  # [T, N, F]
    y_raw = pivot_target.reindex(index=dates, columns=station_ids).to_numpy(dtype=float)  # [T, N]

    # normalize features with train-only fit (flatten time*stations)
    sp = time_split_index(len(dates), train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
    X_train = X[: sp.train_end].reshape(-1, X.shape[-1])
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_train_imp = imp.fit_transform(X_train)
    X_train_sc = sc.fit_transform(X_train_imp)
    _ = X_train_sc
    X_all = sc.transform(imp.transform(X.reshape(-1, X.shape[-1]))).reshape(X.shape).astype(np.float32, copy=False)

    # Add time features (shared across stations): day-of-week and day-of-year sin/cos (+ hour-of-day for hour granularity).
    # These are especially important for multi-step forecasting where persistence is strong.
    dts = pd.to_datetime(pd.Index(dates))
    dow = dts.dayofweek.to_numpy(dtype=float)  # 0..6
    doy = dts.dayofyear.to_numpy(dtype=float)  # 1..366
    hod = dts.hour.to_numpy(dtype=float)  # 0..23 (0 for day-level)
    t_dow = np.stack([np.sin(2 * np.pi * dow / 7.0), np.cos(2 * np.pi * dow / 7.0)], axis=-1)  # [T,2]
    t_doy = np.stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], axis=-1)  # [T,2]
    t_parts = [t_dow, t_doy]
    if cfg.granularity == "hour":
        t_hod = np.stack([np.sin(2 * np.pi * hod / 24.0), np.cos(2 * np.pi * hod / 24.0)], axis=-1)  # [T,2]
        t_parts.append(t_hod)
    t_feat = np.concatenate(t_parts, axis=-1).astype(float)  # [T,4] or [T,6]
    t_feat = np.repeat(t_feat[:, None, :], repeats=len(station_ids), axis=1).astype(np.float32, copy=False)
    X_all = np.concatenate([X_all, t_feat], axis=-1).astype(np.float32, copy=False)

    # scale target using train portion (nan-aware); keep NaNs as NaNs
    # IMPORTANT: use per-station stats to avoid collapsing to a global-mean predictor.
    sp = time_split_index(len(dates), train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
    y_tr = y_raw[: sp.train_end]
    y_mean = np.nanmean(y_tr, axis=0)  # [N]
    y_std = np.nanstd(y_tr, axis=0)  # [N]
    # fill stations with all-NaN in train using global stats
    g_mean = float(np.nanmean(y_tr))
    g_std = float(np.nanstd(y_tr) + 1e-6)
    y_mean = np.where(np.isfinite(y_mean), y_mean, g_mean)
    y_std = np.where(np.isfinite(y_std) & (y_std > 1e-6), y_std, g_std)
    y = ((y_raw - y_mean[None, :]) / y_std[None, :]).astype(np.float32, copy=False)

    # adjacency: weak graph with top-k neighbors (sparser & scalable)
    meta = st.set_index("StationId").reindex(station_ids)
    A_norm = _build_weak_graph_topk(meta, cfg)

    # Add autoregressive target history as an input channel (and its missingness).
    # Use per-station forward-fill so the "last observed value" is available even with missing days.
    y_ffill = pd.DataFrame(y.copy()).ffill(axis=0).to_numpy(dtype=np.float32)

    y_feat = np.nan_to_num(y_ffill, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)  # [T,N]
    y_miss = (~np.isfinite(y_ffill)).astype(np.float32, copy=False)  # [T,N] (no history seen yet)
    X_all = np.concatenate([X_all, y_feat[:, :, None], y_miss[:, :, None]], axis=-1).astype(np.float32, copy=False)

    return X_all, y, station_ids, dates, A_norm, y_mean.astype(float), y_std.astype(float)


def make_windows(X: np.ndarray, y: np.ndarray, lookback: int, horizon: int):
    # X: [T,N,F], y:[T,N]
    T = X.shape[0]
    Xw, yw = [], []
    for t in range(lookback, T - horizon + 1):
        Xw.append(X[t - lookback : t])
        yw.append(y[t : t + horizon])  # [h, N]
    return np.stack(Xw), np.stack(yw)


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # x: [B, N, F]
        h = self.lin(x)
        return torch.matmul(A, h)  # [B,N,out]


class STGCN_GRU(nn.Module):
    def __init__(self, n_features: int, hidden: int, horizon: int):
        super().__init__()
        self.gcn1 = GCNLayer(n_features, hidden)
        self.gcn2 = GCNLayer(hidden, hidden)
        self.gru = nn.GRU(input_size=hidden, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # X: [B, L, N, F]
        # Residual learning: predict delta and add last observed y (scaled) from input channels.
        # Convention: build_station_panel appends [y_scaled, y_missing] as the last 2 features.
        base = X[:, -1, :, -2].unsqueeze(1)  # [B,1,N] (scaled)

        B, L, N, F = X.shape
        x = X.reshape(B * L, N, F)
        h = torch.relu(self.gcn1(x, A))
        h = torch.relu(self.gcn2(h, A))
        h = h.reshape(B, L, N, -1)  # [B,L,N,H]
        # temporal: process each node as a sequence
        h = h.permute(0, 2, 1, 3).contiguous()  # [B,N,L,H]
        h = h.reshape(B * N, L, -1)
        out, _ = self.gru(h)
        last = out[:, -1, :]  # [B*N,H]
        pred = self.head(last)  # [B*N,horizon]
        pred = pred.reshape(B, N, -1).permute(0, 2, 1).contiguous()  # [B,horizon,N] (delta)
        # IMPORTANT: sanitize delta BEFORE adding base, otherwise NaN would wipe out base.
        pred = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
        pred = pred + base  # residual add
        return pred


def batches(X: np.ndarray, y: np.ndarray, batch: int):
    idx = np.arange(len(X))
    np.random.shuffle(idx)
    for s in range(0, len(idx), batch):
        j = idx[s : s + batch]
        yield X[j], y[j]


@torch.no_grad()
def eval_model(
    model: nn.Module,
    X: np.ndarray,
    y_scaled: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    A: np.ndarray,
    device: str,
) -> tuple[float, float]:
    model.eval()
    A_t = torch.tensor(A, dtype=torch.float32, device=device)
    preds = []
    for s in range(0, len(X), 512):
        xb = torch.tensor(X[s : s + 512], dtype=torch.float32, device=device)
        out = model(xb, A_t).detach().cpu().numpy()  # [B,h,N]
        preds.append(out)
    yp_s = np.concatenate(preds, axis=0)  # [B,h,N] scaled
    yt_s = y_scaled  # [B,h,N] scaled

    # unscale for metrics (per-station)
    yp = yp_s * y_std[None, None, :] + y_mean[None, None, :]
    yt = yt_s * y_std[None, None, :] + y_mean[None, None, :]

    m = np.isfinite(yt) & np.isfinite(yp)
    if m.sum() == 0:
        return float("nan"), float("nan")
    yt1 = yt[m]
    yp1 = yp[m]
    return mae(yt1, yp1), rmse(yt1, yp1)


@torch.no_grad()
def eval_model_by_step(
    model: nn.Module,
    X: np.ndarray,
    y_scaled: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    A: np.ndarray,
    device: str,
) -> dict[str, object]:
    model.eval()
    A_t = torch.tensor(A, dtype=torch.float32, device=device)
    preds = []
    for s in range(0, len(X), 512):
        xb = torch.tensor(X[s : s + 512], dtype=torch.float32, device=device)
        out = model(xb, A_t).detach().cpu().numpy()  # [B,h,N]
        preds.append(out)
    yp_s = np.concatenate(preds, axis=0)  # [B,h,N] scaled
    yt_s = y_scaled  # [B,h,N] scaled

    yp = yp_s * y_std[None, None, :] + y_mean[None, None, :]
    yt = yt_s * y_std[None, None, :] + y_mean[None, None, :]

    out: dict[str, object] = {}
    m = np.isfinite(yt) & np.isfinite(yp)
    if m.sum() == 0:
        out["mae"] = float("nan")
        out["rmse"] = float("nan")
        out["rmse_by_step"] = []
        return out

    out["mae"] = float(mae(yt[m], yp[m]))
    out["rmse"] = float(rmse(yt[m], yp[m]))

    h = yt.shape[1]
    rmse_by_step: list[float | None] = []
    for k in range(h):
        mk = np.isfinite(yt[:, k, :]) & np.isfinite(yp[:, k, :])
        if mk.sum() == 0:
            rmse_by_step.append(None)
        else:
            rmse_by_step.append(float(rmse(yt[:, k, :][mk], yp[:, k, :][mk])))
    out["rmse_by_step"] = rmse_by_step
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n_stations", type=int, default=StageBConfig.n_stations)
    p.add_argument("--granularity", type=str, default=StageBConfig.granularity, choices=["day", "hour"])
    p.add_argument("--max_time", type=int, default=StageBConfig.max_time)
    p.add_argument("--horizon", type=int, default=StageBConfig.horizon)
    p.add_argument("--lookback", type=int, default=StageBConfig.lookback)
    p.add_argument("--max_epochs", type=int, default=StageBConfig.max_epochs)
    p.add_argument("--hidden", type=int, default=StageBConfig.hidden, help="STGCN+GRU 隐层宽度（受控对比可调）")
    p.add_argument("--seed", type=int, default=StageBConfig.seed)
    p.add_argument("--no_amp", action="store_true", help="禁用 CUDA 混合精度（默认在 GPU 上启用 AMP）")
    p.add_argument("--out_subdir", type=str, default="", help="写入 results/stage_b/<subdir>/，避免实验互相覆盖")
    p.add_argument("--patience", type=int, default=0, help="早停：验证 RMSE 连续若干轮无提升则停止；0 表示关闭")
    p.add_argument("--loss", type=str, default="mse", choices=["mse", "huber"], help="训练回归损失")
    p.add_argument("--huber_delta", type=float, default=1.0)
    p.add_argument("--horizon_weight", type=str, default="none", choices=["none", "decay"], help="多步预测时对远步降权")
    p.add_argument("--split", type=str, default="windows", choices=["windows", "time"], help="滑窗切分方式")
    p.add_argument("--no_panel_cache", action="store_true", help="禁用面板 npz 缓存（默认启用）")
    args = p.parse_args()

    cfg = StageBConfig(
        n_stations=args.n_stations,
        granularity=args.granularity,
        max_time=args.max_time,
        horizon=args.horizon,
        lookback=args.lookback,
        max_epochs=args.max_epochs,
        seed=args.seed,
        split=args.split,
        hidden=int(args.hidden),
    )
    seed_everything(cfg.seed)
    paths = get_paths()
    out_dir = stage_output_dir(paths, "stage_b", args.out_subdir or None)
    ensure_dir(out_dir)

    fp = {
        "granularity": cfg.granularity,
        "n_stations": cfg.n_stations,
        "max_time": cfg.max_time,
        "lookback": cfg.lookback,
        "horizon": cfg.horizon,
        "target": cfg.target,
        "min_target_ratio_for_date": cfg.min_target_ratio_for_date,
        "k_city": cfg.k_city,
        "k_state": cfg.k_state,
    }
    digest = panel_cache_digest(paths, fp)
    cpath = panel_cache_path(paths, digest)
    panel: tuple | None = None
    if not args.no_panel_cache:
        panel = try_load_panel_npz(cpath)
    if panel is None:
        panel = build_station_panel(cfg, paths)
        if not args.no_panel_cache:
            X0, y0, sid0, d0, A0, ym0, ys0 = panel
            save_panel_npz(cpath, X0, y0, sid0, d0, A0, ym0, ys0)
    X, y_scaled, station_ids, dates, A_norm, y_mean, y_std = panel

    Xw, yw = make_windows(X, y_scaled, cfg.lookback, cfg.horizon)
    if cfg.split == "time":
        sp = time_split_index_for_windows(len(dates), cfg.lookback, cfg.horizon, cfg.train_ratio, cfg.val_ratio)
    else:
        sp = time_split_index(len(Xw), train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
    tr = (Xw[: sp.train_end], yw[: sp.train_end])
    va = (Xw[sp.train_end : sp.val_end], yw[sp.train_end : sp.val_end])
    te = (Xw[sp.val_end :], yw[sp.val_end :])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and not args.no_amp
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
    model = STGCN_GRU(n_features=X.shape[-1], hidden=cfg.hidden, horizon=cfg.horizon).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    scaler = torch_amp.GradScaler("cuda", enabled=use_amp) if device == "cuda" else None

    hist = {"train": [], "val_mse": [], "val_rmse": []}
    best = float("inf")
    best_epoch: int | None = None
    best_state = None
    early_stop_reason: str | None = None
    stall = 0

    A_t = torch.tensor(A_norm, dtype=torch.float32, device=device)
    Xtr, ytr = tr
    Xva, yva = va

    hw = horizon_weight_tensor(cfg.horizon, args.horizon_weight, device=torch.device(device), dtype=torch.float32)
    train_loader = numpy_loader(Xtr, ytr, cfg.batch_size, shuffle=True, pin_memory=True)

    for epoch in trange(cfg.max_epochs, desc="train StageB(STGCN+GRU)"):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb_t = xb.to(device, non_blocking=True)
            yb_t = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch_amp.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                out = model(xb_t, A_t)  # [B,h,N]
                loss = masked_regression_loss(
                    out,
                    yb_t,
                    loss=args.loss,
                    huber_delta=float(args.huber_delta),
                    horizon_weights=hw,
                )
            if not torch.isfinite(loss):
                continue
            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            losses.append(float(loss.detach().cpu().item()))
        tr_loss = float(np.mean(losses)) if losses else float("nan")
        va_mae, va_rmse = eval_model(model, Xva, yva, y_mean, y_std, A_norm, device)
        va_mse = dataset_masked_loss_from_numpy(
            model,
            Xva,
            yva,
            device,
            512,
            lambda xb: model(xb, A_t),
            loss="mse",
            huber_delta=float(args.huber_delta),
            horizon_weight_mode=args.horizon_weight if args.horizon_weight != "none" else None,
            horizon=cfg.horizon,
        )
        hist["train"].append(tr_loss)
        hist["val_mse"].append(va_mse)
        hist["val_rmse"].append(va_rmse)
        improved = False
        if math.isfinite(va_rmse) and va_rmse < best:
            best = va_rmse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = True
        if args.patience and args.patience > 0:
            stall = 0 if improved else stall + 1
            if stall >= args.patience:
                early_stop_reason = "patience"
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, out_dir / "best_model.pt")

    Xte, yte = te
    te_step = eval_model_by_step(model, Xte, yte, y_mean, y_std, A_norm, device)
    te_mae, te_rmse = te_step.get("mae"), te_step.get("rmse")
    te_mae_f = float(te_mae) if te_mae is not None else float("nan")
    te_rmse_f = float(te_rmse) if te_rmse is not None else float("nan")
    if not math.isfinite(te_mae_f):
        te_mae_f = None
    if not math.isfinite(te_rmse_f):
        te_rmse_f = None

    metrics = {
        "model": "STGCN+GRU",
        "mae": te_mae_f,
        "rmse": te_rmse_f,
        "rmse_by_step": te_step.get("rmse_by_step", []),
        "amp": use_amp,
        "n_stations": cfg.n_stations,
        "n_time": len(dates),
    }

    # Debug baseline: persistence using the appended y_ffill channel (scaled).
    # This helps verify that the residual/base channel is effective.
    try:
        base_scaled = Xte[:, -1, :, -2]  # [B,N]
        yt = yte * y_std[None, None, :] + y_mean[None, None, :]
        yp = np.repeat(base_scaled[:, None, :], yte.shape[1], axis=1) * y_std[None, None, :] + y_mean[None, None, :]
        m = np.isfinite(yt) & np.isfinite(yp)
        if m.sum() > 0:
            base_mae = float(mae(yt[m], yp[m]))
            base_rmse = float(rmse(yt[m], yp[m]))
        else:
            base_mae, base_rmse = None, None
        metrics["persistence_from_channel_mae"] = base_mae
        metrics["persistence_from_channel_rmse"] = base_rmse
    except Exception:
        pass

    test_mse_scaled = dataset_masked_loss_from_numpy(
        model,
        Xte,
        yte,
        device,
        512,
        lambda xb: model(xb, A_t),
        loss="mse",
        huber_delta=float(args.huber_delta),
        horizon_weight_mode=args.horizon_weight if args.horizon_weight != "none" else None,
        horizon=cfg.horizon,
    )
    metrics["test_masked_mse_scaled"] = test_mse_scaled if math.isfinite(test_mse_scaled) else None

    cfg_dump = {
        **asdict(cfg),
        "out_subdir": (args.out_subdir or None) or None,
        "train_loss": args.loss,
        "huber_delta": float(args.huber_delta),
        "horizon_weight": args.horizon_weight,
        "patience": int(args.patience),
        "panel_cache": (
            str(cpath.relative_to(paths.root))
            if not args.no_panel_cache
            and cpath.is_relative_to(paths.root)
            else (str(cpath) if not args.no_panel_cache else None)
        ),
    }
    history = training_history_payload(
        hist["train"],
        hist["val_rmse"],
        best_epoch=best_epoch,
        best_val_rmse=best,
        val_mse=hist["val_mse"],
        early_stop=early_stop_reason,
    )
    (out_dir / "stage_b_metrics.json").write_text(
        json.dumps({"config": cfg_dump, "history": history, "metrics": metrics, "stations": station_ids}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # plots：MSE 与 RMSE 分图，避免不同量纲挤在同一 y 轴
    p1 = out_dir / "stage_b_loss.png"
    save_training_curve_mse_and_rmse(
        p1,
        hist["train"],
        hist["val_mse"],
        hist["val_rmse"],
        "阶段 B 训练曲线（STGCN+GRU）",
    )

    # prediction curve for one station (first station)
    with torch.no_grad():
        xb = torch.tensor(Xte, dtype=torch.float32, device=device)
        yp = model(xb, A_t).detach().cpu().numpy()[:, 0, :]  # [B,N]
    yt = yte[:, 0, :]
    station0 = station_ids[0]
    plt.figure(figsize=(10, 4.8))
    n = min(200, len(yt))
    plt.plot(np.arange(n), yt[:n, 0], label="真实值", linewidth=2)
    plt.plot(np.arange(n), yp[:n, 0], label="预测值", alpha=0.9)
    plt.title(f"阶段 B 单站点预测曲线（{station0}，测试集前 {n} 点）")
    plt.xlabel("测试样本序号")
    plt.ylabel(cfg.target)
    plt.legend()
    plt.tight_layout()
    p2 = out_dir / "stage_b_pred_curve_station0.png"
    plt.savefig(p2, dpi=160)
    plt.close()

    # copy to docs/assets and latex/picture
    for p in [p1, p2]:
        for dest in [paths.docs_assets, paths.latex_picture]:
            ensure_dir(dest)
            (dest / p.name).write_bytes(p.read_bytes())

    print("Stage B done. Test metrics:", metrics)
    print("Outputs:", str(out_dir))


if __name__ == "__main__":
    main()

