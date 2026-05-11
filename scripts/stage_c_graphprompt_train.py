from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import amp as torch_amp
from tqdm import trange

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from aq.config import get_paths, stage_output_dir  # noqa: E402
from aq.panel_cache import panel_cache_digest, panel_cache_path, save_panel_npz, try_load_panel_npz  # noqa: E402
from aq.plotting import save_training_curve_mse_and_rmse  # noqa: E402
from aq.torch_metrics import dataset_masked_loss_from_numpy, horizon_weight_tensor, masked_regression_loss  # noqa: E402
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
from stage_b_train import StageBConfig, build_station_panel, make_windows  # noqa: E402


@dataclass(frozen=True)
class StageCGraphPromptConfig:
    """
    Stage C (targeting C > B):
    - Temporal Transformer per node (optionally prompt tokens)
    - Spatial inductive bias: (weak graph + adaptive learned graph) + graph propagation
    - Missingness-as-feature
    """

    n_stations: int = 100
    target: str = "PM2.5"
    granularity: str = "day"
    max_time: int | None = None
    lookback: int = 21
    horizon: int = 1
    train_ratio: float = 0.7
    val_ratio: float = 0.1

    # Keep modest by default; CPU training is slow.
    max_epochs: int = 30
    batch_size: int = 64
    lr: float = 8e-4
    # Align with Stage B (AdamW default 0). Strong L2 often hurts residual forecasting vs persistence.
    weight_decay: float = 0.0

    d_model: int = 64
    nhead: int = 4
    nlayers_time: int = 2
    dropout: float = 0.1

    # prompt tokens (LLM-style prefix) for temporal encoder
    prompt_len: int = 4

    # adaptive graph learning (GraphWaveNet/MTGNN style)
    graph_emb_dim: int = 16
    graph_topk: int = 40
    alpha_weak: float = 0.15  # rely more on adaptive graph
    prop_steps: int = 3  # K-hop propagation

    seed: int = 42

    # data settings (reuse scalable alignment)
    min_target_ratio_for_date: float = 0.05
    k_city: int = 8
    k_state: int = 4
    split: str = "windows"


class SinCosPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[-2]
        return x + self.pe[:L].to(x.dtype)


def _add_missingness_feature(X: np.ndarray) -> np.ndarray:
    miss_any = (~np.isfinite(X)).any(axis=-1, keepdims=True).astype(np.float32)
    X_filled = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return np.concatenate([X_filled, miss_any], axis=-1)


@torch.no_grad()
def eval_model(model: "GraphPromptFormer", A_weak: torch.Tensor, X: np.ndarray, y_scaled: np.ndarray, y_mean: float, y_std: float, device: str) -> tuple[float, float]:
    model.eval()
    preds = []
    for s in range(0, len(X), 256):
        xb = torch.tensor(X[s : s + 256], dtype=torch.float32, device=device)
        out = model(xb, A_weak).detach().cpu().numpy()  # [B,h,N]
        preds.append(out)
    yp_s = np.concatenate(preds, axis=0)  # [B,h,N]
    yt_s = y_scaled  # [B,h,N]
    if isinstance(y_mean, np.ndarray):
        yp = yp_s * y_std[None, None, :] + y_mean[None, None, :]
        yt = yt_s * y_std[None, None, :] + y_mean[None, None, :]
    else:
        yp = yp_s * y_std + y_mean
        yt = yt_s * y_std + y_mean
    m = np.isfinite(yt) & np.isfinite(yp)
    if m.sum() == 0:
        return float("nan"), float("nan")
    return mae(yt[m], yp[m]), rmse(yt[m], yp[m])


@torch.no_grad()
def eval_model_by_step(
    model: "GraphPromptFormer",
    A_weak: torch.Tensor,
    X: np.ndarray,
    y_scaled: np.ndarray,
    y_mean: float,
    y_std: float,
    device: str,
) -> dict[str, object]:
    model.eval()
    preds = []
    for s in range(0, len(X), 256):
        xb = torch.tensor(X[s : s + 256], dtype=torch.float32, device=device)
        out = model(xb, A_weak).detach().cpu().numpy()  # [B,h,N]
        preds.append(out)
    yp_s = np.concatenate(preds, axis=0)  # [B,h,N]
    yt_s = y_scaled  # [B,h,N]

    if isinstance(y_mean, np.ndarray):
        yp = yp_s * y_std[None, None, :] + y_mean[None, None, :]
        yt = yt_s * y_std[None, None, :] + y_mean[None, None, :]
    else:
        yp = yp_s * y_std + y_mean
        yt = yt_s * y_std + y_mean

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


class AdaptiveGraph(nn.Module):
    """
    GraphWaveNet-style adaptive adjacency:
      A = softmax(relu(E1 E2^T))
    plus Top-k sparsification for scalability.
    """

    def __init__(self, n_nodes: int, emb_dim: int, topk: int):
        super().__init__()
        self.n_nodes = n_nodes
        self.topk = int(topk)
        self.e1 = nn.Parameter(torch.randn(n_nodes, emb_dim) * 0.02)
        self.e2 = nn.Parameter(torch.randn(n_nodes, emb_dim) * 0.02)

    def forward(self) -> torch.Tensor:
        # scores: [N,N]
        scores = F.relu(self.e1 @ self.e2.t())
        # top-k sparsify per row
        if self.topk > 0 and self.topk < self.n_nodes:
            v, idx = torch.topk(scores, k=self.topk, dim=1)
            mask = torch.zeros_like(scores, dtype=torch.bool)
            mask.scatter_(1, idx, True)
            scores = scores.masked_fill(~mask, float("-inf"))
        A = torch.softmax(scores, dim=1)
        # ensure finite
        A = torch.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
        return A


class MixProp(nn.Module):
    """
    Lightweight K-step propagation:
      H0 = X
      H_{k+1} = A H_k
      concat(H0..HK) -> linear
    """

    def __init__(self, d_model: int, k: int, dropout: float):
        super().__init__()
        self.k = int(k)
        self.out = nn.Linear((self.k + 1) * d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # x: [B,N,D], A:[N,N] (row-stochastic)
        hs = [x]
        h = x
        for _ in range(self.k):
            h = torch.matmul(A, h)  # [B,N,D] via broadcast matmul? (A[N,N] @ h[B,N,D]) works in torch
            hs.append(h)
        z = torch.cat(hs, dim=-1)
        z = self.out(self.dropout(z))
        return z


class GraphPromptFormer(nn.Module):
    """
    Temporal Transformer + (weak+adaptive) graph propagation.
    This keeps Transformer for time, and uses learned graph inductive bias for space.
    """

    def __init__(
        self,
        n_features: int,
        n_nodes: int,
        d_model: int,
        horizon: int,
        nhead: int,
        nlayers_time: int,
        prompt_len: int,
        dropout: float,
        graph_emb_dim: int,
        graph_topk: int,
        alpha_weak: float,
        prop_steps: int,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.d_model = d_model
        self.horizon = horizon
        self.prompt_len = int(prompt_len)
        self.alpha_weak = float(alpha_weak)

        self.feat_proj = nn.Linear(n_features, d_model)
        self.node_emb = nn.Embedding(n_nodes, d_model)
        self.pos = SinCosPositionalEncoding(d_model=d_model, max_len=512)

        if self.prompt_len > 0:
            self.prompt = nn.Parameter(torch.randn(self.prompt_len, d_model) * 0.02)
        else:
            self.prompt = None

        t_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(t_layer, num_layers=nlayers_time)

        self.adp_graph = AdaptiveGraph(n_nodes=n_nodes, emb_dim=graph_emb_dim, topk=graph_topk)
        self.mixprop = MixProp(d_model=d_model, k=prop_steps, dropout=dropout)

        self.fuse = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout))
        # step-aware residual head: produce delta per horizon step
        self.step_emb = nn.Embedding(horizon, d_model)
        self.delta_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def forward(self, X: torch.Tensor, A_weak: torch.Tensor) -> torch.Tensor:
        # X: [B,L,N,F]
        # Residual base: last observed target history (scaled) repeated across horizon.
        # Convention: build_station_panel appends [y_history_ffill, y_history_missing] as the last 2 features.
        base = X[:, -1, :, -2]  # [B,N]
        base = torch.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(1)  # [B,1,N]
        B, L, N, F = X.shape
        x = self.feat_proj(X)  # [B,L,N,D]
        node_ids = torch.arange(N, device=X.device)
        x = x + self.node_emb(node_ids)[None, None, :, :]

        # temporal per node
        x = x.permute(0, 2, 1, 3).contiguous().reshape(B * N, L, self.d_model)  # [B*N,L,D]
        if self.prompt is not None:
            p = self.prompt[None, :, :].expand(B * N, -1, -1)
            x = torch.cat([p, x], dim=1)
        x = self.pos(x)
        x = self.temporal(x)
        x_last = x[:, -1, :].reshape(B, N, self.d_model)  # [B,N,D]
        x_last = torch.nan_to_num(x_last, nan=0.0, posinf=0.0, neginf=0.0)

        # build mixed graph (weak + adaptive)
        A_adp = self.adp_graph()  # [N,N]
        A = self.alpha_weak * A_weak + (1.0 - self.alpha_weak) * A_adp

        # spatial propagation with residual
        x_sp = self.mixprop(x_last, A)
        x_sp = x_last + self.fuse(x_sp)
        x_sp = torch.nan_to_num(x_sp, nan=0.0, posinf=0.0, neginf=0.0)

        steps = torch.arange(self.horizon, device=X.device, dtype=torch.long)  # [h]
        se = self.step_emb(steps)  # [h,D]
        z = x_sp.unsqueeze(1) + se.view(1, self.horizon, 1, self.d_model)  # [B,h,N,D]
        delta = self.delta_head(z).squeeze(-1)  # [B,h,N]
        delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
        y = delta + base  # [B,h,N]
        return y


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n_stations", type=int, default=StageCGraphPromptConfig.n_stations)
    p.add_argument("--granularity", type=str, default=StageCGraphPromptConfig.granularity, choices=["day", "hour"])
    p.add_argument("--max_time", type=int, default=StageCGraphPromptConfig.max_time)
    p.add_argument("--horizon", type=int, default=StageCGraphPromptConfig.horizon)
    p.add_argument("--lookback", type=int, default=StageCGraphPromptConfig.lookback)
    p.add_argument("--max_epochs", type=int, default=StageCGraphPromptConfig.max_epochs)
    p.add_argument("--seed", type=int, default=StageCGraphPromptConfig.seed)
    p.add_argument("--d_model", type=int, default=StageCGraphPromptConfig.d_model)
    p.add_argument("--nlayers_time", type=int, default=StageCGraphPromptConfig.nlayers_time)
    p.add_argument("--nhead", type=int, default=StageCGraphPromptConfig.nhead)
    p.add_argument(
        "--weight_decay",
        type=float,
        default=None,
        help="AdamW weight decay（默认与配置一致，当前默认 0 与 Stage B 对齐）",
    )
    p.add_argument(
        "--no_cosine",
        action="store_true",
        help="关闭余弦退火，学习率全程为 lr（与 Stage B 一样常数 LR）",
    )
    p.add_argument("--no_amp", action="store_true", help="禁用 CUDA 混合精度（默认在 GPU 上启用 AMP）")
    p.add_argument("--out_subdir", type=str, default="")
    p.add_argument("--patience", type=int, default=0)
    p.add_argument("--loss", type=str, default="mse", choices=["mse", "huber"])
    p.add_argument("--huber_delta", type=float, default=1.0)
    p.add_argument("--horizon_weight", type=str, default="none", choices=["none", "decay"])
    p.add_argument("--split", type=str, default="windows", choices=["windows", "time"])
    p.add_argument("--no_panel_cache", action="store_true")
    args = p.parse_args()

    cfg = StageCGraphPromptConfig(
        n_stations=args.n_stations,
        granularity=args.granularity,
        max_time=args.max_time,
        horizon=args.horizon,
        lookback=args.lookback,
        max_epochs=args.max_epochs,
        seed=args.seed,
        d_model=args.d_model,
        nlayers_time=args.nlayers_time,
        nhead=args.nhead,
        split=args.split,
    )
    if args.weight_decay is not None:
        cfg = replace(cfg, weight_decay=float(args.weight_decay))
    seed_everything(cfg.seed)
    paths = get_paths()
    out_dir = stage_output_dir(paths, "stage_c_graphprompt", args.out_subdir or None)
    ensure_dir(out_dir)

    bcfg = StageBConfig(
        n_stations=cfg.n_stations,
        target=cfg.target,
        granularity=cfg.granularity,
        max_time=cfg.max_time,
        lookback=cfg.lookback,
        horizon=cfg.horizon,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        min_target_ratio_for_date=cfg.min_target_ratio_for_date,
        k_city=cfg.k_city,
        k_state=cfg.k_state,
        split=cfg.split,
    )
    fp = {
        "granularity": bcfg.granularity,
        "n_stations": bcfg.n_stations,
        "max_time": bcfg.max_time,
        "lookback": bcfg.lookback,
        "horizon": bcfg.horizon,
        "target": bcfg.target,
        "min_target_ratio_for_date": bcfg.min_target_ratio_for_date,
        "k_city": bcfg.k_city,
        "k_state": bcfg.k_state,
    }
    digest = panel_cache_digest(paths, fp)
    cpath = panel_cache_path(paths, digest)
    panel = None if args.no_panel_cache else try_load_panel_npz(cpath)
    if panel is None:
        panel = build_station_panel(bcfg, paths)
        if not args.no_panel_cache:
            X0, y0, sid0, d0, A0, ym0, ys0 = panel
            save_panel_npz(cpath, X0, y0, sid0, d0, A0, ym0, ys0)
    X, y_scaled, station_ids, dates, A_norm, y_mean, y_std = panel

    Xw, yw = make_windows(X, y_scaled, cfg.lookback, cfg.horizon)
    if bcfg.split == "time":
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
    A_weak = torch.tensor(A_norm, dtype=torch.float32, device=device)

    model = GraphPromptFormer(
        n_features=X.shape[-1],
        n_nodes=cfg.n_stations,
        d_model=cfg.d_model,
        horizon=cfg.horizon,
        nhead=cfg.nhead,
        nlayers_time=cfg.nlayers_time,
        prompt_len=cfg.prompt_len,
        dropout=cfg.dropout,
        graph_emb_dim=cfg.graph_emb_dim,
        graph_topk=cfg.graph_topk,
        alpha_weak=cfg.alpha_weak,
        prop_steps=cfg.prop_steps,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_cosine = not args.no_cosine
    sched: torch.optim.lr_scheduler.LRScheduler | None
    if use_cosine:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.max_epochs))
    else:
        sched = None
    scaler = torch_amp.GradScaler("cuda", enabled=use_amp) if device == "cuda" else None

    hist = {"train": [], "val_mse": [], "val_rmse": []}
    best = float("inf")
    best_epoch: int | None = None
    best_state = None
    early_stop_reason: str | None = None
    stall = 0

    Xtr, ytr = tr
    Xva, yva = va
    hw = horizon_weight_tensor(cfg.horizon, args.horizon_weight, device=torch.device(device), dtype=torch.float32)
    train_loader = numpy_loader(Xtr, ytr, cfg.batch_size, shuffle=True, pin_memory=True)

    for epoch in trange(cfg.max_epochs, desc="train StageC(GraphPromptFormer)"):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb_t = xb.to(device, non_blocking=True)
            yb_t = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch_amp.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                out = model(xb_t, A_weak)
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
        _, va_rmse = eval_model(model, A_weak, Xva, yva, y_mean, y_std, device)
        va_mse = dataset_masked_loss_from_numpy(
            model,
            Xva,
            yva,
            device,
            256,
            lambda xb: model(xb, A_weak),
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
        if sched is not None and losses:
            sched.step()

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, out_dir / "best_model.pt")

    history = training_history_payload(
        hist["train"],
        hist["val_rmse"],
        best_epoch=best_epoch,
        best_val_rmse=best,
        val_mse=hist["val_mse"],
        early_stop=early_stop_reason,
    )

    Xte, yte = te
    te_step = eval_model_by_step(model, A_weak, Xte, yte, y_mean, y_std, device)
    te_mae, te_rmse = te_step.get("mae"), te_step.get("rmse")
    metrics = {
        "model": "GraphPromptFormer",
        "mae": float(te_mae),
        "rmse": float(te_rmse),
        "rmse_by_step": te_step.get("rmse_by_step", []),
        "amp": use_amp,
        "n_stations": cfg.n_stations,
        "n_time": len(dates),
    }
    if not math.isfinite(metrics["mae"]):
        metrics["mae"] = None
    if not math.isfinite(metrics["rmse"]):
        metrics["rmse"] = None

    try:
        base = Xte[:, -1, :, -2]
        with torch.no_grad():
            xb = torch.tensor(Xte[: min(len(Xte), 2048)], dtype=torch.float32, device=device)
            yp = model(xb, A_weak).detach().cpu().numpy()
        base_rep = np.repeat(base[: yp.shape[0]][:, None, :], yp.shape[1], axis=1)
        delta = yp - base_rep
        metrics["debug_mean_abs_delta_scaled"] = float(np.mean(np.abs(delta)))
    except Exception:
        pass

    test_mse_scaled = dataset_masked_loss_from_numpy(
        model,
        Xte,
        yte,
        device,
        256,
        lambda xb: model(xb, A_weak),
        loss="mse",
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
        "no_cosine": bool(args.no_cosine),
    }
    (out_dir / "stage_c_graphprompt_metrics.json").write_text(
        json.dumps({"config": cfg_dump, "history": history, "metrics": metrics, "stations": station_ids}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    p1 = out_dir / "stage_c_graphprompt_loss.png"
    save_training_curve_mse_and_rmse(
        p1,
        hist["train"],
        hist["val_mse"],
        hist["val_rmse"],
        "阶段 C 训练曲线（GraphPromptFormer：Transformer(时间)+AdaptiveGraph(空间)）",
    )

    for dest in [paths.docs_assets, paths.latex_picture]:
        ensure_dir(dest)
        (dest / p1.name).write_bytes(p1.read_bytes())

    print("Stage C(GraphPrompt) done. Test metrics:", metrics)
    print("Outputs:", str(out_dir))


if __name__ == "__main__":
    main()

