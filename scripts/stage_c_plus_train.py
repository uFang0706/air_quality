from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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
class StageCPlusConfig:
    """
    Stage C+ (LLM/foundation-style imitation):
    - prompt tokens (learnable prefixes)
    - memory tokens (learnable latent bank, like retrieval/memory augmentation)
    - missingness-as-feature (adds a mask channel)
    """

    n_stations: int = 100
    target: str = "PM2.5"
    lookback: int = 21
    horizon: int = 1
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    # NOTE: keep this modest by default; this model can be slow on CPU.
    max_epochs: int = 8
    batch_size: int = 64
    lr: float = 8e-4
    d_model: int = 64
    nhead: int = 4
    nlayers_time: int = 2
    nlayers_space: int = 1
    dropout: float = 0.1
    prompt_len: int = 4
    mem_tokens: int = 8
    seed: int = 42

    # data settings (reuse Stage B's scalable alignment)
    min_target_ratio_for_date: float = 0.05
    k_city: int = 8
    k_state: int = 4
    granularity: str = "day"
    max_time: int | None = None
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
        # x: [..., L, D]
        L = x.shape[-2]
        return x + self.pe[:L].to(x.dtype)


class PromptMemoryAirFormer(nn.Module):
    """
    A stronger "paper-like" spatiotemporal Transformer that imitates
    prompt learning and retrieval-augmented memory in foundation models.

    Input: X [B, L, N, F]
    Output: y [B, h, N] (scaled)
    """

    def __init__(
        self,
        n_features: int,
        n_nodes: int,
        d_model: int,
        horizon: int,
        nhead: int,
        nlayers_time: int,
        nlayers_space: int,
        prompt_len: int,
        mem_tokens: int,
        dropout: float,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.d_model = d_model
        self.horizon = horizon
        self.prompt_len = prompt_len
        self.mem_tokens = mem_tokens

        self.feat_proj = nn.Linear(n_features, d_model)
        self.node_emb = nn.Embedding(n_nodes, d_model)

        # prompt tokens (learnable prefixes) for temporal encoder
        self.prompt = nn.Parameter(torch.randn(prompt_len, d_model) * 0.02)

        # memory tokens (learnable latent bank) for spatial encoder
        self.memory = nn.Parameter(torch.randn(mem_tokens, d_model) * 0.02)

        self.pos = SinCosPositionalEncoding(d_model=d_model, max_len=512)

        t_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(t_layer, num_layers=nlayers_time)

        s_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.spatial = nn.TransformerEncoder(s_layer, num_layers=nlayers_space)

        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, horizon))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # X: [B, L, N, F]
        B, L, N, F = X.shape
        x = self.feat_proj(X)  # [B,L,N,D]

        node_ids = torch.arange(N, device=X.device)
        x = x + self.node_emb(node_ids)[None, None, :, :]  # [B,L,N,D]

        # Temporal encoder per node, with prompt prefix
        x = x.permute(0, 2, 1, 3).contiguous()  # [B,N,L,D]
        x = x.reshape(B * N, L, self.d_model)  # [B*N, L, D]

        prompt = self.prompt[None, :, :].expand(B * N, -1, -1)  # [B*N, P, D]
        xt = torch.cat([prompt, x], dim=1)  # [B*N, P+L, D]
        xt = self.pos(xt)
        xt = self.temporal(xt)

        # take the last real token (corresponding to original sequence end)
        x_last = xt[:, -1, :]  # [B*N, D]
        x_last = x_last.reshape(B, N, self.d_model)  # [B,N,D]

        # Spatial encoder with memory tokens
        mem = self.memory[None, :, :].expand(B, -1, -1)  # [B,M,D]
        xs = torch.cat([mem, x_last], dim=1)  # [B, M+N, D]
        xs = self.spatial(xs)
        x_nodes = xs[:, self.mem_tokens :, :]  # [B,N,D]

        y = self.head(x_nodes)  # [B,N,h]
        y = y.permute(0, 2, 1).contiguous()  # [B,h,N]
        return torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def eval_model(model: nn.Module, X: np.ndarray, y_scaled: np.ndarray, y_mean: np.ndarray | float, y_std: np.ndarray | float, device: str) -> tuple[float, float]:
    """与 Stage B / C 一致：全站点、全预测步，仅在有限标签上聚合 MAE/RMSE。"""
    model.eval()
    preds = []
    for s in range(0, len(X), 256):
        xb = torch.tensor(X[s : s + 256], dtype=torch.float32, device=device)
        out = model(xb).detach().cpu().numpy()
        preds.append(out)
    yp_s = np.concatenate(preds, axis=0)
    yt_s = y_scaled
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


def _add_missingness_feature(X: np.ndarray) -> np.ndarray:
    """
    X: [T, N, F] (float, may contain NaNs)
    Returns: [T, N, F+1] where the extra channel is 1 if missing in any original feature at that (t,n).
    """
    miss = ~np.isfinite(X)
    miss_any = miss.any(axis=-1, keepdims=True).astype(np.float32)
    X_filled = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return np.concatenate([X_filled, miss_any], axis=-1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_subdir", type=str, default="")
    p.add_argument("--patience", type=int, default=0)
    p.add_argument("--loss", type=str, default="mse", choices=["mse", "huber"])
    p.add_argument("--huber_delta", type=float, default=1.0)
    p.add_argument("--horizon_weight", type=str, default="none", choices=["none", "decay"])
    p.add_argument("--split", type=str, default="windows", choices=["windows", "time"])
    p.add_argument("--no_panel_cache", action="store_true")
    p.add_argument("--granularity", type=str, default="day", choices=["day", "hour"])
    p.add_argument("--max_time", type=int, default=None)
    args = p.parse_args()

    cfg = StageCPlusConfig(granularity=args.granularity, max_time=args.max_time, split=args.split)
    seed_everything(cfg.seed)
    paths = get_paths()
    out_dir = stage_output_dir(paths, "stage_c_plus", args.out_subdir or None)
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
    X, y_scaled, station_ids, dates, _A_norm, y_mean, y_std = panel

    X2 = _add_missingness_feature(X)
    Xw, yw = make_windows(X2, y_scaled, cfg.lookback, cfg.horizon)
    if bcfg.split == "time":
        sp = time_split_index_for_windows(len(dates), cfg.lookback, cfg.horizon, cfg.train_ratio, cfg.val_ratio)
    else:
        sp = time_split_index(len(Xw), train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
    tr = (Xw[: sp.train_end], yw[: sp.train_end])
    va = (Xw[sp.train_end : sp.val_end], yw[sp.train_end : sp.val_end])
    te = (Xw[sp.val_end :], yw[sp.val_end :])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PromptMemoryAirFormer(
        n_features=X2.shape[-1],
        n_nodes=cfg.n_stations,
        d_model=cfg.d_model,
        horizon=cfg.horizon,
        nhead=cfg.nhead,
        nlayers_time=cfg.nlayers_time,
        nlayers_space=cfg.nlayers_space,
        prompt_len=cfg.prompt_len,
        mem_tokens=cfg.mem_tokens,
        dropout=cfg.dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.max_epochs))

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

    for epoch in trange(cfg.max_epochs, desc="train StageC+(PromptMemory)"):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb_t = xb.to(device, non_blocking=True)
            yb_t = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(xb_t)
            loss = masked_regression_loss(
                out,
                yb_t,
                loss=args.loss,
                huber_delta=float(args.huber_delta),
                horizon_weights=hw,
            )
            if not torch.isfinite(loss):
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu().item()))

        tr_loss = float(np.mean(losses)) if losses else float("nan")
        _, va_rmse = eval_model(model, Xva, yva, y_mean, y_std, device)
        va_mse = dataset_masked_loss_from_numpy(
            model,
            Xva,
            yva,
            device,
            256,
            lambda xb: model(xb),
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
        if losses:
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
    te_mae, te_rmse = eval_model(model, Xte, yte, y_mean, y_std, device)
    metrics = {"model": "PromptMemoryAirFormer", "mae": float(te_mae), "rmse": float(te_rmse), "n_stations": cfg.n_stations, "n_time": len(dates)}
    if not math.isfinite(metrics["mae"]):
        metrics["mae"] = None
    if not math.isfinite(metrics["rmse"]):
        metrics["rmse"] = None

    test_mse_scaled = dataset_masked_loss_from_numpy(
        model,
        Xte,
        yte,
        device,
        256,
        lambda xb: model(xb),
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
        "no_panel_cache": bool(args.no_panel_cache),
    }
    (out_dir / "stage_c_plus_metrics.json").write_text(
        json.dumps({"config": cfg_dump, "history": history, "metrics": metrics, "stations": station_ids}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # plots
    p1 = out_dir / "stage_c_plus_loss.png"
    save_training_curve_mse_and_rmse(
        p1,
        hist["train"],
        hist["val_mse"],
        hist["val_rmse"],
        "阶段 C+ 训练曲线（Prompt+Memory ST-Transformer）",
    )

    # copy plot to docs/assets and latex/picture
    for dest in [paths.docs_assets, paths.latex_picture]:
        ensure_dir(dest)
        (dest / p1.name).write_bytes(p1.read_bytes())

    print("Stage C+ done. Test metrics:", metrics)
    print("Outputs:", str(out_dir))


if __name__ == "__main__":
    main()

