from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import trange

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from aq.config import get_paths, stage_output_dir  # noqa: E402
from aq.panel_cache import panel_cache_digest, panel_cache_path, save_panel_npz, try_load_panel_npz  # noqa: E402
from aq.plotting import save_training_curve_mse_and_rmse, setup_matplotlib_chinese  # noqa: E402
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
class StageCConfig:
    # reuse Stage B data settings by default
    n_stations: int = 25
    target: str = "PM2.5"
    lookback: int = 21
    horizon: int = 1
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    max_epochs: int = 20
    batch_size: int = 64
    lr: float = 8e-4
    d_model: int = 64
    nhead: int = 4
    nlayers: int = 2
    seed: int = 42


class AirFormerLite(nn.Module):
    """
    一个“论文风格”的轻量时空 Transformer：
    - 时间：对每个站点的 lookback 序列做 TransformerEncoder
    - 空间：对同一时间步的 N 个站点做自注意力交互（跨站点）
    """

    def __init__(self, n_features: int, n_nodes: int, d_model: int, horizon: int, nhead: int, nlayers: int):
        super().__init__()
        self.n_nodes = n_nodes
        self.d_model = d_model
        self.feat_proj = nn.Linear(n_features, d_model)
        self.node_emb = nn.Embedding(n_nodes, d_model)

        t_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=0.1, batch_first=True)
        self.temporal = nn.TransformerEncoder(t_layer, num_layers=nlayers)

        s_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=0.1, batch_first=True)
        self.spatial = nn.TransformerEncoder(s_layer, num_layers=1)

        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, horizon))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # X: [B, L, N, F]
        B, L, N, F = X.shape
        x = self.feat_proj(X)  # [B,L,N,D]
        node_ids = torch.arange(N, device=X.device)
        x = x + self.node_emb(node_ids)[None, None, :, :]  # add node embedding

        # temporal encoder per node
        x = x.permute(0, 2, 1, 3).contiguous()  # [B,N,L,D]
        x = x.reshape(B * N, L, self.d_model)
        x = self.temporal(x)
        x_last = x[:, -1, :]  # [B*N,D]
        x_last = x_last.reshape(B, N, self.d_model)  # [B,N,D]

        # spatial attention across nodes
        x_sp = self.spatial(x_last)  # [B,N,D]

        # predict for each node
        y = self.head(x_sp)  # [B,N,h]
        y = y.permute(0, 2, 1).contiguous()  # [B,h,N]
        return torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def eval_model(model: nn.Module, X: np.ndarray, y_scaled: np.ndarray, y_mean: np.ndarray | float, y_std: np.ndarray | float, device: str) -> tuple[float, float]:
    """与 Stage B 一致：全站点、全预测步，仅在有限标签上聚合 MAE/RMSE。"""
    model.eval()
    preds = []
    for s in range(0, len(X), 256):
        xb = torch.tensor(X[s : s + 256], dtype=torch.float32, device=device)
        out = model(xb).detach().cpu().numpy()  # [B,h,N] scaled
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

    cfg = StageCConfig()
    seed_everything(cfg.seed)
    paths = get_paths()
    out_dir = stage_output_dir(paths, "stage_c", args.out_subdir or None)
    ensure_dir(out_dir)

    bcfg = StageBConfig(
        n_stations=cfg.n_stations,
        target=cfg.target,
        granularity=args.granularity,
        max_time=args.max_time,
        lookback=cfg.lookback,
        horizon=cfg.horizon,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        split=args.split,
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

    Xw, yw = make_windows(X, y_scaled, cfg.lookback, cfg.horizon)
    if bcfg.split == "time":
        sp = time_split_index_for_windows(len(dates), cfg.lookback, cfg.horizon, cfg.train_ratio, cfg.val_ratio)
    else:
        sp = time_split_index(len(Xw), train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
    tr = (Xw[: sp.train_end], yw[: sp.train_end])
    va = (Xw[sp.train_end : sp.val_end], yw[sp.train_end : sp.val_end])
    te = (Xw[sp.val_end :], yw[sp.val_end :])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AirFormerLite(n_features=X.shape[-1], n_nodes=cfg.n_stations, d_model=cfg.d_model, horizon=cfg.horizon, nhead=cfg.nhead, nlayers=cfg.nlayers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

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

    for epoch in trange(cfg.max_epochs, desc="train StageC(AirFormerLite)"):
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
        va_mae, va_rmse = eval_model(model, Xva, yva, y_mean, y_std, device)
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
    metrics = {"model": "AirFormerLite", "mae": float(te_mae), "rmse": float(te_rmse), "n_stations": cfg.n_stations, "n_time": len(dates)}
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
        "granularity": args.granularity,
        "max_time": args.max_time,
        "split": args.split,
        "out_subdir": (args.out_subdir or None) or None,
        "train_loss": args.loss,
        "horizon_weight": args.horizon_weight,
        "patience": args.patience,
    }
    (out_dir / "stage_c_metrics.json").write_text(
        json.dumps({"config": cfg_dump, "history": history, "metrics": metrics, "stations": station_ids}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # plots
    p1 = out_dir / "stage_c_loss.png"
    save_training_curve_mse_and_rmse(
        p1,
        hist["train"],
        hist["val_mse"],
        hist["val_rmse"],
        "阶段 C 训练曲线（AirFormerLite）",
    )

    # prediction curve for one station
    with torch.no_grad():
        xb = torch.tensor(Xte, dtype=torch.float32, device=device)
        yp_s = model(xb).detach().cpu().numpy()[:, 0, :]  # [B,N] scaled
    yt_s = yte[:, 0, :]
    yp = yp_s * y_std + y_mean
    yt = yt_s * y_std + y_mean
    station0 = station_ids[0]
    plt.figure(figsize=(10, 4.8))
    n = min(200, len(yt))
    plt.plot(np.arange(n), yt[:n, 0], label="真实值", linewidth=2)
    plt.plot(np.arange(n), yp[:n, 0], label="预测值", alpha=0.9)
    plt.title(f"阶段 C 单站点预测曲线（{station0}，测试集前 {n} 点）")
    plt.xlabel("测试样本序号")
    plt.ylabel(cfg.target)
    plt.legend()
    plt.tight_layout()
    p2 = out_dir / "stage_c_pred_curve_station0.png"
    plt.savefig(p2, dpi=160)
    plt.close()

    # copy to docs/assets and latex/picture
    for p in [p1, p2]:
        for dest in [paths.docs_assets, paths.latex_picture]:
            ensure_dir(dest)
            (dest / p.name).write_bytes(p.read_bytes())

    print("Stage C done. Test metrics:", metrics)
    print("Outputs:", str(out_dir))


if __name__ == "__main__":
    main()

