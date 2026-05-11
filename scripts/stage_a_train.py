from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tqdm import trange

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aq.config import get_paths  # noqa: E402
from aq.plotting import setup_matplotlib_chinese  # noqa: E402
from aq.utils import ensure_dir, mae, rmse, seed_everything, sliding_windows, time_split_index  # noqa: E402


@dataclass(frozen=True)
class StageAConfig:
    city: str = "Delhi"
    target: str = "PM2.5"
    lookback: int = 30
    horizon: int = 1
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    max_epochs: int = 25
    batch_size: int = 256
    lr: float = 1e-3
    hidden: int = 64
    seed: int = 42


FEATURES = [
    "PM10",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
    "Toluene",
    "Xylene",
]


class LSTMForecaster(nn.Module):
    def __init__(self, n_features: int, hidden: int, horizon: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden, batch_first=True, num_layers=2, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, F]
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)  # [B, horizon]


class TinyTransformerForecaster(nn.Module):
    def __init__(self, n_features: int, d_model: int, horizon: int, nhead: int = 4, nlayers: int = 2):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, F]
        h = self.proj(x)
        h = self.enc(h)
        last = h[:, -1, :]
        return self.head(last)


def make_windows(df_city: pd.DataFrame, cfg: StageAConfig) -> tuple[np.ndarray, np.ndarray, list[pd.Timestamp], float, float]:
    df_city = df_city.sort_values("Date").reset_index(drop=True)
    df_city["Date"] = pd.to_datetime(df_city["Date"], errors="coerce")
    df_city = df_city[df_city["Date"].notna()].copy()

    # basic time features
    df_city["year"] = df_city["Date"].dt.year.astype(float)
    df_city["month"] = df_city["Date"].dt.month.astype(float)
    df_city["dayofweek"] = df_city["Date"].dt.dayofweek.astype(float)
    df_city["dayofyear"] = df_city["Date"].dt.dayofyear.astype(float)

    # keep rows where target is present (no imputation on target)
    df_city = df_city[df_city[cfg.target].notna()].copy()

    feat_cols = [c for c in FEATURES if c in df_city.columns] + ["year", "month", "dayofweek", "dayofyear"]
    X_raw = df_city[feat_cols].to_numpy(dtype=float)
    y_raw = df_city[[cfg.target]].to_numpy(dtype=float).reshape(-1)
    dates = df_city["Date"].tolist()

    # split by time index BEFORE fitting imputers/scalers to avoid leakage
    sp = time_split_index(len(df_city), train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
    X_train_raw = X_raw[: sp.train_end]
    y_train_raw = y_raw[: sp.train_end]

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_imp = imputer.fit_transform(X_train_raw)
    X_train_scaled = scaler.fit_transform(X_train_imp)

    # transform full X with train-fitted transformers
    X_all = scaler.transform(imputer.transform(X_raw))

    # scale y using train-only stats for stability
    y_mean = float(np.mean(y_train_raw))
    y_std = float(np.std(y_train_raw) + 1e-6)
    y_all = (y_raw - y_mean) / y_std

    Xw, yw, dw = [], [], []
    for i, (X1, y1) in enumerate(sliding_windows(X_all, y_all, lookback=cfg.lookback, horizon=cfg.horizon)):
        Xw.append(X1)
        yw.append(y1)
        # window ends at index i+lookback-1; prediction starts at i+lookback
        dw.append(dates[i + cfg.lookback])

    return np.stack(Xw), np.stack(yw), dw, y_mean, y_std


def split_windows(Xw: np.ndarray, yw: np.ndarray, cfg: StageAConfig) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    sp = time_split_index(len(Xw), train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
    tr = (Xw[: sp.train_end], yw[: sp.train_end])
    va = (Xw[sp.train_end : sp.val_end], yw[sp.train_end : sp.val_end])
    te = (Xw[sp.val_end :], yw[sp.val_end :])
    return tr, va, te


def batches(X: np.ndarray, y: np.ndarray, batch_size: int):
    idx = np.arange(len(X))
    np.random.shuffle(idx)
    for s in range(0, len(idx), batch_size):
        j = idx[s : s + batch_size]
        yield X[j], y[j]


@torch.no_grad()
def eval_model(
    model: nn.Module,
    X: np.ndarray,
    y_scaled: np.ndarray,
    y_mean: float,
    y_std: float,
    device: str,
) -> tuple[float, float, float, float]:
    model.eval()
    pred = []
    for s in range(0, len(X), 2048):
        xb = torch.tensor(X[s : s + 2048], dtype=torch.float32, device=device)
        out = model(xb).detach().cpu().numpy()
        pred.append(out)
    yp_s = np.concatenate(pred, axis=0).reshape(-1)
    yt_s = y_scaled.reshape(-1)
    mae_s, rmse_s = mae(yt_s, yp_s), rmse(yt_s, yp_s)
    yp = yp_s * y_std + y_mean
    yt = yt_s * y_std + y_mean
    mae_r, rmse_r = mae(yt, yp), rmse(yt, yp)
    return mae_s, rmse_s, mae_r, rmse_r


def fit_one(model: nn.Module, tr, va, cfg: StageAConfig, y_mean: float, y_std: float, device: str):
    Xtr, ytr = tr
    Xva, yva = va
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    hist = {"train": [], "val": []}

    best = float("inf")
    best_state = None

    for _ in trange(cfg.max_epochs, desc=f"train {model.__class__.__name__}"):
        model.train()
        losses = []
        for xb, yb in batches(Xtr, ytr, cfg.batch_size):
            xb_t = torch.tensor(xb, dtype=torch.float32, device=device)
            yb_t = torch.tensor(yb, dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            out = model(xb_t)
            loss = loss_fn(out, yb_t)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu().item()))

        tr_loss = float(np.mean(losses)) if losses else float("nan")
        _, va_rmse_s, _, _ = eval_model(model, Xva, yva, y_mean, y_std, device)
        hist["train"].append(tr_loss)
        hist["val"].append(va_rmse_s)
        if va_rmse_s < best:
            best = va_rmse_s
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


def save_plots(
    cfg: StageAConfig,
    histories: dict[str, dict],
    metrics: dict[str, dict],
    y_true: np.ndarray,
    preds: dict[str, np.ndarray],
    dates: list,
    out_dir: Path,
    y_mean: float,
    y_std: float,
) -> dict[str, Path]:
    ensure_dir(out_dir)
    setup_matplotlib_chinese()
    paths: dict[str, Path] = {}

    # loss curve
    plt.figure(figsize=(9.5, 4.8))
    for name, h in histories.items():
        plt.plot(h["train"], label=f"{name} 训练（MSE）")
        plt.plot(h["val"], label=f"{name} 验证（RMSE）")
    plt.title(f"阶段 A 训练曲线（{cfg.city}，目标={cfg.target}）")
    plt.xlabel("轮次")
    plt.ylabel("损失 / 指标")
    plt.legend()
    plt.tight_layout()
    p1 = out_dir / "stage_a_loss.png"
    plt.savefig(p1, dpi=160)
    plt.close()
    paths["stage_a_loss"] = p1

    # performance bar
    plt.figure(figsize=(8.8, 4.6))
    labels = list(metrics.keys())
    maes = [metrics[k]["mae"] for k in labels]
    rmses = [metrics[k]["rmse"] for k in labels]
    x = np.arange(len(labels))
    w = 0.35
    plt.bar(x - w / 2, maes, width=w, label="MAE")
    plt.bar(x + w / 2, rmses, width=w, label="RMSE")
    plt.xticks(x, labels)
    plt.title("阶段 A 模型误差对比（测试集）")
    plt.ylabel("误差（越低越好）")
    plt.legend()
    plt.tight_layout()
    p2 = out_dir / "stage_a_metrics.png"
    plt.savefig(p2, dpi=160)
    plt.close()
    paths["stage_a_metrics"] = p2

    # prediction curve (sample)
    plt.figure(figsize=(10, 4.8))
    n = min(180, len(y_true))
    xs = np.arange(n)
    plt.plot(xs, y_true[:n], label="真实值", linewidth=2)
    for name, yp in preds.items():
        plt.plot(xs, yp[:n], label=name, alpha=0.9)
    plt.title(f"阶段 A 预测曲线（测试集前 {n} 点）")
    plt.xlabel("测试样本序号")
    plt.ylabel(f"{cfg.target}（标准化后）")
    plt.legend()
    plt.tight_layout()
    p3 = out_dir / "stage_a_pred_curve.png"
    plt.savefig(p3, dpi=160)
    plt.close()
    paths["stage_a_pred_curve"] = p3

    # save metrics json
    meta = {"config": {**asdict(cfg), "y_mean": y_mean, "y_std": y_std}, "metrics": metrics}
    (out_dir / "stage_a_metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return paths


def main() -> None:
    cfg = StageAConfig()
    seed_everything(cfg.seed)
    paths = get_paths()
    out_dir = paths.results / "stage_a"
    ensure_dir(out_dir)

    df = pd.read_csv(paths.datasets / "city_day.csv")
    df_city = df[df["City"] == cfg.city].copy()
    Xw, yw, dw, y_mean, y_std = make_windows(df_city, cfg)
    tr, va, te = split_windows(Xw, yw, cfg)
    Xte, yte = te

    device = "cuda" if torch.cuda.is_available() else "cpu"

    models = {
        "LSTM": LSTMForecaster(n_features=Xw.shape[-1], hidden=cfg.hidden, horizon=cfg.horizon),
        "Transformer": TinyTransformerForecaster(n_features=Xw.shape[-1], d_model=64, horizon=cfg.horizon),
    }

    histories = {}
    metrics = {}
    preds = {}
    for name, model in models.items():
        hist = fit_one(model, tr, va, cfg, y_mean, y_std, device)
        histories[name] = hist
        te_mae_s, te_rmse_s, te_mae, te_rmse = eval_model(model, Xte, yte, y_mean, y_std, device)
        metrics[name] = {"mae_scaled": te_mae_s, "rmse_scaled": te_rmse_s, "mae": te_mae, "rmse": te_rmse}
        with torch.no_grad():
            xb = torch.tensor(Xte, dtype=torch.float32, device=device)
            yp = model(xb).detach().cpu().numpy().reshape(-1)
        preds[name] = yp

    # plots -> docs/assets and latex/picture
    plot_paths = save_plots(cfg, histories, metrics, yte.reshape(-1), preds, dw, out_dir, y_mean, y_std)
    for _, p in plot_paths.items():
        # copy to docs/assets and latex/picture
        for dest_dir in [paths.docs_assets, paths.latex_picture]:
            ensure_dir(dest_dir)
            (dest_dir / p.name).write_bytes(p.read_bytes())

    print("Stage A done. Outputs:", str(out_dir))


if __name__ == "__main__":
    main()

