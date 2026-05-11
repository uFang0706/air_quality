from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aq.config import get_paths  # noqa: E402
from aq.utils import ensure_dir, mae, rmse, seed_everything, sliding_windows, time_split_index  # noqa: E402


@dataclass(frozen=True)
class BaselineCfg:
    city: str = "Delhi"
    target: str = "PM2.5"
    lookback: int = 30
    horizon: int = 1
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    seed: int = 42


def build_series(df: pd.DataFrame, cfg: BaselineCfg) -> np.ndarray:
    df = df[df["City"] == cfg.city].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df[df["Date"].notna()].sort_values("Date").reset_index(drop=True)
    df = df[df[cfg.target].notna()].copy()
    return df[cfg.target].to_numpy(dtype=float)


def make_y_windows(y: np.ndarray, lookback: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    # X not used for baselines; still use same windowing to align with Stage A
    Xw, yw = [], []
    dummy_x = y.reshape(-1, 1)
    for X1, y1 in sliding_windows(dummy_x, y, lookback=lookback, horizon=horizon):
        Xw.append(X1)
        yw.append(y1)
    return np.stack(Xw), np.stack(yw)


def baseline_persistence_last(y_hist: np.ndarray) -> float:
    return float(y_hist[-1])


def eval_baseline(yw: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    yt = yw.reshape(-1)
    yp = preds.reshape(-1)
    return {"mae": mae(yt, yp), "rmse": rmse(yt, yp)}


def main() -> None:
    cfg = BaselineCfg()
    seed_everything(cfg.seed)
    paths = get_paths()
    out_dir = paths.results / "stage_a"
    ensure_dir(out_dir)

    df = pd.read_csv(paths.datasets / "city_day.csv")
    y = build_series(df, cfg)
    Xw, yw = make_y_windows(y, cfg.lookback, cfg.horizon)
    sp = time_split_index(len(Xw), train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
    y_test = yw[sp.val_end :]
    X_test = Xw[sp.val_end :]  # [B,L,1]

    # persistence baseline: predict each horizon step as last observed value
    last = X_test[:, -1, 0]  # [B]
    preds = np.repeat(last[:, None], cfg.horizon, axis=1)
    metrics = eval_baseline(y_test, preds)

    payload = {"config": asdict(cfg), "baseline": "persistence_last", "metrics": metrics}
    (out_dir / "stage_a_baseline_persistence.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Stage A baseline done:", payload)


if __name__ == "__main__":
    main()

