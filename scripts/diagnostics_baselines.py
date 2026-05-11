from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from aq.config import get_paths  # noqa: E402
from aq.utils import mae, rmse, time_split_index  # noqa: E402
from stage_b_train import StageBConfig, build_station_panel, make_windows  # noqa: E402


@dataclass(frozen=True)
class BaselineRec:
    n_stations: int
    n_time: int
    finite_frac: float
    mean_pred_mae: float
    mean_pred_rmse: float
    persistence_mae: float
    persistence_rmse: float


def main() -> None:
    paths = get_paths()
    out = ROOT / "results" / "baselines.json"

    recs: list[dict] = []
    for N in [25, 50, 100, 200, 300]:
        cfg = StageBConfig(n_stations=N, target="PM2.5", lookback=21, horizon=1, min_target_ratio_for_date=0.05, k_city=8, k_state=4)
        X, y, station_ids, dates, A, y_mean, y_std = build_station_panel(cfg, paths)
        Xw, yw = make_windows(X, y, cfg.lookback, cfg.horizon)
        sp = time_split_index(len(Xw), train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
        Xte = Xw[sp.val_end :]
        yte = yw[sp.val_end :, 0, :]

        yt = yte * y_std[None, :] + y_mean[None, :]
        # mean predictor in scaled space -> 0
        yp_mean = np.zeros_like(yte) * y_std[None, :] + y_mean[None, :]

        # persistence using appended y_history channel
        yp_persist = Xte[:, -1, :, -2] * y_std[None, :] + y_mean[None, :]

        m1 = np.isfinite(yt) & np.isfinite(yp_mean)
        m2 = np.isfinite(yt) & np.isfinite(yp_persist)
        recs.append(
            {
                "n_stations": N,
                "n_time": int(len(dates)),
                "finite_frac_mean": float(m1.mean()),
                "finite_frac_persist": float(m2.mean()),
                "mean_pred_mae": float(mae(yt[m1], yp_mean[m1])) if m1.sum() else None,
                "mean_pred_rmse": float(rmse(yt[m1], yp_mean[m1])) if m1.sum() else None,
                "persistence_mae": float(mae(yt[m2], yp_persist[m2])) if m2.sum() else None,
                "persistence_rmse": float(rmse(yt[m2], yp_persist[m2])) if m2.sum() else None,
            }
        )
        _ = station_ids
        _ = A

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"baselines": recs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote", str(out))


if __name__ == "__main__":
    main()

