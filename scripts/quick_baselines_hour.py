from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from aq.config import get_paths
from aq.utils import mae, rmse
from scripts.stage_b_train import StageBConfig, build_station_panel, make_windows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n_stations", type=int, default=20)
    p.add_argument("--max_time", type=int, default=2000)
    p.add_argument("--lookback", type=int, default=200)
    p.add_argument("--horizon", type=int, default=168)
    args = p.parse_args()

    paths = get_paths()
    cfg = StageBConfig(
        n_stations=int(args.n_stations),
        granularity="hour",
        max_time=int(args.max_time),
        lookback=int(args.lookback),
        horizon=int(args.horizon),
    )
    X, y, station_ids, dates, _, y_mean, y_std = build_station_panel(cfg, paths)
    Xw, yw = make_windows(X, y, cfg.lookback, cfg.horizon)  # yw: [B,h,N] scaled

    y_mean = y_mean.astype(np.float32)
    y_std = y_std.astype(np.float32)

    def unscale(a: np.ndarray) -> np.ndarray:
        return a * y_std[None, None, :] + y_mean[None, None, :]

    yt = unscale(yw)

    # baseline 1: persistence (repeat last observed y)
    base_last = Xw[:, -1, :, -2]  # [B,N] scaled
    yp_pers = np.repeat(base_last[:, None, :], cfg.horizon, axis=1)
    yp_pers_u = unscale(yp_pers)

    # baseline 2: daily seasonal naive (24h cycle)
    yp_day = np.empty_like(yp_pers)
    for k in range(cfg.horizon):
        src = cfg.lookback - 24 + k
        if 0 <= src < cfg.lookback:
            yp_day[:, k, :] = Xw[:, src, :, -2]
        else:
            yp_day[:, k, :] = base_last
    yp_day_u = unscale(yp_day)

    # baseline 3: weekly seasonal naive (168h cycle)
    yp_week = np.empty_like(yp_pers)
    for k in range(cfg.horizon):
        src = cfg.lookback - 168 + k
        if 0 <= src < cfg.lookback:
            yp_week[:, k, :] = Xw[:, src, :, -2]
        else:
            yp_week[:, k, :] = base_last
    yp_week_u = unscale(yp_week)

    def report(name: str, yp: np.ndarray) -> None:
        m = np.isfinite(yt) & np.isfinite(yp)
        if m.sum() == 0:
            print(name, "no-finite")
            return
        print(
            name,
            "MAE",
            float(mae(yt[m], yp[m])),
            "RMSE",
            float(rmse(yt[m], yp[m])),
            "finite_frac",
            float(m.mean()),
        )

    print("cfg", {"n_stations": cfg.n_stations, "max_time": cfg.max_time, "lookback": cfg.lookback, "horizon": cfg.horizon})
    print("panel", {"X": list(X.shape), "y": list(y.shape), "stations": len(station_ids), "dates": len(dates)})
    report("persistence", yp_pers_u)
    report("seasonal_24h", yp_day_u)
    report("seasonal_168h", yp_week_u)


if __name__ == "__main__":
    main()

