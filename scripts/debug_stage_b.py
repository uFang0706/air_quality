from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from aq.config import get_paths  # noqa: E402
from stage_b_train import StageBConfig, build_station_panel, make_windows  # noqa: E402
from aq.utils import time_split_index  # noqa: E402


def main() -> None:
    cfg = StageBConfig()
    paths = get_paths()
    X, y, station_ids, dates, A, y_mean, y_std = build_station_panel(cfg, paths)
    print("A_norm:", A.shape, "y_mean/y_std per-station:", y_mean.shape, y_std.shape)
    Xw, yw = make_windows(X, y, cfg.lookback, cfg.horizon)
    sp = time_split_index(len(Xw), train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
    yte = yw[sp.val_end :]
    yt = yte[:, 0, :]
    print("Xw:", Xw.shape, "yw:", yw.shape)
    print("test windows:", len(yt))
    print("finite y in test:", np.isfinite(yt).sum(), "/", yt.size)
    print("stations:", station_ids[:5], "...")


if __name__ == "__main__":
    main()

