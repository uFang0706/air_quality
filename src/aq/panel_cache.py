from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aq.config import Paths


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.is_file() else 0.0


def panel_cache_digest(paths: Paths, fingerprint: dict[str, Any]) -> str:
    """Stable short hash for cache filename."""
    csv_name = "station_day.csv" if fingerprint.get("granularity") == "day" else "station_hour.csv"
    csv_path = paths.datasets / csv_name
    st_path = paths.datasets / "stations.csv"
    key = {
        **fingerprint,
        "mtime_csv": _mtime(csv_path),
        "mtime_stations": _mtime(st_path),
    }
    blob = json.dumps(key, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:20]


def panel_cache_path(paths: Paths, digest: str) -> Path:
    d = paths.results / "cache" / "panels"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"panel_{digest}.npz"


def try_load_panel_npz(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[pd.Timestamp], np.ndarray, np.ndarray, np.ndarray] | None:
    if not path.is_file():
        return None
    z = np.load(path, allow_pickle=True)
    X = z["X"]
    y = z["y"]
    station_ids = z["station_ids"].tolist()
    dates_ns = z["dates"]
    dates = pd.to_datetime(dates_ns.astype(np.int64)).tolist()
    A = z["A_norm"]
    y_mean = z["y_mean"]
    y_std = z["y_std"]
    return X, y, station_ids, dates, A, y_mean, y_std


def save_panel_npz(
    path: Path,
    X: np.ndarray,
    y: np.ndarray,
    station_ids: list[str],
    dates: list[pd.Timestamp],
    A_norm: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dates_ns = np.asarray([pd.Timestamp(d).value for d in dates], dtype=np.int64)
    sid = np.array(station_ids, dtype=object)
    np.savez_compressed(
        path,
        X=X,
        y=y,
        station_ids=sid,
        dates=dates_ns,
        A_norm=A_norm,
        y_mean=y_mean,
        y_std=y_std,
    )
