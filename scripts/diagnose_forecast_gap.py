"""
Offline diagnostics: persistence vs stage metrics, per-step baselines, scaling.
Run from repo root: .venv\\Scripts\\python diagnose_forecast_gap.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from stage_b_train import StageBConfig, build_station_panel, make_windows  # noqa: E402
from aq.utils import rmse, time_split_index  # noqa: E402
from aq.config import get_paths  # noqa: E402

# When results/stage_b/stage_b_metrics.json is overwritten by another run (e.g. day-level),
# fall back to frozen protocol copy for gap computation.
PAPER_SNAPSHOT = ROOT / "results" / "paper_protocol" / "summary_v1_hour_h24_n50_t8000.json"


def _cfg_matches_hour_h24(js_cfg: dict) -> bool:
    if not js_cfg:
        return False
    mx = js_cfg.get("max_time")
    return (
        js_cfg.get("granularity") == "hour"
        and int(js_cfg.get("horizon", -1)) == 24
        and int(js_cfg.get("n_stations", -1)) == 50
        and (mx is None or int(mx) == 8000)
    )


def _load_model_rmse_by_step_for_gap(name: str) -> tuple[list[float] | None, str]:
    """Returns (rmse_by_step list or None, provenance string). name is stage_b or stage_c_graphprompt."""
    is_b = name == "stage_b"
    default_path = ROOT / "results" / ("stage_b" if is_b else "stage_c_graphprompt") / (
        "stage_b_metrics.json" if is_b else "stage_c_graphprompt_metrics.json"
    )
    if default_path.is_file():
        js = json.loads(default_path.read_text(encoding="utf-8"))
        cfg_block = js.get("config", {})
        rs = js.get("metrics", {}).get("rmse_by_step") or []
        if rs and _cfg_matches_hour_h24(cfg_block):
            return [float(x) for x in rs], str(default_path.name)
    # Fallback: protocol snapshot (hour, h24, n50, t8000)
    if PAPER_SNAPSHOT.is_file():
        snap = json.loads(PAPER_SNAPSHOT.read_text(encoding="utf-8"))
        key = "stage_b_file" if is_b else "stage_c_file"
        block = snap.get(key, {})
        rs = block.get("metrics", {}).get("rmse_by_step") or []
        if rs:
            return [float(x) for x in rs], f"paper_protocol:{PAPER_SNAPSHOT.name}"
    return None, "missing"


def main() -> None:
    cfg = StageBConfig(
        n_stations=50,
        granularity="hour",
        max_time=8000,
        lookback=48,
        horizon=24,
        train_ratio=0.7,
        val_ratio=0.1,
        min_target_ratio_for_date=0.05,
        k_city=8,
        k_state=4,
        seed=42,
    )
    paths = get_paths()
    X, y_scaled, station_ids, dates, A_norm, y_mean, y_std = build_station_panel(cfg, paths)
    Xw, yw = make_windows(X, y_scaled, cfg.lookback, cfg.horizon)
    sp = time_split_index(len(Xw), train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
    Xte = Xw[sp.val_end :]
    yte = yw[sp.val_end :]

    # Unscaled targets on test
    yt = yte * y_std[None, None, :] + y_mean[None, None, :]
    base_scaled = Xte[:, -1, :, -2]
    base_rep = np.repeat(base_scaled[:, None, :], yte.shape[1], axis=1)
    y_persist = base_rep * y_std[None, None, :] + y_mean[None, None, :]

    m = np.isfinite(yt) & np.isfinite(y_persist)
    persist_mae = float(np.mean(np.abs(yt[m] - y_persist[m])))
    persist_rmse = float(rmse(yt[m], y_persist[m]))

    rmse_by_step_persist: list[float] = []
    for k in range(yte.shape[1]):
        mk = np.isfinite(yt[:, k, :]) & np.isfinite(y_persist[:, k, :])
        if mk.sum() == 0:
            rmse_by_step_persist.append(float("nan"))
        else:
            rmse_by_step_persist.append(float(rmse(yt[:, k, :][mk], y_persist[:, k, :][mk])))

    # Residual after persistence (what delta would need to fix), per step — physical units
    residual = yt - y_persist  # same shape as y
    m2 = np.isfinite(residual)
    abs_res = np.abs(residual[m2])

    out: dict = {
        "n_test_windows": int(len(Xte)),
        "finite_label_frac": float(m.sum() / (yte.size + 1e-12)),
        "y_mean_std_across_stations": float(np.mean(y_std)),
        "y_mean_mean_across_stations": float(np.mean(np.abs(y_mean))),
        "persistence_test_mae": persist_mae,
        "persistence_test_rmse": persist_rmse,
        "persistence_rmse_by_step": rmse_by_step_persist,
        "abs_residual_persistence_physical_mean": float(np.mean(abs_res)),
        "abs_residual_persistence_p95": float(np.percentile(abs_res, 95)),
        "notes": [
            "Compare persistence_rmse_by_step to stage_b/stage_c metrics rmse_by_step; if model > persistence at most k, delta is net harmful.",
            "Stage_C: weight_decay=0.01 vs Stage_B AdamW default weight_decay=0.",
            "Stage_C: CosineAnnealingLR; if sched warns, first LR step may be skipped (PyTorch 2.x).",
        ],
    }

    for name in ("stage_b", "stage_c_graphprompt"):
        rs, provenance = _load_model_rmse_by_step_for_gap(name)
        if rs is None or len(rs) != len(rmse_by_step_persist):
            out[f"{name}_gap_skipped"] = f"No matching rmse_by_step (len {len(rs or [])}); {provenance}"
            continue
        gaps = np.array(rs, dtype=float) - np.array(rmse_by_step_persist, dtype=float)
        out[f"{name}_rmse_step_mean_minus_persistence"] = float(np.mean(gaps))
        out[f"{name}_rmse_step_max_minus_persistence"] = float(np.max(gaps))
        out[f"{name}_rmse_step_min_minus_persistence"] = float(np.min(gaps))
        out[f"{name}_rmse_by_step_source"] = provenance

    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
