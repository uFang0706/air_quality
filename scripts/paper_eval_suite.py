"""
论文向评估套件：受控参数量对比、分层 RMSE/MAE/MedAE/|误差|分位数、测试窗口 bootstrap。

用法（在协议已训练、权重在 ``results/stage_*/<artifact_subdir>/`` 下时）::

  .venv\\Scripts\\python scripts/paper_eval_suite.py --artifact_subdir v1_hour_h24_n50_t8000

默认写出 ``results/paper_protocol/eval_<artifact_subdir>.json``；另可 ``--out`` 指定路径。

依赖：``results/stage_b/<subdir>/stage_b_metrics.json``、``best_model.pt`` 与 ``stage_c_graphprompt/<subdir>/`` 下同名文件均存在。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from aq.config import get_paths  # noqa: E402
from aq.panel_cache import panel_cache_digest, panel_cache_path, try_load_panel_npz  # noqa: E402
from aq.stratified_regression import (  # noqa: E402
    bootstrap_window_rmse_mae,
    calendar_strata_indices,
    miss_exposure_bucket,
    overall_metrics,
    per_group_metrics,
    per_hour_metrics,
    per_miss_bucket_metrics,
    per_station_metrics,
    per_weekday_metrics,
    summarize_stratified_block,
)
from aq.utils import time_split_index, time_split_index_for_windows  # noqa: E402
from paper_param_utils import (  # noqa: E402
    count_trainable_parameters,
    graphprompt_from_scripts,
    stgcn_gru_from_scripts,
    suggest_stgcn_hidden_for_param_budget,
)
from stage_b_train import StageBConfig, build_station_panel, make_windows  # noqa: E402
from stage_c_graphprompt_train import StageCGraphPromptConfig  # noqa: E402


def _cfg_stage_b(d: dict[str, Any]) -> StageBConfig:
    names = {f.name for f in fields(StageBConfig)}
    kw = {k: v for k, v in d.items() if k in names}
    return StageBConfig(**kw)


def _cfg_graphprompt(d: dict[str, Any]) -> StageCGraphPromptConfig:
    names = {f.name for f in fields(StageCGraphPromptConfig)}
    kw = {k: v for k, v in d.items() if k in names}
    return StageCGraphPromptConfig(**kw)


def _load_station_city_state(paths, station_ids: list[str]) -> tuple[list[str], list[str]]:
    st = pd.read_csv(paths.datasets / "stations.csv")
    m = st.set_index("StationId")
    cities: list[str] = []
    states: list[str] = []
    for sid in station_ids:
        key = int(sid) if str(sid).isdigit() else sid
        if key not in m.index:
            cities.append("")
            states.append("")
            continue
        row = m.loc[key]
        cities.append(str(row.get("City", "") or ""))
        states.append(str(row.get("State", "") or ""))
    return cities, states


@torch.no_grad()
def _predict_batches(model: torch.nn.Module, X: np.ndarray, A: np.ndarray, device: str, bs: int) -> np.ndarray:
    """两阶段模型均为 forward(xb, A_t)，批推理。"""
    model.eval()
    outs: list[np.ndarray] = []
    A_t = torch.tensor(A, dtype=torch.float32, device=device)
    for s in range(0, len(X), bs):
        xb = torch.tensor(X[s : s + bs], dtype=torch.float32, device=device)
        outs.append(model(xb, A_t).detach().cpu().numpy())
    return np.concatenate(outs, axis=0)


def _torch_load(path: Path, device: str) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=True)  # type: ignore[call-arg]
    except TypeError:
        return torch.load(path, map_location=device)


def _rank_worst_stations(per_station: dict[str, dict[str, Any]], top: int = 12) -> list[dict[str, Any]]:
    rows: list[tuple[str, float, float]] = []
    for k, v in per_station.items():
        if v.get("rmse") is not None and (v.get("n") or 0) > 0:
            rows.append((k, float(v["rmse"]), float(v["n"])))
    rows.sort(key=lambda x: -x[1])
    return [{"stratum": a, "rmse": b, "n": c} for a, b, c in rows[:top]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifact_subdir", type=str, required=True, help="results/stage_*/<此子目录>/ 下的 metrics 与权重")
    p.add_argument("--out", type=Path, default=None, help="输出 JSON（默认 results/paper_protocol/eval_<subdir>.json）")
    p.add_argument("--bootstrap_n", type=int, default=2000)
    p.add_argument("--bootstrap_seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--skip_stratified", action="store_true", help="只做参数量与 bootstrap（调试用）")
    p.add_argument(
        "--predict-batch-size",
        type=int,
        default=256,
        help="测试集前向 batch 大小（显存不足时调小）",
    )
    args = p.parse_args()

    paths = get_paths()
    sub = args.artifact_subdir.strip()
    b_dir = paths.results / "stage_b" / sub
    c_dir = paths.results / "stage_c_graphprompt" / sub
    mb_path = b_dir / "stage_b_metrics.json"
    mc_path = c_dir / "stage_c_graphprompt_metrics.json"
    if not mb_path.is_file() or not mc_path.is_file():
        raise SystemExit(f"缺少 metrics: {mb_path} 或 {mc_path}")

    jb = json.loads(mb_path.read_text(encoding="utf-8"))
    jc = json.loads(mc_path.read_text(encoding="utf-8"))
    cfg_b = _cfg_stage_b(jb["config"])
    cfg_c = _cfg_graphprompt(jc["config"])
    if cfg_b.n_stations != cfg_c.n_stations or cfg_b.horizon != cfg_c.horizon:
        raise SystemExit(
            f"stage_b 与 graphprompt 配置不一致: n_stations {cfg_b.n_stations}!={cfg_c.n_stations} "
            f"或 horizon {cfg_b.horizon}!={cfg_c.horizon}"
        )

    fp = {
        "granularity": cfg_b.granularity,
        "n_stations": cfg_b.n_stations,
        "max_time": cfg_b.max_time,
        "lookback": cfg_b.lookback,
        "horizon": cfg_b.horizon,
        "target": cfg_b.target,
        "min_target_ratio_for_date": cfg_b.min_target_ratio_for_date,
        "k_city": cfg_b.k_city,
        "k_state": cfg_b.k_state,
    }
    digest = panel_cache_digest(paths, fp)
    cpath = panel_cache_path(paths, digest)
    panel = try_load_panel_npz(cpath)
    if panel is None:
        panel = build_station_panel(cfg_b, paths)
    X, y_scaled, station_ids, dates, A_norm, y_mean, y_std = panel

    Xw, yw = make_windows(X, y_scaled, cfg_b.lookback, cfg_b.horizon)
    if cfg_b.split == "time":
        sp = time_split_index_for_windows(len(dates), cfg_b.lookback, cfg_b.horizon, cfg_b.train_ratio, cfg_b.val_ratio)
    else:
        sp = time_split_index(len(Xw), train_ratio=cfg_b.train_ratio, val_ratio=cfg_b.val_ratio)
    X_te = Xw[sp.val_end :]
    y_te = yw[sp.val_end :]

    device = args.device
    n_features = X.shape[-1]
    n_nodes = cfg_b.n_stations

    c_model = graphprompt_from_scripts(
        n_features,
        n_nodes,
        d_model=cfg_c.d_model,
        horizon=cfg_c.horizon,
        nhead=cfg_c.nhead,
        nlayers_time=cfg_c.nlayers_time,
        prompt_len=cfg_c.prompt_len,
        dropout=cfg_c.dropout,
        graph_emb_dim=cfg_c.graph_emb_dim,
        graph_topk=cfg_c.graph_topk,
        alpha_weak=cfg_c.alpha_weak,
        prop_steps=cfg_c.prop_steps,
    )
    b_model = stgcn_gru_from_scripts(n_features, cfg_b.hidden, cfg_b.horizon)
    c_model.load_state_dict(_torch_load(c_dir / "best_model.pt", device), strict=True)
    b_model.load_state_dict(_torch_load(b_dir / "best_model.pt", device), strict=True)
    c_model.to(device).eval()
    b_model.to(device).eval()

    budget = {
        "stage_b_hidden": int(cfg_b.hidden),
        "stage_b_params": count_trainable_parameters(b_model),
        "stage_c_params": count_trainable_parameters(c_model),
        "param_ratio_b_over_c": float(count_trainable_parameters(b_model)) / max(1, count_trainable_parameters(c_model)),
        "suggest_match_stgcn_hidden": suggest_stgcn_hidden_for_param_budget(
            n_features, n_nodes, cfg_b.horizon, c_model, h_min=8, h_max=2048
        ),
    }

    pbs = max(1, int(args.predict_batch_size))
    yp_b = _predict_batches(b_model, X_te, A_norm, device, pbs)
    yp_c = _predict_batches(c_model, X_te, A_norm, device, pbs)
    yt_s = y_te.astype(np.float64)
    y_mean64 = y_mean.astype(np.float64)
    y_std64 = y_std.astype(np.float64)
    yt = yt_s * y_std64[None, None, :] + y_mean64[None, None, :]
    yb = yp_b.astype(np.float64) * y_std64[None, None, :] + y_mean64[None, None, :]
    yc = yp_c.astype(np.float64) * y_std64[None, None, :] + y_mean64[None, None, :]
    mask_b = np.isfinite(yt) & np.isfinite(yb)
    mask_c = np.isfinite(yt) & np.isfinite(yc)

    overall_b = overall_metrics(yt, yb, mask_b)
    overall_c = overall_metrics(yt, yc, mask_c)
    boot_b = bootstrap_window_rmse_mae(yt, yb, mask_b, n_bootstrap=args.bootstrap_n, seed=args.bootstrap_seed)
    boot_c = bootstrap_window_rmse_mae(yt, yc, mask_c, n_bootstrap=args.bootstrap_n, seed=args.bootstrap_seed + 1)

    out: dict[str, Any] = {
        "artifact_subdir": sub,
        "eval_meta": {
            "bootstrap_n": int(args.bootstrap_n),
            "bootstrap_seed": int(args.bootstrap_seed),
            "skip_stratified": bool(args.skip_stratified),
            "device": device,
            "predict_batch_size": int(args.predict_batch_size),
        },
        "n_test_windows": int(X_te.shape[0]),
        "controlled_budget": budget,
        "overall": {"stage_b": overall_b, "stage_c": overall_c},
        "bootstrap_test_windows": {"stage_b": boot_b, "stage_c": boot_c},
    }

    if not args.skip_stratified:
        cities, states = _load_station_city_state(paths, station_ids)
        hod, dow = calendar_strata_indices(dates, cfg_b.lookback, sp.val_end, X_te.shape[0], cfg_b.horizon, cfg_b.n_stations)
        miss_b = miss_exposure_bucket(X_te, np.isfinite(y_te), n_buckets=4)

        def strat_block(model_name: str, yp: np.ndarray) -> dict[str, Any]:
            m = np.isfinite(yt) & np.isfinite(yp)
            ps = per_station_metrics(yt, yp, m)
            by_city = per_group_metrics(yt, yp, cities, mask=m, name="city")
            by_state = per_group_metrics(yt, yp, states, mask=m, name="state")
            by_hour = per_hour_metrics(yt, yp, hod, m)
            by_wd = per_weekday_metrics(yt, yp, dow, m)
            by_miss = per_miss_bucket_metrics(yt, yp, miss_b, m)
            return {
                "model": model_name,
                "worst_stations": _rank_worst_stations(ps, top=12),
                "by_city": summarize_stratified_block("city", by_city, top_k=10),
                "by_state": summarize_stratified_block("state", by_state, top_k=10),
                "by_hour": summarize_stratified_block("hour", by_hour, top_k=8),
                "by_weekday": summarize_stratified_block("weekday", by_wd, top_k=8),
                "by_miss_exposure_quartile": summarize_stratified_block("miss", by_miss, top_k=8),
            }

        out["stratified"] = {"stage_b": strat_block("STGCN+GRU", yb), "stage_c": strat_block("GraphPromptFormer", yc)}

    out_path = args.out or (paths.results / "paper_protocol" / f"eval_{sub}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote:", out_path)


if __name__ == "__main__":
    main()
