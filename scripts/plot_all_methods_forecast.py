"""
在「同一测试窗口、同一站点」上，把基线与各阶段模型的多步预测画在一张图上。

依赖：各阶段训练结束后会写入 ``results/stage_*/best_model.pt``（与 ``stage_*_metrics.json`` 中 config 一致）。
请先使用与绘图相同的 ``StageBConfig`` 参数完成训练，否则将跳过不匹配的权重。

示例（与论文协议 v1 一致，权重在子目录 ``v1_hour_h24_n50_t8000``）::

  .venv\\Scripts\\python scripts/plot_all_methods_forecast.py \\
    --granularity hour --n_stations 50 --max_time 8000 --lookback 48 --horizon 24 --seed 42 \\
    --split time --artifact_subdir v1_hour_h24_n50_t8000 \\
    --window 0 --station 0 \\
    --out results/paper_protocol/figures/fig_methods_one_window.png
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from aq.config import get_paths  # noqa: E402
from aq.plotting import setup_matplotlib_chinese  # noqa: E402
from aq.utils import ensure_dir, seed_everything, time_split_index, time_split_index_for_windows  # noqa: E402
from stage_b_train import (  # noqa: E402
    STGCN_GRU,
    StageBConfig,
    build_station_panel,
    make_windows,
)
from stage_c_graphprompt_train import GraphPromptFormer, StageCGraphPromptConfig  # noqa: E402
from stage_c_plus_train import (  # noqa: E402
    PromptMemoryAirFormer,
    StageCPlusConfig,
    _add_missingness_feature,
)
from stage_c_train import AirFormerLite, StageCConfig  # noqa: E402


def _dataclass_from_dict(cls: type, d: dict[str, Any]) -> Any:
    names = {f.name for f in fields(cls)}
    kwargs = {k: v for k, v in d.items() if k in names}
    return cls(**kwargs)


def _bcfg_compatible(mconf: dict[str, Any], bcfg: StageBConfig) -> bool:
    keys = ("n_stations", "granularity", "max_time", "lookback", "horizon", "train_ratio", "val_ratio", "seed", "split")
    for k in keys:
        if k not in mconf:
            continue
        if mconf[k] != getattr(bcfg, k):
            return False
    return True


def _stage_artifact_dir(results: Path, stage: str, artifact_subdir: str) -> Path:
    base = results / stage
    return base / artifact_subdir if artifact_subdir else base


def _load_metrics(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _torch_load_state(path: Path, device: str) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=True)  # type: ignore[call-arg]
    except TypeError:
        return torch.load(path, map_location=device)


def _unscale_series(
    y_scaled_2d: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    station: int,
) -> np.ndarray:
    """y_scaled: [H, N] -> [H] at station."""
    ym = y_mean[station] if isinstance(y_mean, np.ndarray) else y_mean
    ys = y_std[station] if isinstance(y_std, np.ndarray) else y_std
    return y_scaled_2d[:, station] * ys + ym


def baseline_persistence(Xw: np.ndarray, horizon: int, lookback: int) -> np.ndarray:
    """[H, N] scaled."""
    base_last = Xw[-1, :, -2]
    return np.tile(base_last[None, :], (horizon, 1))


def baseline_seasonal_24h(Xw: np.ndarray, horizon: int, lookback: int) -> np.ndarray:
    base_last = Xw[-1, :, -2]
    yp = np.empty((horizon, Xw.shape[1]), dtype=np.float32)
    for k in range(horizon):
        src = lookback - 24 + k
        yp[k, :] = Xw[src, :, -2] if 0 <= src < lookback else base_last
    return yp


def baseline_seasonal_168h(Xw: np.ndarray, horizon: int, lookback: int) -> np.ndarray:
    base_last = Xw[-1, :, -2]
    yp = np.empty((horizon, Xw.shape[1]), dtype=np.float32)
    for k in range(horizon):
        src = lookback - 168 + k
        yp[k, :] = Xw[src, :, -2] if 0 <= src < lookback else base_last
    return yp


def main() -> None:
    p = argparse.ArgumentParser(description="多模型单窗口预测对比曲线")
    p.add_argument("--n_stations", type=int, default=50)
    p.add_argument("--granularity", type=str, default="hour", choices=["day", "hour"])
    p.add_argument("--max_time", type=int, default=8000)
    p.add_argument("--lookback", type=int, default=48)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--train_ratio", type=float, default=0.7)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", type=str, default="windows", choices=["windows", "time"])
    p.add_argument(
        "--artifact_subdir",
        type=str,
        default="",
        help="metrics/best_model 所在子目录，如论文协议 id：v1_hour_h24_n50_t8000；空表示 results/<stage>/ 根目录",
    )
    p.add_argument("--window", type=int, default=0, help="测试集内窗口下标")
    p.add_argument("--station", type=int, default=0, help="站点下标 0..N-1")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "paper_protocol" / "figures" / "fig_methods_one_window.png",
    )
    args = p.parse_args()

    bcfg = StageBConfig(
        n_stations=args.n_stations,
        granularity=args.granularity,
        max_time=args.max_time,
        lookback=args.lookback,
        horizon=args.horizon,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        split=args.split,
    )
    seed_everything(bcfg.seed)
    setup_matplotlib_chinese()

    paths = get_paths()
    results = paths.results
    sub = (args.artifact_subdir or "").strip()

    X, y_scaled, station_ids, dates, A_norm, y_mean, y_std = build_station_panel(bcfg, paths)
    y_mean = y_mean.astype(np.float32)
    y_std = y_std.astype(np.float32)

    Xw, yw = make_windows(X, y_scaled, bcfg.lookback, bcfg.horizon)
    if bcfg.split == "time":
        sp = time_split_index_for_windows(len(dates), bcfg.lookback, bcfg.horizon, bcfg.train_ratio, bcfg.val_ratio)
    else:
        sp = time_split_index(len(Xw), train_ratio=bcfg.train_ratio, val_ratio=bcfg.val_ratio)
    X_te, y_te = Xw[sp.val_end :], yw[sp.val_end :]

    wi, s = int(args.window), int(args.station)
    if wi < 0 or wi >= len(X_te):
        raise SystemExit(f"window 越界: 0 <= window < {len(X_te)}")
    if s < 0 or s >= bcfg.n_stations:
        raise SystemExit(f"station 越界: 0 <= station < {bcfg.n_stations}")

    Xw_one = X_te[wi]
    yt = _unscale_series(y_te[wi], y_mean, y_std, s)

    H = bcfg.horizon
    xs = np.arange(1, H + 1)

    series_list: list[tuple[str, np.ndarray, str]] = []

    def add_unscaled(name: str, yp_scaled: np.ndarray, color: str) -> None:
        ym = y_mean[s] if isinstance(y_mean, np.ndarray) else y_mean
        ys = y_std[s] if isinstance(y_std, np.ndarray) else y_std
        y_u = yp_scaled[:, s] * ys + ym
        series_list.append((name, y_u, color))

    # 真实值
    series_list.append(("真实值", yt, "#000000"))

    add_unscaled("持久性（上一时刻）", baseline_persistence(Xw_one, H, bcfg.lookback), "#7f7f7f")
    add_unscaled("日周期（24h 前同刻）", baseline_seasonal_24h(Xw_one, H, bcfg.lookback), "#4a90d9")
    add_unscaled("周周期（168h，回看不足则退化为持久性）", baseline_seasonal_168h(Xw_one, H, bcfg.lookback), "#9467bd")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    A_t = torch.tensor(A_norm, dtype=torch.float32, device=device)

    def try_load_stage_b() -> None:
        d = _stage_artifact_dir(results, "stage_b", sub)
        mpath = d / "stage_b_metrics.json"
        wpath = d / "best_model.pt"
        data = _load_metrics(mpath)
        if data is None or not wpath.is_file():
            return
        mconf = data.get("config") or {}
        if not _bcfg_compatible(mconf, bcfg):
            return
        nf = X.shape[-1]
        model = STGCN_GRU(n_features=nf, hidden=int(mconf.get("hidden", 64)), horizon=bcfg.horizon).to(device)
        model.load_state_dict(_torch_load_state(wpath, device))
        model.eval()
        with torch.no_grad():
            xb = torch.tensor(X_te[wi : wi + 1], dtype=torch.float32, device=device)
            out = model(xb, A_t).cpu().numpy()[0]
        add_unscaled("阶段 B（STGCN+GRU）", out, "#e67e22")

    def try_load_graphprompt() -> None:
        d = _stage_artifact_dir(results, "stage_c_graphprompt", sub)
        mpath = d / "stage_c_graphprompt_metrics.json"
        wpath = d / "best_model.pt"
        data = _load_metrics(mpath)
        if data is None or not wpath.is_file():
            return
        mconf = data.get("config") or {}
        if not _bcfg_compatible(mconf, bcfg):
            return
        try:
            gcfg = _dataclass_from_dict(StageCGraphPromptConfig, mconf)
        except Exception:
            return
        model = GraphPromptFormer(
            n_features=X.shape[-1],
            n_nodes=bcfg.n_stations,
            d_model=gcfg.d_model,
            horizon=bcfg.horizon,
            nhead=gcfg.nhead,
            nlayers_time=gcfg.nlayers_time,
            prompt_len=gcfg.prompt_len,
            dropout=gcfg.dropout,
            graph_emb_dim=gcfg.graph_emb_dim,
            graph_topk=gcfg.graph_topk,
            alpha_weak=gcfg.alpha_weak,
            prop_steps=gcfg.prop_steps,
        ).to(device)
        model.load_state_dict(_torch_load_state(wpath, device))
        model.eval()
        with torch.no_grad():
            xb = torch.tensor(X_te[wi : wi + 1], dtype=torch.float32, device=device)
            out = model(xb, A_t).cpu().numpy()[0]
        add_unscaled("阶段 C（GraphPromptFormer）", out, "#27ae60")

    def try_load_stage_c() -> None:
        d = _stage_artifact_dir(results, "stage_c", sub)
        mpath = d / "stage_c_metrics.json"
        wpath = d / "best_model.pt"
        data = _load_metrics(mpath)
        if data is None or not wpath.is_file():
            return
        mconf = data.get("config") or {}
        if not _bcfg_compatible(mconf, bcfg):
            return
        try:
            cc = _dataclass_from_dict(StageCConfig, mconf)
        except Exception:
            return
        model = AirFormerLite(
            n_features=X.shape[-1],
            n_nodes=bcfg.n_stations,
            d_model=cc.d_model,
            horizon=bcfg.horizon,
            nhead=cc.nhead,
            nlayers=cc.nlayers,
        ).to(device)
        model.load_state_dict(_torch_load_state(wpath, device))
        model.eval()
        with torch.no_grad():
            xb = torch.tensor(X_te[wi : wi + 1], dtype=torch.float32, device=device)
            out = model(xb).cpu().numpy()[0]
        add_unscaled("阶段 C（AirFormerLite）", out, "#17becf")

    def try_load_c_plus() -> None:
        d = _stage_artifact_dir(results, "stage_c_plus", sub)
        mpath = d / "stage_c_plus_metrics.json"
        wpath = d / "best_model.pt"
        data = _load_metrics(mpath)
        if data is None or not wpath.is_file():
            return
        mconf = data.get("config") or {}
        if not _bcfg_compatible(mconf, bcfg):
            return
        try:
            pc = _dataclass_from_dict(StageCPlusConfig, mconf)
        except Exception:
            return
        X2 = _add_missingness_feature(X)
        Xw2, _yw2 = make_windows(X2, y_scaled, bcfg.lookback, bcfg.horizon)
        X_te2 = Xw2[sp.val_end :]
        model = PromptMemoryAirFormer(
            n_features=X2.shape[-1],
            n_nodes=bcfg.n_stations,
            d_model=pc.d_model,
            horizon=bcfg.horizon,
            nhead=pc.nhead,
            nlayers_time=pc.nlayers_time,
            nlayers_space=pc.nlayers_space,
            prompt_len=pc.prompt_len,
            mem_tokens=pc.mem_tokens,
            dropout=pc.dropout,
        ).to(device)
        model.load_state_dict(_torch_load_state(wpath, device))
        model.eval()
        with torch.no_grad():
            xb = torch.tensor(X_te2[wi : wi + 1], dtype=torch.float32, device=device)
            out = model(xb).cpu().numpy()[0]
        add_unscaled("阶段 C+（Prompt+Memory）", out, "#bcbd22")

    try_load_stage_b()
    try_load_graphprompt()
    try_load_stage_c()
    try_load_c_plus()

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, yv, color in series_list:
        ax.plot(xs, yv, label=name, color=color, linewidth=2 if name == "真实值" else 1.4, alpha=0.95)

    ax.set_xlabel(r"预测步长 $k$（未来第 $k$ 步）")
    ax.set_ylabel(r"PM2.5（µg/m$^3$）")
    sid = station_ids[s] if s < len(station_ids) else str(s)
    ax.set_title(
        f"测试集窗口 #{wi}，站点 {sid}（下标 {s}）\n"
        f"数据配置：{bcfg.granularity}，N={bcfg.n_stations}，回看 {bcfg.lookback}h，预测 {bcfg.horizon} 步",
        fontsize=11,
    )
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.35)
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 同步到 docs / latex 资源目录（若存在）
    for dest in (paths.docs_assets, paths.latex_picture):
        ensure_dir(dest)
        (dest / args.out.name).write_bytes(args.out.read_bytes())

    print("Wrote:", args.out)
    print("n_series (including truth):", len(series_list))


if __name__ == "__main__":
    main()
