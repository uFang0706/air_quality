"""
论文/报告用：统一评估协议 + 可复现命令

默认：只计算测试集统计基线、打印两条训练命令、写入 summary JSON（不训练，几秒钟）。
训练：加 --run 依次跑 Stage B 与 Stage C（需 GPU/CUDA 与 .venv）:
  .venv\\Scripts\\python scripts/paper_protocol_run.py --run

说明:
  - 基线在与 stage_b_train / stage_c_graphprompt_train 相同的滑窗与 split（见协议字段 ``split``）下，
    仅在 **测试集** 上计算 persistence / seasonal-24h / seasonal-168h。
  - ``--run`` 时训练输出写入 ``results/stage_b/<协议id>/`` 与 ``results/stage_c_graphprompt/<协议id>/``（``--out_subdir``），避免覆盖其它实验。
  - 训练会生成 ``best_model.pt``；多模型单窗口对比图: ``scripts/plot_all_methods_forecast.py --artifact_subdir <协议id>``（参数与协议一致）。
  - 论文向扩展: ``scripts/paper_eval_suite.py``（参数量对照、分层指标、测试窗口 bootstrap）、
    ``scripts/paper_multiseed_run.py --run_train``（多 seed 汇总均值±std）、
    ``stage_b_train.py --hidden``（与 GraphPrompt 对齐参数量时把 ``paper_eval_suite`` 输出的 suggested_hidden 写入协议或命令行）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from aq.config import get_paths  # noqa: E402
from aq.utils import mae, rmse, seed_everything, time_split_index, time_split_index_for_windows  # noqa: E402
from scripts.stage_b_train import StageBConfig, build_station_panel, make_windows  # noqa: E402

# =============================================================================
# 固定协议（论文中只引用这一段；改实验只改这里）
# =============================================================================
PAPER_PROTOCOL_V1 = {
    "id": "v1_hour_h24_n50_t8000",
    "description": "station_hour, last 8000 timestamps, 50 stations, lookback 48h predict 24h ahead; split 0.7/0.1/0.2; seed 42.",
    "granularity": "hour",
    "n_stations": 50,
    "max_time": 8000,
    "lookback": 48,
    "horizon": 24,
    "train_ratio": 0.7,
    "val_ratio": 0.1,
    "seed": 42,
    # 与论文「按时间切分」一致：按时间轴 T 上预测落点切分，而非按滑窗条数比例
    "split": "time",
    # 可选等参对照：在 stage_b 中加入整数键 "hidden"（如 paper_eval_suite 的 suggest_match_stgcn_hidden），会传给 stage_b_train --hidden
    "stage_b": {"max_epochs": 30, "extra_args": []},
    "stage_c": {
        "max_epochs": 35,
        "d_model": 128,
        "nlayers_time": 3,
        "nhead": 8,
        # 与 Stage B 对齐：AdamW weight_decay 默认 0；常数 LR（避免余弦+强 L2 在强 persistence 基线下劣化）
        "extra_args": ["--no_cosine"],
    },
}


def _venv_python(root: Path) -> list[str]:
    venv = root / ".venv" / "Scripts" / "python.exe"
    return [str(venv)] if venv.exists() else [sys.executable]


def _build_stage_b_config(proto: dict) -> StageBConfig:
    return StageBConfig(
        n_stations=int(proto["n_stations"]),
        granularity=str(proto["granularity"]),
        max_time=int(proto["max_time"]),
        lookback=int(proto["lookback"]),
        horizon=int(proto["horizon"]),
        train_ratio=float(proto["train_ratio"]),
        val_ratio=float(proto["val_ratio"]),
        seed=int(proto["seed"]),
        split=str(proto.get("split", "windows")),
    )


def compute_test_baselines(cfg: StageBConfig) -> dict[str, object]:
    paths = get_paths()
    X, y, _ids, dates, _A, y_mean, y_std = build_station_panel(cfg, paths)
    Xw, yw = make_windows(X, y, cfg.lookback, cfg.horizon)
    if cfg.split == "time":
        sp = time_split_index_for_windows(len(dates), cfg.lookback, cfg.horizon, cfg.train_ratio, cfg.val_ratio)
    else:
        sp = time_split_index(len(Xw), train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
    X_te = Xw[sp.val_end :]
    y_te = yw[sp.val_end :]

    y_mean = y_mean.astype(np.float32)
    y_std = y_std.astype(np.float32)

    def unscale(a: np.ndarray) -> np.ndarray:
        return a * y_std[None, None, :] + y_mean[None, None, :]

    yt = unscale(y_te)
    base_last = X_te[:, -1, :, -2]

    out: dict[str, object] = {}
    yp_pers = np.repeat(base_last[:, None, :], cfg.horizon, axis=1)
    yp_pers_u = unscale(yp_pers)
    m = np.isfinite(yt) & np.isfinite(yp_pers_u)
    out["persistence"] = {
        "mae": float(mae(yt[m], yp_pers_u[m])),
        "rmse": float(rmse(yt[m], yp_pers_u[m])),
        "finite_frac": float(m.mean()),
    }

    yp_day = np.empty_like(yp_pers)
    for k in range(cfg.horizon):
        src = cfg.lookback - 24 + k
        if 0 <= src < cfg.lookback:
            yp_day[:, k, :] = X_te[:, src, :, -2]
        else:
            yp_day[:, k, :] = base_last
    yp_day_u = unscale(yp_day)
    m = np.isfinite(yt) & np.isfinite(yp_day_u)
    out["seasonal_24h"] = {
        "mae": float(mae(yt[m], yp_day_u[m])),
        "rmse": float(rmse(yt[m], yp_day_u[m])),
        "finite_frac": float(m.mean()),
    }

    yp_week = np.empty_like(yp_pers)
    for k in range(cfg.horizon):
        src = cfg.lookback - 168 + k
        if 0 <= src < cfg.lookback:
            yp_week[:, k, :] = X_te[:, src, :, -2]
        else:
            yp_week[:, k, :] = base_last
    yp_week_u = unscale(yp_week)
    m = np.isfinite(yt) & np.isfinite(yp_week_u)
    out["seasonal_168h"] = {
        "mae": float(mae(yt[m], yp_week_u[m])),
        "rmse": float(rmse(yt[m], yp_week_u[m])),
        "finite_frac": float(m.mean()),
        "note": "If lookback<168 many steps fall back to persistence (lookback=%d)" % cfg.lookback,
    }

    out["n_test_windows"] = int(len(X_te))
    return out


def build_commands(
    root: Path,
    proto: dict,
    *,
    seed: int | None = None,
    out_subdir: str | None = None,
) -> tuple[list[str], list[str]]:
    py = _venv_python(root)
    sb = proto["stage_b"]
    sc = proto["stage_c"]
    seed_v = int(seed if seed is not None else proto["seed"])
    common = [
        "--granularity",
        str(proto["granularity"]),
        "--max_time",
        str(proto["max_time"]),
        "--n_stations",
        str(proto["n_stations"]),
        "--lookback",
        str(proto["lookback"]),
        "--horizon",
        str(proto["horizon"]),
        "--seed",
        str(seed_v),
    ]
    sub = str(out_subdir if out_subdir is not None else proto["id"])
    split_arg = ["--split", str(proto.get("split", "windows"))]
    cmd_b = (
        py
        + [str(root / "scripts" / "stage_b_train.py")]
        + common
        + split_arg
        + ["--max_epochs", str(sb["max_epochs"]), "--out_subdir", sub]
        + (["--hidden", str(int(sb["hidden"]))] if "hidden" in sb else [])
        + list(sb.get("extra_args", []))
    )
    cmd_c = (
        py
        + [str(root / "scripts" / "stage_c_graphprompt_train.py")]
        + common
        + split_arg
        + [
            "--max_epochs",
            str(sc["max_epochs"]),
            "--d_model",
            str(sc["d_model"]),
            "--nlayers_time",
            str(sc["nlayers_time"]),
            "--nhead",
            str(sc["nhead"]),
            "--out_subdir",
            sub,
        ]
        + list(sc.get("extra_args", []))
    )
    return cmd_b, cmd_c


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--protocol", type=str, default="v1", choices=["v1"], help="目前仅 v1 (hour h24)")
    p.add_argument("--run", action="store_true", help="在输出基线后依次运行 Stage B 与 Stage C")
    args = p.parse_args()

    if args.protocol == "v1":
        proto = dict(PAPER_PROTOCOL_V1)
    else:
        raise SystemExit("unknown protocol")

    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "paper_protocol"
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(int(proto["seed"]))
    cfg = _build_stage_b_config(proto)

    # Avoid UnicodeEncodeError on Windows consoles without UTF-8
    print("=== PAPER_PROTOCOL (fixed for reproducibility) ===")
    print(json.dumps(proto, ensure_ascii=False, indent=2))

    print("\n=== TEST-SET statistical baselines (same split as B/C) ===")
    baselines = compute_test_baselines(cfg)
    print(json.dumps(baselines, ensure_ascii=False, indent=2))

    cmd_b, cmd_c = build_commands(root, proto)
    print("\n--- CMD 1: Stage B (STGCN+GRU, AMP on CUDA by default) ---")
    print(" ".join(cmd_b))
    print("\n--- CMD 2: Stage C (GraphPromptFormer) ---")
    print(" ".join(cmd_c))
    vpy = _venv_python(root)
    one_line = " ".join(vpy + [str(root / "scripts" / "paper_protocol_run.py"), "--run"])
    print("\n--- CMD 3: one-shot B then C (this script --run) ---")
    print(one_line)

    summary: dict[str, object] = {
        "protocol": proto,
        "baselines_test": baselines,
        "commands": {"stage_b": cmd_b, "stage_c": cmd_c, "paper_protocol_run": one_line.split()},
    }

    if args.run:
        print("\n>>> Running Stage B ...")
        r1 = subprocess.run(cmd_b, cwd=str(root))
        print(">>> Stage B returncode:", r1.returncode)
        print("\n>>> Running Stage C ...")
        r2 = subprocess.run(cmd_c, cwd=str(root))
        print(">>> Stage C returncode:", r2.returncode)

        sub = str(proto["id"])
        mb = root / "results" / "stage_b" / sub / "stage_b_metrics.json"
        mc = root / "results" / "stage_c_graphprompt" / sub / "stage_c_graphprompt_metrics.json"
        if mb.exists():
            summary["stage_b_file"] = json.loads(mb.read_text(encoding="utf-8"))
        if mc.exists():
            summary["stage_c_file"] = json.loads(mc.read_text(encoding="utf-8"))
        summary["returncodes"] = {"stage_b": r1.returncode, "stage_c": r2.returncode}

    out_path = out_dir / f"summary_{proto['id']}.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote: {out_path}")


if __name__ == "__main__":
    main()
