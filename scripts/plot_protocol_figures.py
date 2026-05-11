"""
从 paper_protocol summary JSON 生成对比图。
默认读取: results/paper_protocol/summary_v1_hour_h24_n50_t8000.json
输出目录: results/paper_protocol/figures/

中文显示：在 Windows 下自动注册 微软雅黑/黑体 等字体，并设置 matplotlib 参数。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aq.plotting import setup_matplotlib_chinese  # noqa: E402


def main() -> None:
    setup_matplotlib_chinese()

    p = argparse.ArgumentParser()
    p.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "results" / "paper_protocol" / "summary_v1_hour_h24_n50_t8000.json",
    )
    p.add_argument("--out", type=Path, default=ROOT / "results" / "paper_protocol" / "figures")
    args = p.parse_args()

    data = json.loads(args.summary.read_text(encoding="utf-8"))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    base = data["baselines_test"]
    sb_full = data.get("stage_b_file")
    sc_full = data.get("stage_c_file")
    if not isinstance(sb_full, dict) or not isinstance(sc_full, dict):
        raise SystemExit("summary 中缺少 stage_b_file / stage_c_file（请先 paper_protocol_run.py --run）")
    mb = sb_full["metrics"]
    mc = sc_full["metrics"]

    # 中文图例与类别名
    names = ["持久性\n(复制上一时刻)", "日周期\n(24h前同刻)", "阶段 B\n(STGCN+GRU)", "阶段 C\n(GraphPrompt)"]
    rmses = [
        base["persistence"]["rmse"],
        base["seasonal_24h"]["rmse"],
        mb["rmse"],
        mc["rmse"],
    ]
    colors = ["#7f7f7f", "#4a90d9", "#e67e22", "#27ae60"]

    # ---- 图1：RMSE ----
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    x = np.arange(len(names))
    bars = ax.bar(x, rmses, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel(r"测试集 RMSE ($\mu$g/m$^3$)", fontsize=12)
    ax.set_title(
        "PM2.5 多步预测（协议 v1：小时数据、50 站、回看 48h、预测 24h）",
        fontsize=12,
    )
    for b, v in zip(bars, rmses, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(rmses) * 1.15)
    ax.grid(axis="y", alpha=0.35)
    fig.tight_layout()
    p1 = out / "fig01_rmse_bar.png"
    fig.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- 图2：MAE ----
    maes = [
        base["persistence"]["mae"],
        base["seasonal_24h"]["mae"],
        mb["mae"],
        mc["mae"],
    ]
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    bars = ax.bar(x, maes, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel(r"测试集 MAE ($\mu$g/m$^3$)", fontsize=12)
    ax.set_title("同一协议下 — MAE 对比", fontsize=12)
    for b, v in zip(bars, maes, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(maes) * 1.15)
    ax.grid(axis="y", alpha=0.35)
    fig.tight_layout()
    p2 = out / "fig02_mae_bar.png"
    fig.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- 图3：按预测步的 RMSE ----
    sb = mb.get("rmse_by_step") or []
    sc = mc.get("rmse_by_step") or []
    sb_num = [float(x) for x in sb if x is not None and np.isfinite(x)]
    sc_num = [float(x) for x in sc if x is not None and np.isfinite(x)]
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    if sb_num:
        ax.plot(np.arange(1, len(sb_num) + 1), sb_num, marker="o", markersize=3, label="阶段 B（STGCN+GRU）", color="#e67e22")
    if sc_num:
        ax.plot(np.arange(1, len(sc_num) + 1), sc_num, marker="s", markersize=3, label="阶段 C（GraphPromptFormer）", color="#27ae60")
    ax.axhline(
        base["persistence"]["rmse"],
        color="#7f7f7f",
        linestyle="--",
        linewidth=1.2,
        label=f"持久性基线（整体 RMSE={base['persistence']['rmse']:.2f}）",
    )
    ax.axhline(
        base["seasonal_24h"]["rmse"],
        color="#4a90d9",
        linestyle=":",
        linewidth=1.2,
        label=f"日周期 24h 基线（整体 RMSE={base['seasonal_24h']['rmse']:.2f}）",
    )
    ax.set_xlabel(r"预测步长 $k$（未来第 $k$ 小时）", fontsize=12)
    ax.set_ylabel(r"RMSE ($\mu$g/m$^3$)", fontsize=12)
    ax.set_title("测试集：各预测步 RMSE 与简单基线（整体）参照", fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.35)
    fig.tight_layout()
    p3 = out / "fig03_rmse_by_step.png"
    fig.savefig(p3, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- 图4：相对 Seasonal-24h 的 RMSE 差值 ----
    best_bl = base["seasonal_24h"]["rmse"]
    gaps = [r - best_bl for r in rmses]
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    bar_c = ["#7f7f7f", "#4a90d9", "#e67e22", "#27ae60"]
    bars = ax.bar(x, gaps, color=bar_c, edgecolor="black", linewidth=0.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel(
        f"RMSE − 日周期24h 基线（基线 RMSE={best_bl:.2f}）",
        fontsize=11,
    )
    ax.set_title("相对最强简单基线（日周期 24h）的 RMSE 超出量", fontsize=12)
    for b, v in zip(bars, gaps, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + (0.15 if v >= 0 else -0.35),
            f"{v:+.2f}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=9,
        )
    ax.grid(axis="y", alpha=0.35)
    fig.tight_layout()
    p4 = out / "fig04_rmse_gap_vs_seasonal24h.png"
    fig.savefig(p4, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("Wrote:")
    for pt in (p1, p2, p3, p4):
        print(" ", pt)


if __name__ == "__main__":
    main()
