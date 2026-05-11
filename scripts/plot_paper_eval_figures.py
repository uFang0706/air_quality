"""
从 paper_eval_suite 输出的 eval_*.json 生成补充图（bootstrap RMSE / MAE 对比）。

默认读取: results/paper_protocol/eval_v1_hour_h24_n50_t8000.json
输出:
  results/paper_protocol/figures/fig05_eval_bootstrap_rmse.png
  results/paper_protocol/figures/fig06_eval_bootstrap_mae.png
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


def _bootstrap_bar_figure(
    data: dict,
    *,
    metric_key: str,
    ylabel: str,
    title_suffix: str,
) -> tuple[plt.Figure, float]:
    bb = data["bootstrap_test_windows"]["stage_b"][metric_key]
    bc = data["bootstrap_test_windows"]["stage_c"][metric_key]
    nb = int(
        data.get("eval_meta", {}).get("bootstrap_n")
        or data["bootstrap_test_windows"]["stage_b"].get("n_bootstrap", 0)
    )

    names = ["阶段 B\n(STGCN+GRU)", "GraphPromptFormer"]
    means = [bb["mean"], bc["mean"]]
    low = [bb["p025"], bc["p025"]]
    high = [bb["p975"], bc["p975"]]
    err_low = [means[i] - low[i] for i in range(2)]
    err_high = [high[i] - means[i] for i in range(2)]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    x = np.arange(2)
    colors = ["#e67e22", "#27ae60"]
    bars = ax.bar(x, means, yerr=[err_low, err_high], color=colors, edgecolor="black", linewidth=0.6, capsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(
        f"{title_suffix}（n={nb}，2.5%–97.5%）\nartifact: {data.get('artifact_subdir', '')}",
        fontsize=11,
    )
    for i, rect in enumerate(bars):
        v = means[i]
        ax.text(rect.get_x() + rect.get_width() / 2, v + err_high[i] + 0.12 * max(means), f"{v:.2f}", ha="center", va="bottom", fontsize=10)
    ax.grid(axis="y", alpha=0.35)
    ymax = max(high) * 1.12
    ax.set_ylim(0, ymax)
    fig.tight_layout()
    return fig, ymax


def main() -> None:
    setup_matplotlib_chinese()
    p = argparse.ArgumentParser()
    p.add_argument(
        "--eval",
        type=Path,
        default=ROOT / "results" / "paper_protocol" / "eval_v1_hour_h24_n50_t8000.json",
    )
    p.add_argument(
        "--out-rmse",
        type=Path,
        default=ROOT / "results" / "paper_protocol" / "figures" / "fig05_eval_bootstrap_rmse.png",
    )
    p.add_argument(
        "--out-mae",
        type=Path,
        default=ROOT / "results" / "paper_protocol" / "figures" / "fig06_eval_bootstrap_mae.png",
    )
    p.add_argument("--no-mae", action="store_true", help="只画 RMSE 图")
    args = p.parse_args()

    data = json.loads(args.eval.read_text(encoding="utf-8"))
    args.out_rmse.parent.mkdir(parents=True, exist_ok=True)

    fig_r, _ = _bootstrap_bar_figure(
        data,
        metric_key="rmse",
        ylabel=r"测试集 RMSE ($\mu$g/m$^3$)",
        title_suffix="按测试窗口 bootstrap 的 RMSE",
    )
    fig_r.savefig(args.out_rmse, dpi=160, bbox_inches="tight")
    plt.close(fig_r)
    print("Wrote:", args.out_rmse)

    if not args.no_mae:
        fig_m, _ = _bootstrap_bar_figure(
            data,
            metric_key="mae",
            ylabel=r"测试集 MAE ($\mu$g/m$^3$)",
            title_suffix="按测试窗口 bootstrap 的 MAE",
        )
        fig_m.savefig(args.out_mae, dpi=160, bbox_inches="tight")
        plt.close(fig_m)
        print("Wrote:", args.out_mae)


if __name__ == "__main__":
    main()
