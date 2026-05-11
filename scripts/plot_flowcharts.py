"""
生成论文用流程图（PNG）：
- 方法主线（A→B→C→C+→GraphPrompt）
- 论文协议 paper_protocol_run.py（基线→训练→summary→作图/评估）
- 评估套件 paper_eval_suite.py（参数量→分层→bootstrap）
- 多 seed paper_multiseed_run.py（重复训练→汇总 mean±std）

输出目录：results/paper_protocol/figures/
同时同步到：docs/assets/ 与 LaTEX/picture/（若目录存在）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aq.config import get_paths  # noqa: E402
from aq.plotting import setup_matplotlib_chinese  # noqa: E402
from aq.utils import ensure_dir  # noqa: E402


def _box(ax, x: float, y: float, w: float, h: float, text: str, *, fc: str, ec: str = "#333333", fs: int = 10) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.0,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def _arrow(ax, x0: float, y0: float, x1: float, y1: float, *, color: str = "#333333") -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="->", lw=1.2, color=color, shrinkA=0, shrinkB=0),
    )


def fig_method_pipeline(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, 0.02, 0.62, 0.17, 0.26, "阶段 A\n单城序列\nLSTM / Transformer", fc="#d9e8ff")
    _box(ax, 0.22, 0.62, 0.17, 0.26, "阶段 B\n多站面板\nGCN + GRU\n弱图", fc="#ffe6cc")
    _box(ax, 0.42, 0.62, 0.17, 0.26, "阶段 C\nAirFormerLite\n时间 Transformer\n空间注意力", fc="#e6f7e6")
    _box(ax, 0.62, 0.62, 0.17, 0.26, "阶段 C+\nPrompt + Memory\n缺失显式特征", fc="#f3e6ff")
    _box(ax, 0.82, 0.62, 0.16, 0.26, "GraphPromptFormer\nTransformer(时间)+\n弱图⊕自适应图(空间)\n多阶传播+残差", fc="#fff2cc", fs=9)

    for x in (0.19, 0.39, 0.59, 0.79):
        _arrow(ax, x, 0.75, x + 0.03, 0.75)

    _box(
        ax,
        0.05,
        0.12,
        0.90,
        0.36,
        "统一训练与评估原则：按时间切分（split=time/windows）｜按站标准化｜掩码损失（NaN 标签不回传）｜统计基线（持久性/日/周周期）｜可复现实验协议（paper_protocol）",
        fc="#f7f7f7",
        fs=10,
    )

    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_protocol_flow(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, 0.03, 0.70, 0.28, 0.20, "paper_protocol_run.py\n固定协议 PAPER_PROTOCOL_V1\n(granularity, N, T, lookback, horizon, split, seed)", fc="#d9e8ff")
    _box(ax, 0.36, 0.70, 0.28, 0.20, "计算测试集统计基线\npersistence / seasonal-24h / seasonal-168h", fc="#f7f7f7")
    _box(ax, 0.69, 0.70, 0.28, 0.20, "--run：训练\nstage_b_train.py\nstage_c_graphprompt_train.py\n(out_subdir=协议id)", fc="#ffe6cc")

    _box(ax, 0.03, 0.40, 0.28, 0.20, "写 summary JSON\nresults/paper_protocol/\nsummary_<id>.json", fc="#e6f7e6")
    _box(ax, 0.36, 0.40, 0.28, 0.20, "plot_protocol_figures.py\nfig01–fig04\n(results/paper_protocol/figures/)", fc="#e6f7e6")
    _box(ax, 0.69, 0.40, 0.28, 0.20, "paper_eval_suite.py\n参数量+分层+bootstrap\neval_<artifact>.json\nfig05–fig06", fc="#f3e6ff")

    _arrow(ax, 0.31, 0.80, 0.36, 0.80)
    _arrow(ax, 0.64, 0.80, 0.69, 0.80)
    _arrow(ax, 0.17, 0.70, 0.17, 0.60)
    _arrow(ax, 0.50, 0.70, 0.50, 0.60)
    _arrow(ax, 0.83, 0.70, 0.83, 0.60)
    _arrow(ax, 0.31, 0.50, 0.36, 0.50)
    _arrow(ax, 0.64, 0.50, 0.69, 0.50)

    _box(
        ax,
        0.03,
        0.08,
        0.94,
        0.22,
        "产物路径约定：results/stage_b/<artifact>/ 与 results/stage_c_graphprompt/<artifact>/ 保存 best_model.pt 与 *_metrics.json；避免覆盖，方便论文复现与追溯。",
        fc="#f7f7f7",
        fs=10,
    )

    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_eval_suite(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, 0.03, 0.72, 0.30, 0.20, "输入：artifact_subdir\n加载 best_model.pt\n重建同协议测试集窗口", fc="#d9e8ff")
    _box(ax, 0.36, 0.72, 0.30, 0.20, "受控对比（参数量）\ncount_trainable_parameters\n建议 hidden 对齐（Stage B）", fc="#ffe6cc")
    _box(ax, 0.69, 0.72, 0.28, 0.20, "整体误差与稳健统计\nRMSE/MAE\nmedian_ae, q90/q95", fc="#e6f7e6")

    _box(ax, 0.03, 0.40, 0.30, 0.20, "分层指标（stratified）\n站点/城市/州\n小时/工作日\n缺失暴露四分位", fc="#f3e6ff")
    _box(ax, 0.36, 0.40, 0.30, 0.20, "bootstrap（测试窗口）\n对窗口索引重抽样\n输出 p025–p975 区间", fc="#f3e6ff")
    _box(ax, 0.69, 0.40, 0.28, 0.20, "输出 eval_<artifact>.json\nplot_paper_eval_figures.py\nfig05/fig06", fc="#e6f7e6")

    _arrow(ax, 0.33, 0.82, 0.36, 0.82)
    _arrow(ax, 0.66, 0.82, 0.69, 0.82)
    _arrow(ax, 0.18, 0.72, 0.18, 0.60)
    _arrow(ax, 0.50, 0.72, 0.50, 0.60)
    _arrow(ax, 0.83, 0.72, 0.83, 0.60)
    _arrow(ax, 0.33, 0.50, 0.69, 0.50)

    _box(
        ax,
        0.03,
        0.08,
        0.94,
        0.22,
        "两类不确定性：\n(1) bootstrap：固定权重下，对测试窗口重抽样（数据抽样不确定性）\n(2) multiseed：不同随机初始化/训练噪声下重复训练（优化不确定性）",
        fc="#f7f7f7",
        fs=10,
    )

    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_multiseed(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, 0.03, 0.62, 0.29, 0.26, "paper_multiseed_run.py\nseeds = 42..46", fc="#d9e8ff")
    _box(ax, 0.36, 0.62, 0.29, 0.26, "每个 seed：\n训练 Stage B\nout_subdir=<id>_seed<seed>\n写 stage_b_metrics.json", fc="#ffe6cc")
    _box(ax, 0.68, 0.62, 0.29, 0.26, "每个 seed：\n训练 GraphPrompt\nout_subdir=<id>_seed<seed>\n写 stage_c_graphprompt_metrics.json", fc="#ffe6cc")

    _box(ax, 0.03, 0.14, 0.94, 0.34, "汇总 multiseed_<id>.json：RMSE/MAE 的 n、mean、std_sample、min、max\n（用于论文：均值±std 作为跨初始化波动描述）", fc="#e6f7e6")

    _arrow(ax, 0.32, 0.75, 0.36, 0.75)
    _arrow(ax, 0.65, 0.75, 0.68, 0.75)
    _arrow(ax, 0.18, 0.62, 0.18, 0.48)
    _arrow(ax, 0.50, 0.62, 0.50, 0.48)
    _arrow(ax, 0.83, 0.62, 0.83, 0.48)

    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, default=None, help="输出目录（默认 results/paper_protocol/figures/）")
    args = p.parse_args()

    setup_matplotlib_chinese()
    paths = get_paths()
    out_dir = args.out_dir or (paths.results / "paper_protocol" / "figures")
    ensure_dir(out_dir)

    figs = [
        ("fig_flow_01_method_pipeline.png", fig_method_pipeline),
        ("fig_flow_02_protocol_flow.png", fig_protocol_flow),
        ("fig_flow_03_eval_suite.png", fig_eval_suite),
        ("fig_flow_04_multiseed.png", fig_multiseed),
    ]
    for name, fn in figs:
        fn(out_dir / name)

    # sync to docs/assets and latex/picture
    for dest in (paths.docs_assets, paths.latex_picture):
        ensure_dir(dest)
        for name, _fn in figs:
            src = out_dir / name
            (dest / name).write_bytes(src.read_bytes())

    print("Wrote flowcharts to:", str(out_dir))


if __name__ == "__main__":
    main()

