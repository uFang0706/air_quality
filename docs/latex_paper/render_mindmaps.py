"""Generate mind-map style figures for the LaTeX paper (matplotlib only)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def _zh_rc() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    )


def _box(ax, xy, w, h, text, fontsize=9):
    x, y = xy
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.2,
        edgecolor="#1a365d",
        facecolor="#ebf8ff",
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, wrap=True)


def _arrow(ax, a, b, text=None, rad=0.0):
    arr = FancyArrowPatch(
        a,
        b,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.1,
        color="#2c5282",
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)
    if text:
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        ax.text(mx, my + 0.08, text, ha="center", va="bottom", fontsize=7, color="#2d3748")


def render_stage_pipeline(out: Path) -> None:
    _zh_rc()
    fig, ax = plt.subplots(figsize=(10.2, 3.4), dpi=160)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    w, h = 1.55, 0.95
    y_main = 1.85
    # A -> B -> C -> C+
    _box(ax, (0.15, y_main), w, h, "阶段 A\n单城多变量时序", 8.5)
    _box(ax, (2.05, y_main), w, h, "阶段 B\nGCN+GRU\n残差头", 8.5)
    _box(ax, (3.95, y_main), w, h, "阶段 C\nAirFormerLite", 8.5)
    _box(ax, (5.85, y_main), w, h, "阶段 C+\nPrompt+Memory", 8.2)

    _arrow(ax, (1.7, y_main + h / 2), (2.05, y_main + h / 2), "切分与基线")
    _arrow(ax, (3.6, y_main + h / 2), (3.95, y_main + h / 2))
    _arrow(ax, (5.5, y_main + h / 2), (5.85, y_main + h / 2))

    # B -> GraphPrompt (below)
    y_gp = 0.35
    gw, gh = 2.35, 1.05
    _box(ax, (3.35, y_gp), gw, gh, "GraphPromptFormer\n时间 Transformer + Prompt\n弱图 + 自适应图 · MixProp\n步嵌入多步预测", 8)
    _arrow(ax, (2.8, y_main), (3.9, y_gp + gh), "空间结构 + 强时空")
    _arrow(ax, (4.5, y_main), (4.5, y_gp + gh))

    ax.set_title("方法阶段递进（结构主线）", fontsize=12, pad=6, color="#1a202c")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_reading_guide(out: Path) -> None:
    _zh_rc()
    fig, ax = plt.subplots(figsize=(7.2, 8.4), dpi=160)
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 10.2)
    ax.axis("off")

    steps = [
        ("① 全景", "摘要", "任务与主线"),
        ("② 出处与边界", "§0", "文献对应与写作边界"),
        ("③ 数学与切分", "§1", "形状与时间切分"),
        ("④ CSV→张量", "§2", "面板、弱图"),
        ("⑤ 优化目标", "§3", "掩码 MSE、残差、曲线"),
        ("⑥ 模型递进", "§4", "A→B→C→C+→GP"),
        ("⑦ 基线与协议", "§5", "统计基线、多 seed"),
        ("⑧ 指标", "§6", "RMSE/MAE 含义"),
        ("⑨ 复现", "§7", "入口与产物"),
        ("⑩ 收尾", "§8--9", "局限与结论"),
    ]
    x0, w, h, gap = 0.35, 6.3, 0.72, 0.18
    y = 9.35
    centers = []
    for title, sec, note in steps:
        _box(ax, (x0, y), w, h, f"{title}\n{sec}：{note}", 8.5)
        centers.append((x0 + w / 2, y + h / 2))
        y -= h + gap

    for i in range(len(centers) - 1):
        a = (centers[i][0], centers[i][1] - h / 2 - 0.02)
        b = (centers[i + 1][0], centers[i + 1][1] + h / 2 + 0.02)
        _arrow(ax, a, b)

    ax.set_title("论文叙事阅读顺序（因果链）", fontsize=12, pad=8, color="#1a202c")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    pic = root / "picture"
    pic.mkdir(parents=True, exist_ok=True)
    render_stage_pipeline(pic / "fig_mindmap_stage_pipeline.png")
    render_reading_guide(pic / "fig_mindmap_reading_guide.png")
    print("Wrote:", pic / "fig_mindmap_stage_pipeline.png")
    print("Wrote:", pic / "fig_mindmap_reading_guide.png")


if __name__ == "__main__":
    main()
