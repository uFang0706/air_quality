"""「前人方法」Notebook 主题/库出现频次条形图，输出到 picture/ 供 main.tex 引用。"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def _zh_rc() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    )


def main() -> None:
    _zh_rc()
    root = Path(__file__).resolve().parent
    pic = root / "picture"
    pic.mkdir(parents=True, exist_ok=True)

    # 与 docs/总分析.md 中 16 份 .ipynb 的扫描统计一致
    themes = [
        ("缺失值处理", 16),
        ("回归（AQI 数值）", 15),
        ("EDA/可视化", 14),
        ("分类（AQI_Bucket 等）", 10),
        ("随机森林", 7),
        ("ARIMA", 2),
        ("LSTM", 2),
        ("SARIMA", 2),
        ("XGBoost", 2),
        ("神经网络（全连接）", 2),
    ]
    libs = [
        ("pandas", 16),
        ("matplotlib", 14),
        ("numpy", 14),
        ("seaborn", 13),
        ("scikit-learn", 12),
        ("plotly", 3),
        ("statsmodels", 3),
        ("lightgbm", 2),
        ("tensorflow/keras", 2),
        ("xgboost", 2),
    ]

    def barh(path: Path, rows: list[tuple[str, int]], title: str, color: str) -> None:
        labels, vals = zip(*rows, strict=True)
        n = len(vals)
        y = range(n)
        fig, ax = plt.subplots(figsize=(9.2, 4.1), dpi=160)
        ax.barh(y, vals, color=color, edgecolor="black", linewidth=0.35, height=0.72)
        ax.set_yticks(list(y))
        ax.set_yticklabels(list(labels), fontsize=9)
        ax.set_xlabel("出现次数（16 份 .ipynb 统一扫描）", fontsize=9)
        ax.set_title(title, fontsize=10, pad=8)
        ax.set_xlim(0, max(vals) * 1.12)
        for i, v in enumerate(vals):
            ax.text(v + 0.2, i, str(v), va="center", fontsize=8, color="#333")
        ax.grid(axis="x", alpha=0.35, linestyle="--", linewidth=0.6)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    barh(
        pic / "fig_prior_nb_themes.png",
        themes,
        "前人方法 Notebook：方法/任务主题出现次数（与 docs/总分析.md 统计一致）",
        "#5ec8d8",
    )
    barh(
        pic / "fig_prior_nb_libs.png",
        libs,
        "前人方法 Notebook：第三方库出现次数",
        "#f4b25e",
    )
    print("Wrote:", pic / "fig_prior_nb_themes.png")
    print("Wrote:", pic / "fig_prior_nb_libs.png")


if __name__ == "__main__":
    main()
