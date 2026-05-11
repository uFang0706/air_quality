"""Matplotlib 中文显示：注册 Windows 字体并设置 rcParams。"""

from __future__ import annotations

import os
from pathlib import Path

_chinese_setup_done = False


def setup_matplotlib_chinese() -> None:
    """
    在首次绘制含中文的图之前调用一次即可。
    优先加载：微软雅黑 (msyh.ttc) → 黑体 → 宋体。
    """
    global _chinese_setup_done  # noqa: PLW0603
    if _chinese_setup_done:
        return

    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    windir = Path(os.environ.get("WINDIR", "C:/Windows"))
    font_files = [
        windir / "Fonts" / "msyh.ttc",
        windir / "Fonts" / "msyhbd.ttc",
        windir / "Fonts" / "simhei.ttf",
        windir / "Fonts" / "simsun.ttc",
        windir / "Fonts" / "msyhsl.ttc",
    ]
    for fp in font_files:
        if not fp.is_file():
            continue
        try:
            fm.fontManager.addfont(str(fp))
        except Exception:  # noqa: BLE001
            continue
        prop = fm.FontProperties(fname=str(fp))
        family = prop.get_name()
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [family, "Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        _chinese_setup_done = True
        return

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    _chinese_setup_done = True


def save_training_curve_mse_and_rmse(
    out_path: Path,
    train_mse: list[float],
    val_mse: list[float],
    val_rmse: list[float],
    title: str,
    *,
    dpi: int = 160,
) -> None:
    """
    上图：训练/验证 的掩码 MSE（标准化空间，与优化目标一致）。
    下图：验证集 RMSE（µg/m³），与论文报告指标一致。
    避免将 MSE 与 RMSE 画在同一 y 轴（量级差两个数量级以上）。
    改进：标注最优点、调整布局使双子图更紧凑。
    """
    setup_matplotlib_chinese()
    import matplotlib.pyplot as plt
    import numpy as np

    n = len(train_mse)
    epochs = list(range(1, n + 1))

    # 调整布局：减小fig高度，增加子图间距
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9.5, 6.5), height_ratios=[1, 1])
    fig.subplots_adjust(hspace=0.35)

    # 上图：训练/验证 MSE
    ax0.plot(epochs, train_mse, "o-", label="训练（掩码 MSE，标准化）", markersize=5, linewidth=1.5, alpha=0.8)
    ax0.plot(epochs, val_mse, "s-", label="验证（掩码 MSE，标准化）", markersize=5, linewidth=1.5, alpha=0.8)
    # 标注验证MSE最优点
    best_val_mse_epoch = int(np.argmin(val_mse)) + 1
    best_val_mse = min(val_mse)
    ax0.axvline(x=best_val_mse_epoch, color="red", linestyle="--", alpha=0.6, linewidth=1)
    ax0.scatter([best_val_mse_epoch], [best_val_mse], s=120, c="red", zorder=5, marker="*", label=f"最优 epoch={best_val_mse_epoch}")
    ax0.set_ylabel("MSE（标准化后）", fontsize=11)
    ax0.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax0.grid(alpha=0.35)
    ax0.set_title(title, fontsize=12, pad=10)
    ax0.tick_params(labelsize=10)

    # 下图：验证 RMSE
    ax1.plot(epochs, val_rmse, "s-", color="#2ca02c", label="验证 RMSE（µg/m³）", markersize=5, linewidth=1.5)
    # 标注验证RMSE最优点
    best_rmse_epoch = int(np.argmin(val_rmse)) + 1
    best_rmse = min(val_rmse)
    ax1.axvline(x=best_rmse_epoch, color="red", linestyle="--", alpha=0.6, linewidth=1)
    ax1.scatter([best_rmse_epoch], [best_rmse], s=120, c="red", zorder=5, marker="*", label=f"最优 epoch={best_rmse_epoch}")
    ax1.set_xlabel("轮次", fontsize=11)
    ax1.set_ylabel("RMSE（µg/m³）", fontsize=11)
    ax1.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax1.grid(alpha=0.35)
    ax1.tick_params(labelsize=10)

    # 在图中标注最优值文字
    ax1.text(best_rmse_epoch + 0.5, best_rmse, f"{best_rmse:.2f}", fontsize=9, color="red", va="bottom")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
