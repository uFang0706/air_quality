from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd


def _strip_ansi(s: str) -> str:
    return re.sub(r"\x1B\[[0-?]*[ -/]*[@-~]", "", s)


def _load_ipynb(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


METHOD_MODEL_HINTS = {
    "缺失值处理": [r"\bmissing\b", r"\bimput", r"\bdropna\b", r"\bisnull\b", r"\bfillna\b", r"\binterpolat"],
    "EDA/可视化": [r"\bplot\b", r"\bheatmap\b", r"\bcorrelation\b", r"\bdistribution\b", r"\bsns\.", r"\bplt\.", r"\bpx\."],
    "随机森林": [r"RandomForest(Regressor|Classifier)?"],
    "XGBoost": [r"XGBoost", r"\bXGB(Classifier|Regressor)\b"],
    "LightGBM": [r"lightgbm", r"\bLGBM"],
    "ARIMA": [r"\bARIMA\b"],
    "SARIMA": [r"\bSARIMA\b"],
    "LSTM": [r"\bLSTM\b"],
    "神经网络(全连接)": [r"tf\.keras\.Sequential", r"Dense\("],
    "分类(AQI_Bucket)": [r"\bAQI_Bucket\b", r"classification_report", r"accuracy_score"],
    "回归(AQI数值)": [r"mean_squared_error", r"\bMSE\b", r"\bRMSE\b", r"\bMAE\b"],
    "COVID/封锁分析": [r"\bCOVID\b", r"\blockdown\b", r"\bcoronavirus\b"],
}


def detect_methods_from_notebooks(nb_dir: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    per_nb: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for p in sorted(nb_dir.glob("*.ipynb"), key=lambda x: x.name.lower()):
        nb = _load_ipynb(p)
        combined = []
        for cell in nb.get("cells", []) or []:
            src = cell.get("source", []) or []
            if isinstance(src, list):
                combined.append("".join(src))
            else:
                combined.append(str(src))
        text = "\n".join(combined)
        hits: list[str] = []
        for label, pats in METHOD_MODEL_HINTS.items():
            if any(re.search(pat, text, flags=re.IGNORECASE) for pat in pats):
                hits.append(label)
        # de-dupe
        seen = set()
        hits = [h for h in hits if not (h in seen or seen.add(h))]
        for h in hits:
            counts[h] = counts.get(h, 0) + 1
        per_nb.append({"file": p.name, "methods": hits})
    return per_nb, counts


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def plot_all(root: Path, counts: dict[str, int]) -> dict[str, str]:
    """
    Returns dict of plot_key -> relative path for markdown.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.ensemble import RandomForestRegressor

    plots: dict[str, str] = {}
    assets = root / "docs" / "assets"
    ensure_dir(assets)

    # 1) Method coverage bar chart
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    plt.figure(figsize=(10, 5.6))
    sns.barplot(x=values, y=labels, color="#4C78A8")
    plt.title("参考 Notebook 中方法/主题覆盖次数")
    plt.xlabel("出现次数（16 个 Notebook）")
    plt.ylabel("方法/主题")
    plt.tight_layout()
    path1 = assets / "method_coverage.png"
    plt.savefig(path1, dpi=160)
    plt.close()
    plots["method_coverage"] = path1.relative_to(root).as_posix()

    # Load city_day for data-driven charts
    city_day_path = root / "datasets" / "city_day.csv"
    df = pd.read_csv(city_day_path)

    # 2) Missingness percentage per column
    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    plt.figure(figsize=(10, 5.8))
    sns.barplot(x=miss.values, y=miss.index, color="#F58518")
    plt.title("city_day.csv：各列缺失率（%）")
    plt.xlabel("缺失率（%）")
    plt.ylabel("字段")
    plt.tight_layout()
    path2 = assets / "city_day_missingness.png"
    plt.savefig(path2, dpi=160)
    plt.close()
    plots["city_day_missingness"] = path2.relative_to(root).as_posix()

    # 3) AQI bucket distribution (excluding missing)
    if "AQI_Bucket" in df.columns:
        bucket = df["AQI_Bucket"].dropna()
        plt.figure(figsize=(10, 4.8))
        order = bucket.value_counts().index.tolist()
        sns.countplot(y=bucket, order=order, color="#54A24B")
        plt.title("city_day.csv：AQI_Bucket 分布（非空）")
        plt.xlabel("样本数")
        plt.ylabel("AQI_Bucket")
        plt.tight_layout()
        path3 = assets / "city_day_aqi_bucket.png"
        plt.savefig(path3, dpi=160)
        plt.close()
        plots["city_day_aqi_bucket"] = path3.relative_to(root).as_posix()

    # 4) A small experiment: dropna vs median-impute + RF baseline
    # Target: AQI (regression). Use a reasonable subset of features.
    df2 = df.copy()
    if "Date" in df2.columns:
        df2["Date"] = pd.to_datetime(df2["Date"], errors="coerce")
        df2["year"] = df2["Date"].dt.year
        df2["month"] = df2["Date"].dt.month
    # Keep only rows with target
    df2 = df2[df2["AQI"].notna()].copy()

    # Define feature columns: city + pollutants + time features (if present)
    candidate = ["City", "year", "month", "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
    feat_cols = [c for c in candidate if c in df2.columns]
    X = df2[feat_cols]
    y = df2["AQI"].astype(float)

    # Strategy A: dropna all features
    df_drop = df2[feat_cols + ["AQI"]].dropna(axis=0)
    X_a = df_drop[feat_cols]
    y_a = df_drop["AQI"].astype(float)

    # Train/test split (random, for quick illustration; note in MD we warn about time split)
    Xtr_a, Xte_a, ytr_a, yte_a = train_test_split(X_a, y_a, test_size=0.2, random_state=42)

    # Strategy B: impute numeric with median, City with most_frequent
    num_cols = [c for c in feat_cols if c != "City"]
    cat_cols = ["City"] if "City" in feat_cols else []
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ],
        remainder="drop",
    )
    model = RandomForestRegressor(
        n_estimators=260,
        random_state=42,
        n_jobs=-1,
        max_depth=None,
    )
    pipe = Pipeline([("pre", pre), ("model", model)])

    Xtr_b, Xte_b, ytr_b, yte_b = train_test_split(X, y, test_size=0.2, random_state=42)

    # Fit & evaluate
    pipe_a = Pipeline([("pre", pre), ("model", model)])
    # For A, we still impute (should be no missing, but keeps pipeline consistent)
    pipe_a.fit(Xtr_a, ytr_a)
    pred_a = pipe_a.predict(Xte_a)
    mae_a = mean_absolute_error(yte_a, pred_a)
    rmse_a = math.sqrt(mean_squared_error(yte_a, pred_a))

    pipe.fit(Xtr_b, ytr_b)
    pred_b = pipe.predict(Xte_b)
    mae_b = mean_absolute_error(yte_b, pred_b)
    rmse_b = math.sqrt(mean_squared_error(yte_b, pred_b))

    # Plot performance + sample size
    plt.figure(figsize=(9.2, 4.8))
    perf = pd.DataFrame(
        {
            "策略": [
                f"dropna（样本={len(df_drop)}）",
                f"中位数插补（样本={len(df2)}）",
            ],
            "MAE": [mae_a, mae_b],
            "RMSE": [rmse_a, rmse_b],
        }
    )
    perf_m = perf.melt(id_vars=["策略"], value_vars=["MAE", "RMSE"], var_name="指标", value_name="值")
    sns.barplot(data=perf_m, x="值", y="策略", hue="指标")
    plt.title("缺失值策略对模型效果的影响（RandomForest 基线）")
    plt.xlabel("误差（越低越好）")
    plt.ylabel("策略")
    plt.tight_layout()
    path4 = assets / "imputation_vs_dropna_rf.png"
    plt.savefig(path4, dpi=160)
    plt.close()
    plots["imputation_vs_dropna_rf"] = path4.relative_to(root).as_posix()

    return plots


def write_md(root: Path, per_nb: list[dict[str, Any]], counts: dict[str, int], plots: dict[str, str]) -> Path:
    out = root / "docs" / "方法对比与效果分析.md"
    ensure_dir(out.parent)

    # method comparison table (manual expert notes)
    method_notes = [
        ("缺失值处理", "解决数据最主要痛点（缺失严重）；决定可用样本量与偏差", "直接 dropna 简单但会大幅缩小样本且改变分布；插补更稳但需记录插补比例与不确定性"),
        ("EDA/可视化", "快速找到污染物、城市、季节性等模式；指导特征工程与建模", "仅靠相关性/可视化不能推因果；分组/时间维度不当易误判"),
        ("随机森林", "非线性、对特征尺度不敏感、鲁棒；很适合作为强基线", "时间序列场景若随机切分会泄漏；需要处理类别特征（City）"),
        ("XGBoost/LightGBM", "通常比 RF 更强的表格数据模型；能处理复杂非线性", "参数与早停更关键；对缺失处理/类别处理方式要一致"),
        ("ARIMA/SARIMA", "经典可解释时间序列基线；适合单城市/聚合序列", "需要平稳性与季节性建模；多城市要分组建模或做层级建模"),
        ("LSTM", "可学习复杂时序模式；可与多变量输入结合", "对数据量/清洗/窗口构造敏感；易过拟合；评估需滚动验证"),
        ("神经网络(全连接)", "实现简单，能做多变量回归", "对缩放/正则化敏感；在表格数据上不一定优于树模型"),
        ("COVID/封锁分析", "将外部事件引入解释框架，增强报告叙事", "需要明确对照组/时间窗，避免把季节性当政策效果"),
    ]

    def md_img(rel: str, alt: str) -> str:
        return f"![{alt}]({rel})\n"

    lines: list[str] = []
    lines.append("## 方法对比与效果分析（跨 16 个参考 Notebook）\n\n")
    lines.append("这份文档回答两件事：\n")
    lines.append("- **各类方法有什么特别之处**（为什么用、适合什么、容易踩什么坑）\n")
    lines.append("- **这些方法带来了什么效果**（用本项目 `datasets/city_day.csv` 做一个小实验 + 图表）\n\n")

    lines.append("### 1) 方法覆盖情况（来自 16 个 Notebook 的自动识别）\n\n")
    lines.append(md_img(plots["method_coverage"], "方法覆盖次数"))
    lines.append("\n")

    lines.append("### 2) 各类方法的“特别之处”与常见风险\n\n")
    lines.append("| 方法/主题 | 特别之处（价值） | 常见风险/注意点 |\n")
    lines.append("|---|---|---|\n")
    for name, value, risk in method_notes:
        lines.append(f"| {name} | {value} | {risk} |\n")
    lines.append("\n")

    lines.append("### 3) 数据层面：缺失值与标签分布（来自本项目数据）\n\n")
    lines.append(md_img(plots["city_day_missingness"], "city_day 缺失率"))
    if "city_day_aqi_bucket" in plots:
        lines.append("\n")
        lines.append(md_img(plots["city_day_aqi_bucket"], "AQI_Bucket 分布"))
    lines.append("\n")
    lines.append("**解读**：缺失率高意味着“先做缺失策略再建模”是必选项；同时 `AQI` 与 `AQI_Bucket` 代表回归/分类两类目标，很多 Notebook 会混用，需要先定任务。\n\n")

    lines.append("### 4) 效果实验：缺失值策略带来的差异（可复现）\n\n")
    lines.append("这里用同一个模型（RandomForest 回归）做对照，仅改变缺失处理策略：\n")
    lines.append("- **策略 A：dropna**（把特征缺失的行全部丢掉）\n")
    lines.append("- **策略 B：中位数插补 + 城市 one-hot**（保留更多样本）\n\n")
    lines.append(md_img(plots["imputation_vs_dropna_rf"], "插补 vs 丢弃 的误差对比"))
    lines.append("\n")
    lines.append("**解读**：\n")
    lines.append("- dropna 往往让样本量明显变小，训练更“干净”，但可能引入选择偏差（只剩数据齐全的城市/时期）。\n")
    lines.append("- 插补能显著扩大可用样本，更接近真实分布；但要在报告里说明插补比例，并对结果稳健性做检验。\n\n")

    lines.append("### 5) 结论：怎么把这些方法组合成一条“最稳”的主线\n\n")
    lines.append("- **先定任务**：预测 `AQI`（回归）还是 `AQI_Bucket`（分类），再决定指标与验证策略。\n")
    lines.append("- **缺失值优先**：先出缺失率图 + 策略对比（dropna vs 插补），把“样本量变化”和“误差变化”都写进报告。\n")
    lines.append("- **建模顺序建议**：树模型（RF/XGBoost）做强基线 → 再考虑神经网络；时间序列则 ARIMA/SARIMA 基线 → LSTM 对比。\n")
    lines.append("- **验证要按时间**：涉及趋势/预测时，优先用时间切分或滚动验证，避免随机切分导致泄漏。\n\n")

    lines.append("### 附录：每个 Notebook 识别到的方法标签\n\n")
    for item in per_nb:
        methods = item["methods"] or ["（未识别到明确标签）"]
        lines.append(f"- `{item['file']}`：{', '.join(methods)}\n")

    out.write_text("".join(lines), encoding="utf-8")
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    nb_dir = root / "前人方法"
    if not nb_dir.exists():
        raise SystemExit(f"Notebook 目录不存在：{nb_dir}")

    per_nb, counts = detect_methods_from_notebooks(nb_dir)
    plots = plot_all(root, counts)
    out = write_md(root, per_nb, counts, plots)

    # Avoid printing Chinese path to console
    print("Generated method analysis md and plots.")
    _ = out


if __name__ == "__main__":
    main()

