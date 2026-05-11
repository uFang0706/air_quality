import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class NotebookSummary:
    path: Path
    rel_path: str
    title: str
    subtitle: str
    md_headings: list[str]
    datasets_project: list[str]
    datasets_external: list[str]
    libraries: list[str]
    methods_models: list[str]
    workflow_steps: list[str]
    metrics: list[str]
    key_steps: list[tuple[str, str]]  # (step name, representative code snippet)
    key_outputs: list[str]
    notes: list[str]
    cell_counts: dict[str, int]


DATASET_HINTS = [
    "city_day.csv",
    "city_hour.csv",
    "station_day.csv",
    "station_hour.csv",
    "stations.csv",
]

LIBRARY_HINTS = {
    "pandas": [r"\bimport\s+pandas\b", r"\bpd\.read_csv\b"],
    "numpy": [r"\bimport\s+numpy\b", r"\bnp\."],
    "matplotlib": [r"\bmatplotlib\b", r"\bplt\."],
    "seaborn": [r"\bseaborn\b", r"\bsns\."],
    "plotly": [r"\bplotly\b", r"\bpx\."],
    "sklearn": [r"\bsklearn\b", r"train_test_split", r"StandardScaler", r"RandomForest", r"classification_report"],
    "tensorflow/keras": [r"\btensorflow\b", r"\bkeras\b", r"tf\.keras"],
    "statsmodels": [r"\bstatsmodels\b", r"\bSARIMA\b", r"\bARIMA\b"],
    "xgboost": [r"\bxgboost\b", r"\bXGB"],
    "lightgbm": [r"\blightgbm\b", r"\bLGBM"],
}

METHOD_MODEL_HINTS = {
    "缺失值处理": [r"\bmissing\b", r"\bimput", r"\bdropna\b", r"\bisnull\b", r"\bfillna\b"],
    "EDA/可视化": [r"\bplot\b", r"\bheatmap\b", r"\bcorrelation\b", r"\bdistribution\b"],
    "随机森林": [r"RandomForest(Regressor|Classifier)?", r"\brf\b"],
    "XGBoost": [r"XGBoost", r"\bXGB(Classifier|Regressor)\b"],
    "ARIMA": [r"\bARIMA\b"],
    "SARIMA": [r"\bSARIMA\b"],
    "LSTM": [r"\bLSTM\b"],
    "神经网络(全连接)": [r"tf\.keras\.Sequential", r"Dense\("],
    "分类(AQI_Bucket等)": [r"\bAQI_Bucket\b", r"classification_report", r"accuracy_score"],
    "回归(AQI数值)": [r"\bAQI\b", r"mean_squared_error", r"\bMSE\b", r"\bRMSE\b"],
}

METRIC_HINTS = [
    r"\baccuracy\b",
    r"\bprecision\b",
    r"\brecall\b",
    r"\bf1\b",
    r"\bMSE\b",
    r"\bRMSE\b",
    r"\bMAE\b",
    r"Mean Squared Error",
    r"classification_report",
]


def _safe_read_text(path: Path) -> str:
    # ipynb are JSON; but may contain non-utf8. replace keeps it robust.
    return path.read_text(encoding="utf-8", errors="replace")


def _load_ipynb(path: Path) -> dict[str, Any]:
    return json.loads(_safe_read_text(path))


def _iter_cell_sources(nb: dict[str, Any]) -> Iterable[tuple[str, str]]:
    for cell in nb.get("cells", []) or []:
        ctype = str(cell.get("cell_type", ""))
        src = cell.get("source", []) or []
        if isinstance(src, list):
            text = "".join(src)
        else:
            text = str(src)
        yield ctype, text


def _extract_title(nb: dict[str, Any]) -> str:
    for ctype, text in _iter_cell_sources(nb):
        if ctype != "markdown":
            continue
        for line in text.splitlines():
            m = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", line)
            if m:
                t = m.group(1)
                t = re.sub(r"<[^>]+>", "", t)  # strip html tags
                t = re.sub(r"[*_`]+", "", t)  # strip markdown emphasis/code markers
                t = re.sub(r"\s+", " ", t).strip()
                if t:
                    return t
    return ""


def _extract_md_headings(nb: dict[str, Any], limit: int = 30) -> list[str]:
    out: list[str] = []
    for ctype, text in _iter_cell_sources(nb):
        if ctype != "markdown":
            continue
        for line in text.splitlines():
            m = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$", line)
            if not m:
                continue
            lvl = len(m.group(1))
            title = re.sub(r"\s+", " ", m.group(2)).strip()
            if not title:
                continue
            out.append(f"{'#' * lvl} {title}")
            if len(out) >= limit:
                return out
    return out


def _find_datasets(text: str) -> list[str]:
    found = set()
    for name in DATASET_HINTS:
        if name.lower() in text.lower():
            found.add(name)
    # also include any *.csv literal found in code/markdown
    for m in re.finditer(r"([A-Za-z0-9_\-\/\.]+\.csv)", text, flags=re.IGNORECASE):
        found.add(m.group(1))
    return sorted(found, key=lambda s: s.lower())


def _match_groups(text: str, patterns: dict[str, list[str]]) -> list[str]:
    hits: list[str] = []
    for label, pats in patterns.items():
        for p in pats:
            if re.search(p, text, flags=re.IGNORECASE):
                hits.append(label)
                break
    # stable de-dupe preserving order
    out: list[str] = []
    seen = set()
    for h in hits:
        if h in seen:
            continue
        seen.add(h)
        out.append(h)
    return out


def _extract_metrics(nb: dict[str, Any], combined_text: str, limit: int = 12) -> list[str]:
    metrics: list[str] = []
    # 1) look for likely metric strings in outputs when present
    for cell in nb.get("cells", []) or []:
        outputs = cell.get("outputs", []) or []
        for out in outputs:
            txt = ""
            if isinstance(out, dict):
                if "text" in out and isinstance(out["text"], list):
                    txt = "".join(out["text"])
                elif "text" in out and isinstance(out["text"], str):
                    txt = out["text"]
                elif out.get("output_type") == "stream" and isinstance(out.get("text"), list):
                    txt = "".join(out.get("text") or [])
                elif out.get("output_type") == "stream" and isinstance(out.get("text"), str):
                    txt = out.get("text") or ""
            for pat in METRIC_HINTS:
                if re.search(pat, txt, flags=re.IGNORECASE):
                    snippet = _strip_ansi(re.sub(r"\s+", " ", txt.strip()))
                    if snippet:
                        metrics.append(snippet[:200])
                        break
        if len(metrics) >= limit:
            break
    # 2) if none found, fall back to mentioning that metrics are computed
    if not metrics:
        for pat in METRIC_HINTS:
            if re.search(pat, combined_text, flags=re.IGNORECASE):
                metrics.append("该 Notebook 计算了常见评估指标（见代码中相关函数/打印）。")
                break
    # de-dupe
    out: list[str] = []
    seen = set()
    for m in metrics:
        if m in seen:
            continue
        seen.add(m)
        out.append(m)
    return out[:limit]


def _strip_ansi(s: str) -> str:
    # remove terminal color control sequences like \x1b[32m
    return re.sub(r"\x1B\[[0-?]*[ -/]*[@-~]", "", s)


def _split_datasets_for_project(root: Path, datasets: list[str]) -> tuple[list[str], list[str]]:
    ds_dir = root / "datasets"
    project_files = {p.name.lower() for p in ds_dir.glob("*.csv")} if ds_dir.exists() else set()
    proj: list[str] = []
    ext: list[str] = []
    for d in datasets:
        base = Path(d).name.lower()
        if base in project_files:
            # normalize to just filename
            name = Path(d).name
            if name not in proj:
                proj.append(name)
        else:
            if d not in ext:
                ext.append(d)
    return proj, ext


def _extract_first_markdown_paragraph(nb: dict[str, Any], max_chars: int = 260) -> str:
    for ctype, text in _iter_cell_sources(nb):
        if ctype != "markdown":
            continue
        cleaned: list[str] = []
        for line in text.splitlines():
            if re.match(r"^\s{0,3}#{1,6}\s+", line):
                continue
            if line.strip().startswith("![]("):
                continue
            cleaned.append(line.strip())
        para = " ".join([x for x in cleaned if x])
        para = re.sub(r"\s+", " ", para).strip()
        if para:
            para = re.sub(r"<[^>]+>", "", para)
            return para[:max_chars]
    return ""


KEY_STEP_PATTERNS: list[tuple[str, list[str]]] = [
    ("读取数据", [r"read_csv\(", r"pd\.read_csv", r"load.*csv"]),
    ("查看数据与字段", [r"\.head\(", r"\.info\(", r"\.describe\("]),
    ("缺失值分析", [r"isnull\(", r"isna\(", r"missing", r"null"]),
    ("缺失值处理", [r"dropna\(", r"fillna\(", r"interpolate\(", r"ffill", r"bfill", r"imput"]),
    ("特征工程", [r"to_datetime", r"\.dt\.", r"month", r"year", r"season", r"feature"]),
    ("划分数据集", [r"train_test_split", r"TimeSeriesSplit", r"rolling"]),
    ("标准化/编码", [r"StandardScaler", r"MinMaxScaler", r"LabelEncoder", r"OneHotEncoder"]),
    ("建模(树模型)", [r"RandomForest", r"XGB", r"LGBM", r"GradientBoosting"]),
    ("建模(深度学习)", [r"tf\.keras", r"Sequential", r"Dense\(", r"LSTM"]),
    ("建模(时间序列)", [r"\bARIMA\b", r"\bSARIMA\b", r"statsmodels"]),
    ("评估", [r"accuracy_score", r"classification_report", r"confusion_matrix", r"mean_squared_error", r"\bMAE\b", r"\bRMSE\b"]),
    ("保存/导出", [r"model\.save\(", r"joblib\.dump", r"pickle\.dump", r"to_csv\(", r"savefig\("]),
]


def _extract_key_steps(nb: dict[str, Any], per_step_max_lines: int = 24) -> list[tuple[str, str]]:
    code_cells: list[str] = []
    for ctype, text in _iter_cell_sources(nb):
        if ctype == "code":
            code_cells.append(text)

    chosen: dict[str, str] = {}
    for step_name, pats in KEY_STEP_PATTERNS:
        for cell in code_cells:
            if any(re.search(p, cell, flags=re.IGNORECASE) for p in pats):
                lines = [ln.rstrip() for ln in cell.splitlines() if ln.strip()][:per_step_max_lines]
                snippet = "\n".join(lines).strip()
                if snippet:
                    chosen[step_name] = snippet
                break

    ordered: list[tuple[str, str]] = []
    for step_name, _ in KEY_STEP_PATTERNS:
        if step_name in chosen:
            ordered.append((step_name, chosen[step_name]))
    return ordered


def _extract_key_outputs(nb: dict[str, Any], limit: int = 10) -> list[str]:
    out: list[str] = []
    for cell in nb.get("cells", []) or []:
        outputs = cell.get("outputs", []) or []
        for o in outputs:
            if not isinstance(o, dict):
                continue
            text = ""
            if o.get("output_type") == "stream":
                t = o.get("text")
                if isinstance(t, list):
                    text = "".join(t)
                elif isinstance(t, str):
                    text = t
            if "text" in o and not text:
                t = o.get("text")
                if isinstance(t, list):
                    text = "".join(t)
                elif isinstance(t, str):
                    text = t

            if not text:
                continue
            text = _strip_ansi(re.sub(r"\s+", " ", text.strip()))
            if not text:
                continue
            if re.search(r"(Mean Squared Error|accuracy|classification_report|confusion|RMSE|MAE|loss|Listing all files|RangeIndex|non-null)", text, flags=re.IGNORECASE):
                out.append(text[:240])
            if len(out) >= limit:
                break
        if len(out) >= limit:
            break
    # de-dupe
    deduped: list[str] = []
    seen = set()
    for x in out:
        if x in seen:
            continue
        seen.add(x)
        deduped.append(x)
    return deduped[:limit]


def _infer_workflow(combined_text: str, headings: list[str]) -> list[str]:
    steps: list[str] = []
    ht = "\n".join(headings).lower()
    t = combined_text.lower()
    def add(step: str, cond: bool) -> None:
        if cond and step not in steps:
            steps.append(step)
    add("导入库与环境准备", True)
    add("数据读取（CSV）与基础查看（head/info）", ("read_csv" in t) or ("dataset" in ht))
    add("缺失值分析与处理（dropna / fillna / 插补）", any(k in t for k in ["isnull", "dropna", "fillna", "imput"]))
    add("特征工程（日期特征、季节、聚合等）", any(k in t for k in ["feature", "extract", "month", "year", "season"]))
    add("EDA 与可视化（分布、相关性、趋势）", any(k in t for k in ["heatmap", "corr", "distribution", "px.", "sns.", "plt."]))
    add("训练/测试划分与标准化（train_test_split / scaler）", any(k in t for k in ["train_test_split", "standardscaler", "scaler"]))
    add("建模（传统 ML / 深度学习 / 时间序列）", any(k in t for k in ["randomforest", "xgb", "lstm", "arima", "sarima", "tf.keras", "sequential"]))
    add("评估与可视化结果（accuracy/MSE/loss 曲线等）", any(k in t for k in ["accuracy", "mse", "rmse", "mae", "history", "val_loss", "classification_report"]))
    add("保存模型/结果（save / export）", any(k in t for k in ["model.save", "pickle", "joblib", "to_csv", "savefig"]))
    return steps


def summarize_notebook(path: Path, root: Path) -> NotebookSummary:
    nb = _load_ipynb(path)
    rel_path = path.relative_to(root).as_posix()
    title = _extract_title(nb) or path.stem
    subtitle = _extract_first_markdown_paragraph(nb)
    headings = _extract_md_headings(nb)
    combined = "\n".join(text for _, text in _iter_cell_sources(nb))
    datasets = _find_datasets(combined)
    datasets_project, datasets_external = _split_datasets_for_project(root, datasets)
    libraries = _match_groups(combined, LIBRARY_HINTS)
    methods_models = _match_groups(combined, METHOD_MODEL_HINTS)
    metrics = _extract_metrics(nb, combined)
    workflow = _infer_workflow(combined, headings)
    key_steps = _extract_key_steps(nb)
    key_outputs = _extract_key_outputs(nb)

    cell_counts = {"markdown": 0, "code": 0, "raw": 0, "other": 0}
    for ctype, _ in _iter_cell_sources(nb):
        if ctype in cell_counts:
            cell_counts[ctype] += 1
        elif ctype in ("markdown", "code", "raw"):
            cell_counts[ctype] += 1
        else:
            cell_counts["other"] += 1

    notes: list[str] = []
    if re.search(r"/kaggle/input", combined, flags=re.IGNORECASE):
        notes.append("路径多为 Kaggle 形式（`/kaggle/input/...`），本地运行需改成当前项目 `datasets/` 下的路径。")
    if re.search(r"dropna\s*\(", combined, flags=re.IGNORECASE):
        notes.append("存在直接 `dropna` 丢弃缺失样本的做法，可能显著减少样本量并引入偏差。")
    if re.search(r"AQI_Bucket", combined, flags=re.IGNORECASE):
        notes.append("同时含数值 AQI 与分档 `AQI_Bucket`，注意区分回归/分类任务。")

    return NotebookSummary(
        path=path,
        rel_path=rel_path,
        title=title,
        subtitle=subtitle,
        md_headings=headings,
        datasets_project=datasets_project,
        datasets_external=datasets_external,
        libraries=libraries,
        methods_models=methods_models,
        workflow_steps=workflow,
        metrics=metrics,
        key_steps=key_steps,
        key_outputs=key_outputs,
        notes=notes,
        cell_counts=cell_counts,
    )


def write_notebook_md(summary: NotebookSummary, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9\-_\.]+", "-", summary.path.stem).strip("-")
    out_path = out_dir / f"{slug}.md"

    def bullets(items: list[str]) -> str:
        if not items:
            return "- （无）\n"
        return "".join(f"- {x}\n" for x in items)

    md = []
    md.append(f"## {summary.title}\n")
    if summary.subtitle:
        md.append(f"\n> {summary.subtitle}\n")
    md.append(f"- **来源文件**：`{summary.rel_path}`\n")
    md.append(
        "- **单元格统计**："
        + ", ".join([f"{k}={v}" for k, v in summary.cell_counts.items()])
        + "\n"
    )
    md.append("\n### 使用的数据（按“本项目/外部”拆分）\n")
    md.append("- **本项目 `datasets/`**\n")
    md.append(bullets([f"`{d}`" for d in summary.datasets_project]))
    md.append("\n- **Notebook 中出现但不在本项目内的外部数据**\n")
    md.append(bullets([f"`{d}`" for d in summary.datasets_external]))

    md.append("\n### 用到的主要库\n")
    md.append(bullets(summary.libraries))

    md.append("\n### 主要方法/模型（自动识别）\n")
    md.append(bullets(summary.methods_models))

    md.append("\n### 可复现流程（强化版：按步骤 + 关键代码片段）\n")
    if summary.key_steps:
        for idx, (step, snippet) in enumerate(summary.key_steps, start=1):
            md.append(f"\n- **步骤 {idx}：{step}**\n\n```python\n{snippet}\n```\n")
    else:
        md.append(bullets(summary.workflow_steps))

    md.append("\n### 关键输出/现象（从 Notebook 输出中抽取）\n")
    md.append(bullets(summary.key_outputs))

    md.append("\n### 文档结构（提取到的 Markdown 标题）\n")
    md.append(bullets([f"`{h}`" for h in summary.md_headings]))

    md.append("\n### 评估/指标（若可从输出中捕捉到）\n")
    md.append(bullets(summary.metrics))

    md.append("\n### 本地运行要点（迁移自 Kaggle 的常见改动）\n")
    md.append("- 如果你看到 `/kaggle/input/...` 或 `../input/...`：把路径改成 `datasets/<文件名>.csv`。\n")
    md.append("- 时间序列任务请用“按时间切分”替代随机 `train_test_split`（防止泄漏）。\n")

    md.append("\n### 备注\n")
    md.append(bullets(summary.notes))

    out_path.write_text("".join(md), encoding="utf-8")
    return out_path


def write_overall_md(
    summaries: list[NotebookSummary],
    root: Path,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # aggregate counts
    method_counts: dict[str, int] = {}
    lib_counts: dict[str, int] = {}
    dataset_counts: dict[str, int] = {}
    for s in summaries:
        for m in s.methods_models:
            method_counts[m] = method_counts.get(m, 0) + 1
        for l in s.libraries:
            lib_counts[l] = lib_counts.get(l, 0) + 1
        for d in s.datasets_project:
            dataset_counts[d] = dataset_counts.get(d, 0) + 1

    def top_items(d: dict[str, int], n: int = 12) -> list[str]:
        return [f"{k}（{v}）" for k, v in sorted(d.items(), key=lambda kv: (-kv[1], kv[0].lower()))[:n]]

    md: list[str] = []
    md.append("## Air_quality_in_data：Notebook 汇总分析\n\n")

    md.append("### 项目文件结构（当前）\n")
    md.append("- **数据**：`datasets/` 下 5 个 CSV（城市/站点、日/小时粒度 + 站点信息）。\n")
    md.append("- **Notebook**：`前人方法/` 下 16 个 `.ipynb`。\n")
    md.append("- **LaTeX**：`LaTEX/picture/` 目前为空。\n\n")

    md.append("### 数据集字段统一性（快速结论）\n")
    md.append("- **城市表**与**站点表**字段基本一致（污染物 + `AQI` + `AQI_Bucket`），区别在 `City` vs `StationId`，以及时间字段 `Date/Datetime`。\n")
    md.append("- `stations.csv` 提供 `StationId` 到城市/州/状态的映射，可用于站点级聚合到城市。\n\n")

    md.append("### 参考 Notebook 覆盖的主题\n")
    md.append("- **最常见方法（出现次数）**：\n")
    md.append("".join(f"- {x}\n" for x in top_items(method_counts)))
    md.append("\n- **最常见库（出现次数）**：\n")
    md.append("".join(f"- {x}\n" for x in top_items(lib_counts)))
    md.append("\n- **最常用数据文件（出现次数）**：\n")
    md.append("".join(f"- `{k}`（{v}）\n" for k, v in sorted(dataset_counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))))
    md.append("\n")

    md.append("### 关键观察（跨 Notebook 归纳）\n")
    md.append("- **任务要先定清**：很多 Notebook 同时涉及 `AQI`（回归）与 `AQI_Bucket`（分类）。建议先明确目标，再决定模型与评估。\n")
    md.append("- **缺失值是核心问题**：常见做法是直接 `dropna`，会导致样本量锐减；更稳妥的路线是按污染物/时间/城市分组插补，并记录插补比例。\n")
    md.append("- **时间序列预测**：ARIMA/SARIMA/LSTM 类方法需要先做时间对齐与稳定性/季节性处理；此外要避免把未来信息泄漏到训练集（严格按时间切分）。\n")
    md.append("- **Kaggle 路径迁移**：多数 Notebook 使用 `/kaggle/input/...`，本地化时应统一改为 `datasets/` 相对路径，并建立一个通用的 `load_data()`。\n\n")

    md.append("### 推荐的统一分析主线（你后续写“总 Notebook/报告”时可用）\n")
    md.append("- **数据准备**：读取 5 个 CSV → 统一字段名与 dtype → 处理 `Date/Datetime` → 建立城市/站点维度表。\n")
    md.append("- **缺失值策略**：先画缺失热力图与比例 → 分组插补（按 City/StationId + 月/季节）→ 仅在必要时丢弃。\n")
    md.append("- **EDA**：AQI 分布、Top 城市、季节性、污染物相关性、疫情/政策前后对比（如需要）。\n")
    md.append("- **建模**：\n")
    md.append("  - 回归（预测 AQI）：基线（线性/树）→ RF/XGBoost → 需要时再上神经网络。\n")
    md.append("  - 分类（预测 AQI_Bucket）：基线（逻辑回归/树）→ RF/XGBoost，处理类不平衡。\n")
    md.append("  - 预测（时间序列）：SARIMA/ARIMA 基线 → LSTM 对比；严格时间切分评估。\n")
    md.append("- **评估**：回归用 MAE/RMSE；分类用 F1/混淆矩阵；时间序列用滚动窗口验证。\n\n")

    md.append("### 每份 Notebook 的摘要索引\n")
    for s in sorted(summaries, key=lambda x: x.rel_path.lower()):
        slug = re.sub(r"[^A-Za-z0-9\-_\.]+", "-", s.path.stem).strip("-")
        md.append(f"- **{s.title}**：见 `docs/notebook_summaries/{slug}.md`（源：`{s.rel_path}`）\n")

    out_path.write_text("".join(md), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    nb_dir = root / "前人方法"
    out_dir = root / "docs" / "notebook_summaries"
    overall_path = root / "docs" / "总分析.md"

    if not nb_dir.exists():
        raise SystemExit(f"Notebook 目录不存在：{nb_dir}")

    nbs = sorted(nb_dir.glob("*.ipynb"), key=lambda p: p.name.lower())
    if not nbs:
        raise SystemExit(f"未找到 ipynb：{nb_dir}")

    summaries: list[NotebookSummary] = []
    for p in nbs:
        s = summarize_notebook(p, root)
        write_notebook_md(s, out_dir)
        summaries.append(s)

    write_overall_md(summaries, root, overall_path)

    # Windows 终端可能是 cp1252/cp936，避免因编码导致脚本退出
    print("Generated notebook md summaries:", len(summaries))
    print("Per-notebook output dir:", str(out_dir))
    # overall_path 含中文文件名时，部分控制台编码会报错；不强制打印
    print("Overall analysis generated.")


if __name__ == '__main__':
    main()

