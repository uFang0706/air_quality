"""从 docs/论文_方法与实验主线.md 生成 paper_zh.md（插图已内嵌于正文，本脚本仅加 YAML 头）。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
src_path = ROOT / "docs" / "论文_方法与实验主线.md"
out_path = Path(__file__).resolve().parent / "paper_zh.md"

src = src_path.read_text(encoding="utf-8")
header = """---
title: 印度多站点空气质量预测——方法主线与实验设计（课程报告 · LaTeX 稿）
---

"""
if not src.startswith("# "):
    raise SystemExit("unexpected start")
out_path.write_text(header + src, encoding="utf-8")
print("Wrote", out_path)
