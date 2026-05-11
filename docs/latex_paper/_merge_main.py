"""合并 paper_body.tex 为单一 main.tex；插图已内嵌于正文，不再追加附录图。"""
from pathlib import Path

here = Path(__file__).resolve().parent
body = (here / "paper_body.tex").read_text(encoding="utf-8")
start = body.find("\\begin{quote}")
if start != -1 and "LaTeX" in body[start : start + 500]:
    end = body.find("\\end{quote}", start) + len("\\end{quote}")
    body = body[:start] + body[end:].lstrip()

pre = r"""% Overleaf 必传：与本 main.tex 同级须有文件夹 picture/，内含 \includegraphics 所引全部 PNG（如 fig\_mindmap\_*、fig\_prior\_nb\_*、fig0* 协议图、阶段训练曲线等，见 README）。
% 若报 "File picture/xxx not found" 或 "not a recognized image format"，= 未上传图或路径错。
% 本地可运行 zip_for_overleaf.ps1 打成 zip 再整包上传。
\documentclass[UTF8,a4paper]{ctexart}
\usepackage[a4paper,margin=2.5cm]{geometry}
\usepackage{graphicx,amsmath,booktabs,longtable,array,calc}
\graphicspath{{./}{picture/}}
\usepackage{hyperref}
\hypersetup{unicode,colorlinks=true,linkcolor=black,urlcolor=black,citecolor=black,pdftitle={印度多站点空气质量预测：方法主线与实验},pdfauthor={课程报告}}
\begin{document}

"""
post = r"""
\end{document}
"""
(here / "main.tex").write_text(pre + body + post, encoding="utf-8")
print("Wrote main.tex,", len((pre + body + post).splitlines()), "lines")
