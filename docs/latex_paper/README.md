# LaTeX 论文稿（中文）

正文以 `docs/论文_方法与实验主线.md` 为源；改稿后务必顺序执行 **生成 `paper_zh.md` → `pandoc` → `_merge_main.py`**，再使用 `main.tex`。

- **`main.tex`**：与 **`picture/`**（**约 13 张 PNG**：协议/训练主图 9 张、思维导图 2 张、`fig_prior_nb_*` 2 张，以目录实际为准）**一起**上传 Overleaf；**只粘 main.tex、不传图必报错**。Compiler 选 **XeLaTeX**。可运行 **`.\build_latex.ps1`** 刷新可生成类插图，再 **`.\zip_for_overleaf.ps1`** 打包 **Upload project**。
- **`paper_zh.md`**：由 `docs/论文_方法与实验主线.md` 加 YAML 头生成；**插图与图注已内嵌在正文**（`{=latex}` 中的 `figure` 环境），不再使用附录插图。
- **`figures_include.tex`**：已弃用占位；历史合并流程若引用可忽略。

## 更新正文后重新生成 `main.tex`

在 **`docs/latex_paper`** 下可一键执行（需已安装 Pandoc）：

```powershell
.\build_latex.ps1
```

或分步执行：

```powershell
# 1）主 md 有改时先生成 paper_zh.md
..\..\.venv\Scripts\python _gen_paper_zh.py

# 1b）刷新思维导图、前人方法统计条图 PNG（建议）
..\..\.venv\Scripts\python render_mindmaps.py
..\..\.venv\Scripts\python render_prior_nb_figures.py

# 2）Markdown → LaTeX 片段
pandoc paper_zh.md --wrap=preserve -t latex -o paper_body.tex

# 3）合并为单一 main.tex
..\..\.venv\Scripts\python _merge_main.py

# 4）本地编译（可选）
xelatex main.tex
xelatex main.tex
```

需已安装 **Pandoc**、**XeLaTeX**（含 **ctex**）。提交 Overleaf 时须 **`main.tex` + `picture/` 整夹`**。`paper_zh.md` 不再附带长段 LaTeX 说明（见上文命令）。

### Overleaf 报错「找不到 picture/xxx.png」

1. 左侧文件树里应有 **`picture` 文件夹**（小写），其下 PNG 与正文 `\includegraphics` 一致（含 `fig_mindmap_*.png` 与 `fig01_*.png` 等）。  
2. **勿**把 PNG 放在与 `main.tex` 同级根目录却写子路径 `picture/`——要么建 `picture` 子夹移入，要么改 `\includegraphics`（不推荐）。  
3. 若曾用占位空文件上传，会触发 **not a recognized image format**；请换真实 PNG。  
4. 浏览器提示 **PDF Rendering Error / compiles.overleafusercontent.com**：多为**编译已失败无 PDF**或**广告拦截**；先修好 log 里第一条 LaTeX 错误再试无痕窗口。

## 图文件同步

**思维导图**：`build_latex.ps1` 会调用 `render_mindmaps.py`，生成 `picture/fig_mindmap_*.png`（§4.0.1 与导读）。**前人方法条图**：同脚本流中调用 `render_prior_nb_figures.py`，生成 `picture/fig_prior_nb_themes.png`、`fig_prior_nb_libs.png`（§0.7；与 `docs/总分析.md` 同口径）。

作图脚本更新 `results/**/figures/*.png` 或训练曲线 PNG 后，将下列文件复制到 **`picture/`**（文件名保持不变）：

- `results/paper_protocol/figures/fig_methods_one_window.png`
- `results/paper_protocol/figures/fig01_rmse_bar.png` … `fig06_eval_bootstrap_mae.png`
- `results/stage_b/stage_b_loss.png`
- `results/stage_c_graphprompt/stage_c_graphprompt_loss.png`
