# 在仓库根目录或本目录执行均可：生成 paper_zh.md → paper_body.tex → main.tex
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "Missing venv python: $Py" }
& $Py (Join-Path $PSScriptRoot "_gen_paper_zh.py")
& $Py (Join-Path $PSScriptRoot "render_mindmaps.py")
& $Py (Join-Path $PSScriptRoot "render_prior_nb_figures.py")
Set-Location $PSScriptRoot
$pandoc = Get-Command pandoc -ErrorAction SilentlyContinue
if (-not $pandoc) { throw "pandoc not found in PATH." }
& pandoc paper_zh.md --wrap=preserve -t latex -o paper_body.tex
& $Py (Join-Path $PSScriptRoot "_merge_main.py")
Write-Host "Done: main.tex updated (figures in body). Overleaf: XeLaTeX + upload picture/ folder)."
