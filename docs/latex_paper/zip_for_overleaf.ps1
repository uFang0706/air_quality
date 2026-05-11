# Zip main.tex + picture/*.png for Overleaf "Upload project".
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$zip = Join-Path $here "air_quality_paper_overleaf.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
$pic = Join-Path $here "picture"
if (-not (Test-Path $pic)) { New-Item -ItemType Directory -Path $pic | Out-Null }
$main = Join-Path $here "main.tex"
if (-not (Test-Path $main)) { throw "Missing main.tex; run build_latex.ps1 first." }
$pngs = @(Get-ChildItem -Path $pic -Filter "*.png" -ErrorAction SilentlyContinue)
if ($pngs.Count -lt 13) {
    Write-Warning "picture/ has fewer than 13 PNG files ($($pngs.Count)); copying protocol figures from results/ (run build_latex.ps1 for mindmaps + prior) ..."
    $RepoRoot = (Resolve-Path (Join-Path $here "..\..")).Path
    $src = @(
        "$RepoRoot\results\paper_protocol\figures\fig_methods_one_window.png",
        "$RepoRoot\results\paper_protocol\figures\fig01_rmse_bar.png",
        "$RepoRoot\results\paper_protocol\figures\fig02_mae_bar.png",
        "$RepoRoot\results\paper_protocol\figures\fig03_rmse_by_step.png",
        "$RepoRoot\results\paper_protocol\figures\fig04_rmse_gap_vs_seasonal24h.png",
        "$RepoRoot\results\paper_protocol\figures\fig05_eval_bootstrap_rmse.png",
        "$RepoRoot\results\paper_protocol\figures\fig06_eval_bootstrap_mae.png",
        "$RepoRoot\results\stage_b\stage_b_loss.png",
        "$RepoRoot\results\stage_c_graphprompt\stage_c_graphprompt_loss.png"
    )
    foreach ($f in $src) {
        if (Test-Path $f) { Copy-Item -Force $f $pic }
    }
}
Compress-Archive -Path $main, $pic -DestinationPath $zip -Force
Write-Host "Created: $zip"
Write-Host "Overleaf: New Project -> Upload project -> select this zip (must contain main.tex and picture/)."
