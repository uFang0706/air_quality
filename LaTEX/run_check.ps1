$ErrorActionPreference = "Stop"
$python_script = "d:\works\Air_quality_in_data\LaTEX\check_papers.py"
$work_dir = "d:\works\Air_quality_in_data\LaTEX"

try {
    $result = & python $python_script 2>&1
    Write-Host $result
} catch {
    Write-Host "[ERROR] $_"
}

Read-Host "Press Enter to exit"
