$picture_dir = "d:\works\Air_quality_in_data\LaTEX\picture"

$papers = @(
    @("lstm_1997.pdf", "https://arxiv.org/pdf/1909.05342.pdf"),
    @("lstm_original_1997.pdf", "https://www.gmb.psy.ruhr-uni-bochum.de/stdp/publications/pdf/LSTM1997.pdf")
)

foreach ($paper in $papers) {
    $filename = $paper[0]
    $url = $paper[1]
    $filepath = Join-Path $picture_dir $filename

    if (Test-Path $filepath) {
        Write-Host "[SKIP] $filename already exists"
        continue
    }

    Write-Host "[DOWNLOAD] $filename from $url"
    try {
        Invoke-WebRequest -Uri $url -OutFile $filepath -UserAgent "Mozilla/5.0"
        Write-Host "[OK] $filename saved"
    } catch {
        Write-Host "[ERROR] $filename : $_"
    }
}

Write-Host "Done!"
