$picture_dir = "d:\works\Air_quality_in_data\LaTEX\picture"

$papers = @(
    @("lstm_1997.pdf", "https://www.bioinf.jku.at/papers/1997_lstm.pdf"),
    @("dcrnn_2018.pdf", "https://arxiv.org/pdf/1707.01926.pdf"),
    @("stgcn_2018.pdf", "https://arxiv.org/pdf/1709.04875.pdf"),
    @("transformer_2017.pdf", "https://arxiv.org/pdf/1706.03762.pdf"),
    @("prefix_tuning_2021.pdf", "https://arxiv.org/pdf/2101.00190.pdf"),
    @("graph_wavenet_2019.pdf", "https://arxiv.org/pdf/1906.00121.pdf")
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
