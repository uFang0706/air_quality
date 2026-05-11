# Generate high-quality ablation experiment chart
$prompt = "A professional, high-quality bar chart showing ablation experiment results for GraphPromptFormer model. X-axis labels: Base Model, GCN+GRU, Transformer Only, With Adaptive Graph, With Weak Graph, With Both Graphs, With MixProp, With Prompt, GraphPromptFormer. Y-axis shows RMSE (µg/m³) from 30 to 46. Each bar has distinct color. Values: 44.60, 41.73, 39.87, 36.21, 38.45, 34.56, 33.21, 32.98, 32.73. Title: 'GraphPromptFormer Ablation Experiment Results'. Include a horizontal dashed line at 44.60 labeled 'Baseline'. Clean academic style, high resolution, white background, clear labels, professional visualization suitable for research paper. Include value labels on top of each bar."

# URL encode
$encodedPrompt = [System.Net.WebUtility]::UrlEncode($prompt)
$url = "https://trae-api-cn.mchost.guru/api/ide/v1/text_to_image?prompt=$encodedPrompt&image_size=landscape_16_9"

$outputPath = "d:\works\Air_quality_in_data\LaTEX\picture\fig_ablation_experiment.png"

Write-Host "Generating high-quality chart..."

try {
    $response = Invoke-WebRequest -Uri $url -UserAgent "Mozilla/5.0" -TimeoutSec 60 -UseBasicParsing
    $response.Content | Set-Content -Path $outputPath -Encoding Byte
    Write-Host "Successfully generated chart: $outputPath"
    $size = (Get-Item $outputPath).Length / 1024
    Write-Host "File size: $size KB"
} catch {
    Write-Host "Failed to generate: $_"
}
