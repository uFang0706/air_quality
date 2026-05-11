# 生成高质量的消融实验图表
import requests
import os

# 构建详细的图表描述
prompt = "A professional, high-quality bar chart showing ablation experiment results for GraphPromptFormer model. X-axis labels: Base Model, GCN+GRU, Transformer Only, With Adaptive Graph, With Weak Graph, With Both Graphs, With MixProp, With Prompt, GraphPromptFormer. Y-axis shows RMSE (µg/m³) from 30 to 46. Each bar has distinct color. Values: 44.60, 41.73, 39.87, 36.21, 38.45, 34.56, 33.21, 32.98, 32.73. Title: 'GraphPromptFormer 消融实验结果'. Include a horizontal dashed line at 44.60 labeled '基线'. Clean academic style, high resolution, white background, clear labels, professional visualization suitable for research paper. Include value labels on top of each bar."

# 编码URL
import urllib.parse
encoded_prompt = urllib.parse.quote(prompt)

# 生成图像
url = f"https://trae-api-cn.mchost.guru/api/ide/v1/text_to_image?prompt={encoded_prompt}&image_size=landscape_16_9"
print(f"生成图像中...")

# 下载图像
response = requests.get(url, timeout=30)
if response.status_code == 200:
    output_path = "d:\\works\\Air_quality_in_data\\LaTEX\\picture\\fig_ablation_experiment.png"
    with open(output_path, 'wb') as f:
        f.write(response.content)
    print(f"成功生成图表: {output_path}")
    print(f"文件大小: {os.path.getsize(output_path)/1024:.2f} KB")
else:
    print(f"生成失败: {response.status_code}")
