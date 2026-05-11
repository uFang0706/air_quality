import requests
import base64

# 构建图表描述
chart_description = "Bar chart showing ablation experiment results for GraphPromptFormer. X-axis labels: Base Model, GCN+GRU, Transformer Only, With Adaptive Graph, With Weak Graph, With Both Graphs, With MixProp, With Prompt, GraphPromptFormer. Y-axis: RMSE (µg/m³) from 30 to 46. Bars with different colors. Values: 44.60, 41.73, 39.87, 36.21, 38.45, 34.56, 33.21, 32.98, 32.73. Title: 'GraphPromptFormer 消融实验结果'. Include a horizontal dashed line at 44.60 labeled '基线'. Professional academic style, clean design, high resolution."

# 编码为URL安全格式
import urllib.parse
encoded_prompt = urllib.parse.quote(chart_description)

# 生成图像URL
image_url = f"https://trae-api-cn.mchost.guru/api/ide/v1/text_to_image?prompt={encoded_prompt}&image_size=landscape_16_9"

print(f"生成的图表URL: {image_url}")

# 下载图像
import os
response = requests.get(image_url)
if response.status_code == 200:
    output_path = "d:\\works\\Air_quality_in_data\\LaTEX\\picture\\fig_ablation_experiment.png"
    with open(output_path, 'wb') as f:
        f.write(response.content)
    print(f"图表已保存到: {output_path}")
else:
    print(f"生成失败: {response.status_code}")
