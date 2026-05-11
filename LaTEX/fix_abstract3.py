# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Find start and end of abstract
start_idx = None
end_idx = None
for i, line in enumerate(lines):
    if '\\begin{abstract}' in line:
        start_idx = i
    if '\\end{abstract}' in line and start_idx is not None:
        end_idx = i
        break

print(f"Abstract lines: {start_idx+1} to {end_idx+1}")

new_lines = [
    '% 摘要\n',
    '\\begin{abstract}\n',
    '精准的空气质量预测对印度严峻的污染治理至关重要。然而，公开数据集普遍存在数据大量缺失与站点间空间先验信息薄弱等挑战。本文基于Kaggle"Air Quality Data in India (2015–2020)"数据集，构建了一条从单站时序基线到多站时空图神经网络的完整评估链。首先，建立了一套包含时序切分、按站标准化与掩码损失的数据管道；其次，依次实现了LSTM/Transformer单站模型、基于行政弱图的GCN+GRU模型，以及本文提出的融合自适应图与多阶传播的GraphPromptFormer模型。在统一协议下（小时级数据，50站点，回看48h，预测24h），实验结果表明：GraphPromptFormer的RMSE和MAE分别为32.73 µg/m³和16.02 µg/m³，显著优于日周期基线（RMSE 43.68 µg/m³）和GCN+GRU（RMSE 41.73 µg/m³）；相较日周期基线，RMSE降低约25.1%。多随机种子实验与Bootstrap区间验证了结论的稳健性。本文为弱图与高缺失场景下的时空预测提供了一个可复现的基准框架。\n',
    '\\end{abstract}\n',
]

lines = lines[:start_idx] + new_lines + lines[end_idx+1:]

with open(filepath, 'w', encoding='utf-8') as f:
    f.writelines(lines)

print('Done')