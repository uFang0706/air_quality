# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# Find the abstract and replace it
import re

pattern = r'% 摘要\n\\begin\{abstract\}\n.*?\n\\end\{abstract\}'
new_abstract = '''% 摘要
\\begin{abstract}
精准的空气质量预测对印度严峻的污染治理至关重要。然而，公开数据集普遍存在数据大量缺失与站点间空间先验信息薄弱等挑战。本文基于Kaggle"Air Quality Data in India (2015–2020)"数据集，构建了一条从单站时序基线到多站时空图神经网络的完整评估链。首先，建立了一套包含时序切分、按站标准化与掩码损失的数据管道；其次，依次实现了LSTM/Transformer单站模型、基于行政弱图的GCN+GRU模型，以及本文提出的融合自适应图与多阶传播的GraphPromptFormer模型。在统一协议下（小时级数据，50站点，回看48h，预测24h），实验结果表明：GraphPromptFormer的RMSE和MAE分别为32.73 µg/m³和16.02 µg/m³，显著优于日周期基线（RMSE 43.68 µg/m³）和GCN+GRU（RMSE 41.73 µg/m³）；相较日周期基线，RMSE降低约25.1%。多随机种子实验与Bootstrap区间验证了结论的稳健性。本文为弱图与高缺失场景下的时空预测提供了一个可复现的基准框架。
\\end{abstract}'''

content = re.sub(pattern, new_abstract, content, flags=re.DOTALL)

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done')