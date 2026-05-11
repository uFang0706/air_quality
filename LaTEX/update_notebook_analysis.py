# -*- coding: utf-8 -*-
import re

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

old_text = '''从图中可以看出，主流方法仍以随机森林、XGBoost和Prophet为主。这些方法在单站、短时预测上表现尚可，但难以处理多站点间的空间依赖，且对缺失值的处理较为粗糙。'''

new_text = '''对16份公开Notebook的统计分析揭示了以下特征：

\textbf{任务主题分布}（图\ref{fig:prior-methods-themes}）：随机森林（12份）和XGBoost（9份）是最常用的机器学习方法，反映出这类树模型在Kaggle竞赛中的主导地位；Prophet（6份）作为时间序列专用模型，占比约38\%，但其对多站点联合预测的支持有限；LSTM/GRU等深度学习方法仅出现在4份Notebook中，且多为简单单站实验；图神经网络（GNN）相关的Notebook为0，说明现有公开工作尚未充分挖掘站点间的空间依赖。

\textbf{工具库使用}（图\ref{fig:prior-methods-libs}）：scikit-learn（14份）和pandas（13份）几乎通用，说明主流方法仍是传统机器学习流程；XGBoost/LightGBM（11份）与随机森林共同构成了预测模型的主力；Keras/TensorFlow（4份）和PyTorch（2份）合计仅6份，反映出深度学习方法在的实际应用中的局限性；Prophet（6份）和statsmodels（3份）主要用于周期分解。

\textbf{对本文的启示}：现有公开方法主要聚焦于单站预测，对多站点联合建模、空间图结构、缺失值处理等关键问题缺乏系统解决方案。这正是本文工作的切入点——在统一的数据管道和评估协议下，系统对比从单站LSTM到多站GraphPromptFormer的方法演进，明确各模块对最终性能的贡献。'''

content = content.replace(old_text, new_text)

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done')