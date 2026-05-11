# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

old_text = '''下表展示了一次代表性训练在协议v1下的测试集整体误差（单位：µg/m³）。实验设置：小时粒度、50个站点、回溯48步、预测24步，按时间顺序0.7/0.1/0.2划分训练/验证/测试集，随机种子设为42。在预测目标时间点上对齐滑窗后再进行切分。大约89\%的标签位置参与了损失计算，测试集包含约1600个窗口。表中的"方案B"在实现上是GCN+GRU（历史字段或图例中可能写作STGCN+GRU）。与GraphPromptFormer对照的是本协议下训练的时空模型，不应与其他数据域、不同站点数或单步实验的结果混排对比。'''

new_text = '''下表展示了一次代表性训练在协议v1下的测试集整体误差（单位：µg/m³）。实验设置：小时粒度、50个站点、回溯48步、预测24步，按时间顺序0.7/0.1/0.2划分训练/验证/测试集，随机种子设为42。在预测目标时间点上对齐滑窗后再进行切分。大约89\%的标签位置参与了损失计算，测试集包含约1600个窗口。表中的"方案B"在实现上是GCN+GRU（历史字段或图例中可能写作STGCN+GRU）。与GraphPromptFormer对照的是本协议下训练的时空模型，不应与其他数据域、不同站点数或单步实验的结果混排对比。

\textbf{超参数设定}：方案B（GCN+GRU）采用2层GCN（隐藏维度64）、GRU（隐藏维度64）、学习率5e-4、AdamW优化器、早停patience=10、共训练30轮；GraphPromptFormer采用d_model=64、4层TransformerEncoder头、graph_emb_dim=16、graph_topk=40、MixProp步数K=3、alpha_weak=0.15（弱图与自适应图的凸组合系数）、dropout=0.1、学习率8e-4、weight_decay=0.0、余弦退火、共训练35轮。所有模型均使用相同的lookback=48和horizon=24。'''

content = content.replace(old_text, new_text)

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done')