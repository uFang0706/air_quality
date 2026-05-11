# -*- coding: utf-8 -*-
"""
统一图注风格
"""

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# Define caption replacements
replacements = [
    # Line 176 - Notebook theme distribution
    ('\\caption{参考Notebook样本中各方法/任务主题的出现频次。}',
     '\\caption{图1. 参考Notebook样本中各方法与任务主题的出现频次分布。}'),

    # Line 183 - Library usage
    ('\\caption{同批16份\\texttt{ipynb}中第三方库的出现频次。}',
     '\\caption{图2. 同批16份Notebook中第三方库的出现频次。}'),

    # Line 246 - Pipeline mindmap
    ('\\caption{方案递进关系：单城时序基线（A）→ 多站GCN+GRU（B）→ AirFormerLite（C）→ Prompt+Memory（C+）；方案B同时引出GraphPromptFormer（弱图与自适应图、MixProp、多步残差头）。}',
     '\\caption{图3. 方案递进关系：单城时序基线（方案A）→ 多站GCN+GRU（方案B）→ AirFormerLite（方案C）→ Prompt+Memory（方案C+）；方案B同时引出GraphPromptFormer（弱图与自适应图、MixProp、多步残差头）。}'),

    # Line 345 - Single window prediction
    ('\\caption{单窗口、单站点：真实值与多方法多步预测对比。}',
     '\\caption{图4. 单窗口、站点0的真实值与多方法24步预测对比。图中展示了持久性、日周期、方案B和GraphPromptFormer的预测曲线。}'),

    # Line 379 - RMSE bar chart
    ('\\caption{协议v1：测试集整体RMSE（持久性、日/周周期与深度模型）。}',
     '\\caption{图5. 协议v1下测试集整体RMSE对比。GraphPromptFormer在RMSE指标上取得最优性能。}'),

    # Line 386 - MAE bar chart
    ('\\caption{协议v1：测试集整体MAE。}',
     '\\caption{图6. 协议v1下测试集整体MAE对比。GraphPromptFormer在MAE指标上取得最优性能。}'),

    # Line 428 - RMSE by horizon
    ('\\caption{协议v1：按预测步长的RMSE。}',
     '\\caption{图7. 协议v1下按预测步长（1-24小时）的RMSE变化曲线。}'),

    # Line 435 - Relative RMSE
    ('\\caption{协议v1：各步相对日周期（24h）基线的RMSE差。}',
     '\\caption{图8. 各模型相对日周期基线的RMSE差值。负值表示优于日周期基线。}'),

    # Line 452 - Stage B training curve
    ('\\caption{方案B（GCN+GRU）：训练masked MSE与验证RMSE（双子图）。}',
     '\\caption{图9. 方案B（GCN+GRU）训练过程：上图展示训练/验证掩码MSE，下图展示验证集RMSE（µg/m³）。}'),

    # Line 459 - GraphPrompt training curve
    ('\\caption{GraphPromptFormer：训练masked MSE与验证RMSE（双子图）。}',
     '\\caption{图10. GraphPromptFormer训练过程：上图展示训练/验证掩码MSE，下图展示验证集RMSE（µg/m³）。}'),

    # Line 470 - Bootstrap RMSE
    ('\\caption{测试窗口有放回bootstrap：RMSE分布（2.5\\%--97.5\\%分位）。}',
     '\\caption{图11. 测试窗口有放回Bootstrap的RMSE分布（2.5\\%--97.5\\%分位）。误差棒表示95\\%置信区间。}'),

    # Line 477 - Bootstrap MAE
    ('\\caption{测试窗口有放回bootstrap：MAE分布。}',
     '\\caption{图12. 测试窗口有放回Bootstrap的MAE分布（2.5\\%--97.5\\%分位）。误差棒表示95\\%置信区间。}'),
]

for old, new in replacements:
    if old in content:
        content = content.replace(old, new)
        print(f'Replaced: {old[:50]}...')
    else:
        print(f'NOT FOUND: {old[:50]}...')

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done')