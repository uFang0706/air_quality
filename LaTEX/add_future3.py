# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Find the line with \section*{致谢}
for i, line in enumerate(lines):
    if '\\section*{致谢}' in line:
        insert_pos = i
        break

future_work = """\subsection{未来工作}

基于本文的探索，以下方向值得进一步研究：（1）\textbf{图结构的升级}——当前使用的行政弱图可考虑替换为基于地理距离或风场动力学的图结构，以更准确地建模污染物跨区域传输效应；（2）\textbf{峰值事件关注}——本文采用RMSE作为主要评价指标，未来可引入分位数损失或针对峰值污染事件的专项指标，以更好地服务于实际预警需求；（3）\textbf{端到端联合优化}——将图学习模块与时间预测模块进行联合训练，而非当前的两阶段方式，可能进一步提升模型性能；（4）\textbf{多步预测策略}——探索教师强制（teacher forcing）与自回归生成相结合的训练策略，以在更长预测步长上保持稳定性。

"""

lines.insert(insert_pos, future_work)

with open(filepath, 'w', encoding='utf-8') as f:
    f.writelines(lines)

print('Done')