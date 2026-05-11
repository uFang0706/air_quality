# -*- coding: utf-8 -*-
"""
Add Future Work section before 致谢
"""

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# Find the pattern and replace
target = """本文工作的创新点可归纳为以下三点。（1）评估与方法学：将时间顺序切分、按站标准化、掩码损失以及持久性、日周期、周周期等强基线纳入同一评估协议，使"深度模型是否值得"成为一个可检验的命题，并配套多随机种子、bootstrap和分层分析，形成较为完整的实验验证链条。（2）问题与数据现实对齐：在标签缺失和仅有行政弱图的约束下，将弱图、自适应图、残差多步头等文献模块组合成可训练、可诊断的流水线，并明确其与经典时空图工作的继承关系，而非笼统地否定既有方法。（3）可复现交付：指标、图表与实验记录一一对应，便于他人在同一协议上替换模块或复核数据。

\section*{致谢}"""

replacement = """本文工作的创新点可归纳为以下三点。（1）评估与方法学：将时间顺序切分、按站标准化、掩码损失以及持久性、日周期、周周期等强基线纳入同一评估协议，使"深度模型是否值得"成为一个可检验的命题，并配套多随机种子、bootstrap和分层分析，形成较为完整的实验验证链条。（2）问题与数据现实对齐：在标签缺失和仅有行政弱图的约束下，将弱图、自适应图、残差多步头等文献模块组合成可训练、可诊断的流水线，并明确其与经典时空图工作的继承关系，而非笼统地否定既有方法。（3）可复现交付：指标、图表与实验记录一一对应，便于他人在同一协议上替换模块或复核数据。

\subsection{未来工作}

基于本文的探索，以下方向值得进一步研究：（1）\textbf{图结构的升级}——当前使用的行政弱图可考虑替换为基于地理距离或风场动力学的图结构，以更准确地建模污染物跨区域传输效应；（2）\textbf{峰值事件关注}——本文采用RMSE作为主要评价指标，未来可引入分位数损失或针对峰值污染事件的专项指标，以更好地服务于实际预警需求；（3）\textbf{端到端联合优化}——将图学习模块与时间预测模块进行联合训练，而非当前的两阶段方式，可能进一步提升模型性能；（4）\textbf{多步预测策略}——探索教师强制（teacher forcing）与自回归生成相结合的训练策略，以在更长预测步长上保持稳定性。

\section*{致谢}"""

if target in content:
    content = content.replace(target, replacement)
    print('Found and replaced')
else:
    print('Target not found')
    # Try to find a smaller pattern
    if '\\section*{致谢}' in content:
        print('Found 致谢 section')
        # Find the paragraph before it
        idx = content.find('\\section*{致谢}')
        print(f'致谢 at position {idx}')
        # Look backwards to find the innovation points
        search_start = max(0, idx - 2000)
        recent = content[search_start:idx]
        print(f'Content before 致谢 (last 500 chars): {recent[-500:]}')

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)