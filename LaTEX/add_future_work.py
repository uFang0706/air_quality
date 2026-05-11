# -*- coding: utf-8 -*-
"""
Add Future Work section before Acknowledgements
"""

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

old_text = """\section*{致谢}
\addcontentsline{toc}{section}{致谢}

感谢《研究方法与前沿（智能)》课程提供的研究方法训练和文献阅读框架。本报告使用了公开的印度多站点空气质量数据集，并在本地完成了实验，深度学习框架为PyTorch。对时空预测和图神经网络领域的代表性工作（见参考文献）表示感谢。文责自负，本文的数值和图表均以所呈现的实验记录为准。"""

new_text = """\section{未来工作}

基于本文的探索，以下方向值得进一步研究：（1）\textbf{图结构的升级}——当前使用的行政弱图可考虑替换为基于地理距离或风场动力学的图结构，以更准确地建模污染物跨区域传输效应；（2）\textbf{峰值事件关注}——本文采用RMSE作为主要评价指标，未来可引入分位数损失或针对峰值污染事件的专项指标，以更好地服务于实际预警需求；（3）\textbf{端到端联合优化}——将图学习模块与时间预测模块进行联合训练，而非当前的两阶段方式，可能进一步提升模型性能；（4）\textbf{多步预测策略}——探索教师强制（teacher forcing）与自回归生成相结合的训练策略，以在更长预测步长上保持稳定性。

\section*{致谢}
\addcontentsline{toc}{section}{致谢}

感谢《研究方法与前沿（智能)》课程提供的研究方法训练和文献阅读框架。本报告使用了公开的印度多站点空气质量数据集，并在本地完成了实验，深度学习框架为PyTorch。对时空预测和图神经网络领域的代表性工作（见参考文献）表示感谢。文责自负，本文的数值和图表均以所呈现的实验记录为准。"""

content = content.replace(old_text, new_text)

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done - added Future Work section')