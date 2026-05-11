# -*- coding: utf-8 -*-
"""
将第3节从表格形式改为叙事性Related Work结构
"""

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# Find section 3 and replace its content
old_section3_start = '\\section{方法来源、与文献关系及改进逻辑}'
old_section3_end = '\\section{方案A：单站基线与Notebook现状分析}'

# Find positions
start_idx = content.find(old_section3_start)
end_idx = content.find(old_section3_end)

if start_idx == -1 or end_idx == -1:
    print(f"Could not find sections. start={start_idx}, end={end_idx}")
    exit(1)

new_section3 = r"""\section{相关工作}

\subsection{空气质量预测方法}

空气质量预测方法经历了从统计模型到深度学习的演进。早期的研究主要依赖自回归积分滑动平均模型（ARIMA）及其变体，这类方法在单站点、短时预测上表现稳定，但难以捕捉多变量之间的非线性依赖关系。随后，梯度提升树（XGBoost）和随机森林等机器学习方法凭借其对缺失值的鲁棒性和高效的训练速度，成为Kaggle等竞赛平台上的主流方法。然而，这些方法本质上仍是静态模型，难以建模污染物浓度的时间动态特性。

近年来，深度序列模型，特别是长短期记忆网络（LSTM）和Transformer，在时间序列预测领域取得了显著进展。LSTM通过门控机制有效缓解了梯度消失问题，能够学习长程依赖；Transformer则通过自注意力机制并行捕获任意位置的依赖关系。然而，这些单站点模型未能利用站点间的空间信息，对于需要多站点协同预测的任务存在明显不足。

\subsection{时空图神经网络 (STGNN)}

多站点空气质量预测的核心挑战在于建模站点间的空间依赖关系。时空图神经网络（STGNN）通过将图结构引入深度学习框架，为这一问题提供了统一解决方案。

扩散卷积循环神经网络（DCRNN）率先将扩散卷积引入时空预测，通过双向随机游走捕获空间依赖，同时使用序列到序列架构处理时间动态。时空图卷积网络（STGCN）则采用谱域图卷积的时空分离架构，通过一阶切比雪夫多项式近似简化计算。Graph WaveNet进一步提出了自适应邻接矩阵学习机制，使模型能够在缺乏先验图结构时从数据中自动学习空间依赖。时空多图神经网络（MTGNN）则通过图学习模块和滑动卷积操作处理多尺度空间交互。

然而，这些方法通常假设传感器之间的邻接关系是可靠且静态的（如基于道路网或距离阈值）。当图结构信息薄弱或包含噪声时（如本文中仅基于行政归属的弱图），这些方法的性能会受到显著限制。此外，大多数STGNN方法假设训练数据相对完整，对于存在大量缺失标签的面板数据（如空气质量监测网络），直接应用这些方法会遇到训练不稳定的问题。

\subsection{自适应图与Prompt学习}

针对图结构信息薄弱的问题，研究者提出了自适应邻接学习机制。Graph WaveNet通过可学习的节点嵌入矩阵 $E_1$ 和 $E_2$，用 $E_1 E_2^\top$ 近似数据驱动的邻接关系，并结合Top-(k)稀疏化保证计算效率。MTGNN则通过图学习模块自适应地融合多阶邻域信息。

为增强模型对缺失数据的鲁棒性，Prompt和Memory机制被引入时间序列预测。可学习的前缀提示（Prompt tokens）能够为模型提供任务相关的上下文信息，而外部记忆模块则可以存储历史关键信息，帮助模型处理长程依赖和缺失模式。

本文提出的GraphPromptFormer正是在这一技术演进背景下，针对弱图和高缺失的特定场景，集成并改进了上述多个模块：采用行政弱图作为空间先验的基准，通过自适应图学习补充缺失的图结构信息，利用多阶传播（MixProp）建模跨站点的间接传输效应，并引入残差多步预测头降低优化难度。

\subsection{本文工作的定位}

本文并非提出全新的网络架构或理论突破，而是将已有研究验证过的时空预测组件集成到同一套数据与评估协议中。通过系统性的方案对比实验，本文旨在回答以下问题：在"印度多站点、数据大量缺失、图先验信息很弱"的现实约束下，哪些归纳偏置有效？哪些需要依靠学习到的图结构来补充？在进行多步预测时如何避免被简单基线所误导？

本文的贡献在于：（1）提供了一个面向弱图和大规模缺失数据的可复现时空预测框架；（2）明确了各模块与经典文献的继承关系；（3）通过严格的评估协议量化了深度模型相对于强基线的实际增益。

\section{方案A：单站基线与Notebook现状分析}"""

content = content[:start_idx] + new_section3 + content[end_idx:]

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done')