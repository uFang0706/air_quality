# -*- coding: utf-8 -*-
"""
彻底重组文档结构

目标结构：
1. 引言
2. 任务定义与评估方法
3. 相关工作
4. 方法论
5. 实验与结果
6. 统计基线与评估协议
7. 配套脚本与实验产物索引
8. 局限与可扩展方向
9. 结论
"""

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# The issue is that old 方案 descriptions are still in the document
# Let's identify the problematic section and remove/replace it

# Find where the old 方案A description starts after 实验与结果
marker_old_schemes = """\subsection{方案A：单城市、日序列、多变量（\texttt{scripts/stage\_a\_train.py}）}

方案A使用\texttt{city\_day.csv}文件，指定城市（默认德里），特征包括多种污染物和日期派生特征。模型对比了LSTM和TinyTransformer两种模型，其映射关系均为\([B,L,F] \to [B,H]\)。

该方案的作用是在不涉及空间图信息的前提下，建立一个"多变量时序+时间切分"的基线模型，便于与文献中的常见设定进行对照。需要注意的是，此方案使用的数据与多站点的\texttt{station\_*}管道不属于同一数据域，在论文中进行统一对比时，需要说明任务的差异或单独制表。

\subsection{方案B：多站点时空图神经网络(ST-GNN)（\texttt{scripts/stage\_b\_train.py}）}

方案B的实现为GCN+GRU模型。结构采用两层GCN在归一化邻接矩阵\(A_{\text{norm}}\)上进行空间聚合，加上GRU沿时间维度处理每个站点的序列，最后由线性层输出增量\(\Delta\)，并与输入窗口的最后一个时刻的目标相加得到最终预测。

选择GCN/GRU的原因在于：GCN可以在邻接图上进行邻居特征加权聚合，与空气污染在空间上的联动特性相符；GRU作为门控RNN，适合在相对较短的历史（如48小时）内学习趋势和均值回归的动力学特性。方案B的目标是验证"加入空间结构是否能超越统计基线"，因此选择GCN+GRU这种最小化结构以提高模型的可诊断性。

当前唯一可用的信息是行政层级，因此使用基于城市和邦的弱图作为空间先验。方案B的输出包括指标文件、训练loss曲线、预测曲线以及最优模型权重。

\subsection{方案C：AirFormerLite（\texttt{scripts/stage\_c\_train.py}）}

方案C实现了AirFormerLite模型，在特征和节点嵌入之后，依次通过按站点应用的时间维TransformerEncoder，以及在同一时间步上跨站点应用的空间TransformerEncoder，最后接预测头。这种设计用自注意力机制替代了固定图卷积的局部性假设，以捕捉更灵活的时空依赖关系。

\subsection{方案C+：Prompt + Memory（\texttt{scripts/stage\_c\_plus\_train.py}）}

方案C+在数据管道的基础上，增加了一个缺失指示通道，使模型能够显式地"看到"哪些位置曾经缺失。其结构在时间维度上前接一个可学习的Prompt，在空间维度上将Memory token与站点表征拼接后一同送入Transformer。

\subsection{GraphPromptFormer（\texttt{scripts/stage\_c\_graphprompt\_train.py}）}

GraphPromptFormer是一个集成了多种先进技术的模型。在时间部分，每个站点的序列通过TransformerEncoder进行处理。在空间部分，采用自适应邻接与弱图进行凸组合：\(A = \alpha A_{\text{weak}} + (1-\alpha)A_{\text{adp}}\)。传播部分通过MixProp模块进行\(K\)步图上的多阶信息传播。多步部分为每个预测步注入不同的可学习嵌入，delta头的输出加在base上。

这种设计的核心思想包括：弱图作为保守先验；自适应图增强表达能力；凸融合在稳健性与表达力之间取得折中；MixProp多阶传播捕捉间接影响；残差头加步嵌入降低优化难度。

\subsection{"从弱到强"的优化步骤清单}

以下是整个优化过程所采取的逐步递进策略，每一步都旨在解决特定的问题：

\begin{enumerate}
  \item 统一时间切分：首先固定时间切分索引，确保模型的任何性能提升都不是源于数据泄漏。
  \item 加入统计基线：引入持久性、日周期和周周期作为基线，为深度模型提供可解释的下限。
  \item 按站标准化加掩码损失：解决跨站点尺度差异和缺失值导致的训练不稳定性问题。
  \item 残差学习：将模型的学习目标从预测"绝对值"改为预测"相对于持久性的修正值"。
  \item 弱图空间聚合：将站点的元数据信息作为结构先验注入模型。
  \item 注意力空间交互：利用注意力机制让模型自主学习跨站交互模式。
  \item 缺失显式特征：将"缺失模式"本身作为可学习的信号输入模型。
  \item 自适应图加Top-(k)：使空间图结构可学习且保持稀疏。
  \item 多阶传播：将空间信息传播范围从一跳扩展到多跳。
\end{enumerate}

\subsection{与其他论文的对比分析}

由于实验条件差异，无法将本文结果与其他论文的数值进行直接对比。NeuroDDAF依赖风场数据，而本文数据集缺乏风场信息；STGATN验证了图注意力在污染物预测中的有效性，但未涉及自适应图学习和多阶传播的结合。本文贡献定位于"在弱图和大规模缺失条件下的可复现时空预测框架"。

\textbf{主表对应的随机种子}：主结果表使用的随机种子为42。

\section{统计基线与评估协议}"""

# Replace the old content with a cleaner version that references the methodology section
new_clean = """\section{统计基线与评估协议}"""

content = content.replace(marker_old_schemes, new_clean)

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done - removed duplicated scheme descriptions')