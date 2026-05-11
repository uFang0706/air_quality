# -*- coding: utf-8 -*-
"""
1. Add architecture figure to GraphPromptFormer section
2. Merge sections 5-6 into Methodology
3. Reorganize section 7
"""

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Add architecture figure after GraphPromptFormer description
old_gp_text = """\subsection{GraphPromptFormer（\texttt{scripts/stage\_c\_graphprompt\_train.py}）}

GraphPromptFormer是一个集成了多种先进技术的模型。在时间部分，每个站点的序列通过TransformerEncoder进行处理，可选地加入prompt前缀和位置编码。在空间部分，采用自适应邻接（\texttt{AdaptiveGraph}，类似可学习\(E_1E_2^\top\)加Top-(k)稀疏化）与弱图进行凸组合：\(A = \alpha A_{\text{weak}} + (1-\alpha)A_{\text{adp}}\)。传播部分通过\texttt{MixProp}模块进行\(K\)步图上的多阶信息传播，再进行残差融合。多步部分为每个预测步注入不同的可学习嵌入（\texttt{step\_emb}），delta头的输出加在base（即输入窗口的最后一个时刻的目标）上。

这种设计的核心思想包括：弱图\(A_{\text{weak}}\)作为保守先验，提供基础的跨站传播路径，稳定训练初期的自适应图学习；自适应图\(A_{\text{adp}}\)通过可学习的节点嵌入计算节点间相似度，增强表达能力；凸融合\(A=\alpha A_{\text{weak}}+(1-\alpha)A_{\text{adp}}\)在稳健性与表达力之间取得折中；MixProp多阶传播同时捕捉近邻和远邻的间接影响；残差头加步嵌入让模型只需学习"偏离持久性预测的修正值"，并为不同预测步提供差异化偏置。该模型通常作为与方案B对照的强时空模型。"""

new_gp_text = """\subsection{GraphPromptFormer（\texttt{scripts/stage\_c\_graphprompt\_train.py}）}

GraphPromptFormer是一个集成了多种先进技术的模型。在时间部分，每个站点的序列通过TransformerEncoder进行处理，可选地加入prompt前缀和位置编码。在空间部分，采用自适应邻接（\texttt{AdaptiveGraph}，类似可学习\(E_1E_2^\top\)加Top-(k)稀疏化）与弱图进行凸组合：\(A = \alpha A_{\text{weak}} + (1-\alpha)A_{\text{adp}}\)。传播部分通过\texttt{MixProp}模块进行\(K\)步图上的多阶信息传播，再进行残差融合。多步部分为每个预测步注入不同的可学习嵌入（\texttt{step\_emb}），delta头的输出加在base（即输入窗口的最后一个时刻的目标）上。

这种设计的核心思想包括：弱图\(A_{\text{weak}}\)作为保守先验，提供基础的跨站传播路径，稳定训练初期的自适应图学习；自适应图\(A_{\text{adp}}\)通过可学习的节点嵌入计算节点间相似度，增强表达能力；凸融合\(A=\alpha A_{\text{weak}}+(1-\alpha)A_{\text{adp}}\)在稳健性与表达力之间取得折中；MixProp多阶传播同时捕捉近邻和远邻的间接影响；残差头加步嵌入让模型只需学习"偏离持久性预测的修正值"，并为不同预测步提供差异化偏置。该模型通常作为与方案B对照的强时空模型。

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.9\linewidth]{picture/fig_graphprompt_architecture.png}
  \caption{图13. GraphPromptFormer整体架构图。输入为多站点时间序列$X \in \mathbb{R}^{N \times L \times F}$，依次经过时间Transformer编码器、自适应-弱图融合空间学习器、MixProp多阶传播模块，最终通过残差头输出预测增量$\Delta$。}
  \label{fig:graphprompt-architecture}
\end{figure}

图\ref{fig:graphprompt-architecture}展示了GraphPromptFormer的整体架构。模型接收多站点时间序列输入，经过嵌入层后并行通过$N$个站点级的时间Transformer编码器；空间部分首先分别构建弱图和自适应图，再通过凸组合得到融合邻接矩阵，经MixProp多阶传播后与时间特征融合；最后通过残差预测头输出相对于持久性预测的修正量。"""

content = content.replace(old_gp_text, new_gp_text)

# 2. Rename section 5 and 6 to Methodology
old_methods_section = """\section{多站点数据管道（方案B及以后共用）}"""
content = content.replace(old_methods_section, """\section{方法论}

\subsection{问题定义}

给定$N$个监测站点的历史观测数据，多变量时空预测任务定义为：在时刻$t$，给定回看窗口$L$内的所有站点特征序列$\{X_{t-L+1}, ..., X_t\} \in \mathbb{R}^{N \times L \times F}$，预测未来$H$步的空气质量目标变量$\{Y_{t+1}, ..., Y_{t+H}\} \in \mathbb{R}^{N \times H}$。其中$X$包含污染物浓度和气象特征，$Y$通常为PM2.5或AQI。

\subsection{数据预处理与评估协议}

\subsubsection{面板数据构建与缺失值处理}
本文采用保留非完全交集时间点的面板数据构建策略（\texttt{build\_station\_panel}），以最大化可用数据。缺失值不进行插补，而是在损失函数中通过掩码机制处理。

\subsubsection{特征工程与标准化}
特征包括原始污染物浓度、时间特征（小时、周第几天）和缺失指示通道。按站点进行Z-score标准化，确保跨站点尺度可比。

\subsubsection{空间弱先验图构建}
基于行政归属（城市/邦）构建邻接矩阵$A_{\text{weak}}$，并进行归一化处理，作为空间结构的先验约束。

\subsubsection{损失函数与评估指标}
采用掩码MSE损失函数：\(\mathcal{L} = \frac{1}{\sum_{i,j} m_{ij}} \sum_{i,j} m_{ij} (y_{ij} - \hat{y}_{ij})^2\)，其中$m$为缺失掩码。评估指标包括RMSE和MAE（反标准化后）。""")

old_method_main = """\section{方法主线：分方案设计与优化动机}"""
content = content.replace(old_method_main, """\subsection{对比方法}

\subsubsection{统计基线}
持久性模型（Persistence）预测未来值等于当前值；日周期基线（Diurnal）使用24小时前的同时刻值；周周期基线（Weekly）使用168小时前的同时刻值。

\subsubsection{深度学习模型}
\textbf{方案B (GCN+GRU)}：两层GCN在归一化邻接矩阵上进行空间聚合，GRU处理时间动态，残差头输出增量预测。\textbf{方案C (AirFormerLite)}：时空分离的Transformer架构，时间维和空间维分别应用注意力机制。\textbf{方案C+ (Prompt+Memory)}：在方案C基础上增加缺失指示通道、Prompt tokens和Memory tokens。\textbf{GraphPromptFormer}：融合自适应图、弱图凸组合、MixProp多阶传播和残差多步预测头。

\section{实验与结果}

\subsection{实验设置}""")

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done - merged sections and added architecture figure')