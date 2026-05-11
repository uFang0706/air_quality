# -*- coding: utf-8 -*-
"""
Add GraphPromptFormer architecture figure to methodology section
"""

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

old_text = """\textbf{GraphPromptFormer}：融合自适应图、弱图凸组合、MixProp多阶传播和残差多步预测头。

\section{实验与结果}"""

new_text = """\textbf{GraphPromptFormer}：融合自适应图、弱图凸组合、MixProp多阶传播和残差多步预测头。

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.9\linewidth]{picture/fig_graphprompt_architecture.png}
  \caption{图13. GraphPromptFormer整体架构图。输入为多站点时间序列$X \\in \\mathbb{R}^{N \\times L \\times F}$，依次经过时间Transformer编码器、自适应-弱图融合空间学习器、MixProp多阶传播模块，最终通过残差头输出预测增量。}
  \label{fig:graphprompt-architecture}
\end{figure}

图\ref{fig:graphprompt-architecture}展示了GraphPromptFormer的整体架构。模型接收多站点时间序列输入，经过嵌入层后并行通过$N$个站点级的时间Transformer编码器；空间部分首先分别构建弱图和自适应图，再通过凸组合得到融合邻接矩阵，经MixProp多阶传播后与时间特征融合；最后通过残差预测头输出相对于持久性预测的修正量。

\section{实验与结果}"""

content = content.replace(old_text, new_text)

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done - added architecture figure')