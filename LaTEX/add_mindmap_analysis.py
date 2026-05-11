# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

old_text = '''\\begin{figure}[htbp]
  \\centering
  \\includegraphics[width=\\linewidth]{picture/fig_mindmap_stage_pipeline.png}
  \\caption{方案递进关系：单城时序基线（A）→ 多站GCN+GRU（B）→ AirFormerLite（C）→ Prompt+Memory（C+）；方案B同时引出GraphPromptFormer（弱图与自适应图、MixProp、多步残差头）。}
  \\label{fig:mindmap-stage-pipeline}
\\end{figure}

\\subsection{方案A：单城市、日序列、多变量'''

new_text = '''\\begin{figure}[htbp]
  \\centering
  \\includegraphics[width=\\linewidth]{picture/fig_mindmap_stage_pipeline.png}
  \\caption{方案递进关系：单城时序基线（A）→ 多站GCN+GRU（B）→ AirFormerLite（C）→ Prompt+Memory（C+）；方案B同时引出GraphPromptFormer（弱图与自适应图、MixProp、多步残差头）。}
  \\label{fig:mindmap-stage-pipeline}
\\end{figure}

图\\ref{fig:mindmap-stage-pipeline}展示了本文方法的整体演进脉络。图的左侧从方案A出发，依次向右延伸至方案C+，体现了"单站→多站→更复杂时空交互"的设计思路。图的下方从方案B分叉，引出GraphPromptFormer这条并行分支，用于探索自适应图和多阶传播的可能性。

\textbf{如何阅读此图}：每个节点代表一个方案或模型变体，节点间的箭头表示"在前一阶段的基础上增加了什么"。方案A到C+是串行的递进关系（逐步增加模型复杂度），而GraphPromptFormer是在方案B的多站GCN+GRU基础上发展而来，与方案C/C+形成对照。图中标注了各方案的核心技术亮点，便于在后文中对照阅读。

\\subsection{方案A：单城市、日序列、多变量'''

content = content.replace(old_text, new_text)

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done')