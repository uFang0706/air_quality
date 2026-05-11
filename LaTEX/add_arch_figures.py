# -*- coding: utf-8 -*-
"""
Add architecture figures to main.tex at appropriate positions
"""
import re

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Convert back to content for finding positions
content = ''.join(lines)

# Insertion positions (we'll track line numbers)
insertions = []

# LSTM figure - insert after "LSTM通过门控机制有效缓解了梯度消失问题"
search1 = 'LSTM通过门控机制有效缓解了梯度消失问题，能够学习长程依赖；'
idx1 = content.find(search1)
if idx1 != -1:
    insertions.append((idx1 + len(search1), 'lstm'))
    print(f"Found LSTM position at char {idx1}")
else:
    print("Could not find LSTM insertion point")

# Transformer figure - insert after "Transformer则通过自注意力机制并行捕获任意位置的依赖关系"
search2 = 'Transformer则通过自注意力机制并行捕获任意位置的依赖关系。然而，这些单站点模型未能利用站点间的空间信息'
idx2 = content.find(search2)
if idx2 != -1:
    insertions.append((idx2 + len(search2), 'transformer'))
    print(f"Found Transformer position at char {idx2}")
else:
    print("Could not find Transformer insertion point")

# DCRNN figure
search3 = 'DCRNN率先将扩散卷积引入时空预测，通过双向随机游走捕获空间依赖'
idx3 = content.find(search3)
if idx3 != -1:
    insertions.append((idx3 + len(search3), 'dcrnn'))
    print(f"Found DCRNN position at char {idx3}")
else:
    print("Could not find DCRNN insertion point")

# STGCN figure
search4 = '时空图卷积网络（STGCN）则采用谱域图卷积的时空分离架构，通过一阶切比雪夫多项式近似简化计算'
idx4 = content.find(search4)
if idx4 != -1:
    insertions.append((idx4 + len(search4), 'stgcn'))
    print(f"Found STGCN position at char {idx4}")
else:
    print("Could not find STGCN insertion point")

# Graph WaveNet figure
search5 = 'Graph WaveNet进一步提出了自适应邻接矩阵学习机制，使模型能够在缺乏先验图结构时从数据中自动学习空间依赖'
idx5 = content.find(search5)
if idx5 != -1:
    insertions.append((idx5 + len(search5), 'graphwavenet'))
    print(f"Found Graph WaveNet position at char {idx5}")
else:
    print("Could not find Graph WaveNet insertion point")

# Sort by position in reverse order (insert from end to beginning)
insertions.sort(key=lambda x: x[0], reverse=True)

# Figure LaTeX blocks
figures = {
    'lstm': '''
\\begin{figure}[htbp]
  \\centering
  \\includegraphics[width=0.7\\linewidth]{picture/fig_lstm_full.png}
  \\caption{图X. LSTM记忆单元结构图~\\cite{Hochreiter1997}。展示了输入门、遗忘门、输出门以及细胞状态的更新机制。}
  \\label{fig:lstm-cell}
\\end{figure}
''',
    'transformer': '''
\\begin{figure}[htbp]
  \\centering
  \\includegraphics[width=0.8\\linewidth]{picture/fig_transformer_full.png}
  \\caption{图X. Transformer编码器架构图~\\cite{Vaswani2017}。展示了多头自注意力层和前馈网络的堆叠结构。}
  \\label{fig:transformer-arch}
\\end{figure}
''',
    'dcrnn': '''
\\begin{figure}[htbp]
  \\centering
  \\includegraphics[width=0.85\\linewidth]{picture/fig_dcrnn_system.png}
  \\caption{图X. DCRNN系统架构图~\\cite{Li2018DCRNN}。编码器-解码器结构结合扩散卷积捕获时空依赖。}
  \\label{fig:dcrnn-arch}
\\end{figure}
''',
    'stgcn': '''
\\begin{figure}[htbp]
  \\centering
  \\includegraphics[width=0.85\\linewidth]{picture/fig_stgcn_architecture.png}
  \\caption{图X. STGCN时空图卷积网络架构图~\\cite{Yu2018STGCN}。时空卷积块通过门控时间卷积和空间图卷积的结合实现时空建模。}
  \\label{fig:stgcn-arch}
\\end{figure}
''',
    'graphwavenet': '''
\\begin{figure}[htbp]
  \\centering
  \\includegraphics[width=0.85\\linewidth]{picture/fig_graphwavenet_full.png}
  \\caption{图X. Graph WaveNet自适应邻接矩阵构建~\\cite{Wu2019GraphWaveNet}。通过节点嵌入E1和E2的乘积学习自适应的邻接矩阵。}
  \\label{fig:graphwavenet-adp}
\\end{figure}
'''
}

# Insert figures
for pos, fig_type in insertions:
    content = content[:pos] + figures[fig_type] + content[pos:]
    print(f"Inserted {fig_type} figure at position {pos}")

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print("\nDone! Architecture figures added to main.tex")