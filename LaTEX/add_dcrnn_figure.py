# -*- coding: utf-8 -*-
"""
Add DCRNN figure to main.tex at correct position
"""
import re

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# Find the exact position after DCRNN sentence
search = '扩散卷积循环神经网络（DCRNN）率先将扩散卷积引入时空预测，通过双向随机游走捕获空间依赖，同时使用序列到序列架构处理时间动态。'

idx = content.find(search)
if idx != -1:
    insert_pos = idx + len(search)
    dcrnn_figure = '''
\\begin{figure}[htbp]
  \\centering
  \\includegraphics[width=0.85\\linewidth]{picture/fig_dcrnn_system.png}
  \\caption{图X. DCRNN系统架构图~\\cite{Li2018DCRNN}。编码器-解码器结构结合扩散卷积捕获时空依赖。}
  \\label{fig:dcrnn-arch}
\\end{figure}
'''
    content = content[:insert_pos] + dcrnn_figure + content[insert_pos:]
    print(f"Inserted DCRNN figure at position {insert_pos}")
else:
    print("Could not find DCRNN insertion point")

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print("Done!")