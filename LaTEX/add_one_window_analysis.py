# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

old_text = '''\\begin{figure}[htbp]
  \\centering
  \\includegraphics[width=0.92\\linewidth]{picture/fig_methods_one_window.png}
  \\caption{单窗口、单站点：真实值与多方法多步预测对比。}
  \\label{fig:methods-one-window}
\\end{figure}

\\subsection{协议v1主结果'''

new_text = '''\\begin{figure}[htbp]
  \\centering
  \\includegraphics[width=0.92\\linewidth]{picture/fig_methods_one_window.png}
  \\caption{单窗口、单站点：真实值与多方法多步预测对比。}
  \\label{fig:methods-one-window}
\\end{figure}

图\\ref{fig:methods-one-window}选取了一个代表性测试窗口和站点（站点0），展示了24步（24小时）预测范围内各方法的表现差异。可以观察到：持久性基线基本复制了输入窗口最后一个时刻的值，在污染物浓度相对稳定时尚可，但面对升降趋势时几乎无能为力；日周期基线能够捕捉24小时周期性，但相位偏差会导致某些时刻误差较大；深度学习模型（方案B和GraphPromptFormer）在趋势跟踪上有明显改进，尤其是GraphPromptFormer在峰值附近的表现更为锐利；各方法的误差通常在前几步较小，随预测步长增加而累积，符合多步预测的一般规律。

\\subsection{协议v1主结果'''

content = content.replace(old_text, new_text)

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done')