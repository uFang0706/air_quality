# -*- coding: utf-8 -*-
"""
Remove duplicated scheme descriptions from after the experiment section
"""

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Find line numbers to remove
# We want to remove from "\subsection{方案A：单城市..." to before "\section{统计基线与评估协议}"
start_remove = None
end_remove = None

for i, line in enumerate(lines):
    if 'subsection{方案A：单城市、日序列' in line:
        start_remove = i
    if start_remove is not None and '\\section{统计基线与评估协议}' in line:
        end_remove = i
        break

print(f"Removing lines {start_remove+1} to {end_remove}")

# Remove the lines
new_lines = lines[:start_remove] + lines[end_remove:]

with open(filepath, 'w', encoding='utf-8') as f:
    f.writelines(new_lines)

print('Done')