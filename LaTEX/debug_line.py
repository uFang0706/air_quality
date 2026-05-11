# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Find the line with "不应该与其他数据域"
for i, line in enumerate(lines):
    if '不应该与其他数据域' in line:
        print(f"Line {i+1}: {repr(line)}")
        # Print next few lines
        for j in range(i+1, min(i+5, len(lines))):
            print(f"Line {j+1}: {repr(lines[j])}")
        break