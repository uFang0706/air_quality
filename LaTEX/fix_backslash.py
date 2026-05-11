# -*- coding: utf-8 -*-
import re

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# Fix corrupted patterns - the backslash before certain words is missing
content = content.replace('extbf{', r'\textbf{')
content = content.replace('ef{fig:', r'\ref{fig:')

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done')