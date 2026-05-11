# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# Fix remaining line breaks in ref commands
content = content.replace('（图\n\ref{fig:', r'（图\ref{fig:')
content = content.replace('（图\n\ref{fig:', r'（图\ref{fig:')

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print('Done')