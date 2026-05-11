# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'rb') as f:
    content = f.read()

# Replace tab+extbf{ with tab+\textbf{
content = content.replace(b'\x09extbf{', b'\x09\\textbf{')

with open(filepath, 'wb') as f:
    f.write(content)

print('Done')