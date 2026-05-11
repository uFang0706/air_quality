# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'rb') as f:
    content = f.read()

# Replace multiple variations of corrupted \textbf
content = content.replace(b'\t extbf{', b'\t\\textbf{')
content = content.replace(b' extbf{', b'\\textbf{')

with open(filepath, 'wb') as f:
    f.write(content)

print('Done')