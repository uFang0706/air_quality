# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'rb') as f:
    content = f.read()

# Fix \\r\ref -> \\ref
content = content.replace(b'\\r\\ref{', b'\\ref{')

with open(filepath, 'wb') as f:
    f.write(content)

print('Done')