# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'rb') as f:
    content = f.read()

# Replace the specific corrupted pattern with correct one
content = content.replace(
    b'\xe6\x9d\xbf\xe5\x9b\xbe\n\ref{fig:',
    b'\xe6\x9d\xbf\xe5\x9b\xbe\ref{fig:'
)
content = content.replace(
    b'\xe5\x9b\xbe\n\ref{fig:',
    b'\xe5\x9b\xbe\ref{fig:'
)

with open(filepath, 'wb') as f:
    f.write(content)

print('Done')