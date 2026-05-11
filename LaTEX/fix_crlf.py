# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'rb') as f:
    content = f.read()

# Fix the CRLF issue - replace \r\n\ref with just \ref
content = content.replace(b'\xe5\x9b\xbe\r\n\\ref', b'\xe5\x9b\xbe\\ref')

with open(filepath, 'wb') as f:
    f.write(content)

print('Done')