# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'rb') as f:
    content = f.read()

# Find line with 图 followed by newline then ref
search = b'\xe5\x9b\xbe\r\n\\ref'
idx = content.find(search)
if idx != -1:
    print(f"Found with CR at {idx}")
    print("Context:", content[idx-20:idx+60])

# Try with just newline
search2 = b'\xe5\x9b\xbe\n\\ref'
idx2 = content.find(search2)
if idx2 != -1:
    print(f"Found with just LF at {idx2}")
    print("Context:", content[idx2-20:idx2+60])