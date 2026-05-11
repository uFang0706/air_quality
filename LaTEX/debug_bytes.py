# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'rb') as f:
    content = f.read()

# Find and show the context around the corruption
search = b'\xe5\x9b\xbe\n\ref'
idx = content.find(search)
if idx != -1:
    print(f"Found at {idx}")
    print("Context:", content[idx-20:idx+50])
else:
    print("Pattern not found")
    # Try to find any newline before \ref
    search2 = b'\n\ref'
    idx2 = content.find(search2)
    if idx2 != -1:
        print(f"Found newline+ref at {idx2}")
        print("Context:", content[idx2-50:idx2+50])