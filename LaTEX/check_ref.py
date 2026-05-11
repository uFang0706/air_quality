# -*- coding: utf-8 -*-

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'

with open(filepath, 'rb') as f:
    content = f.read()

# Find line 501 context
lines = content.split(b'\n')
print(f"Total lines: {len(lines)}")

# Check around line 501 (0-indexed: 500)
for i in [499, 500, 501, 502]:
    if i < len(lines):
        line = lines[i]
        if b'\\r\\ref' in line or b'\r\\ref' in line:
            print(f"Line {i+1} contains \\r\\ref!")
            print(f"  Raw: {line[:100]}")