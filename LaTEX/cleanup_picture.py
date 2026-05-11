# -*- coding: utf-8 -*-
"""
Remove architecture figure references and clean up picture folder
"""
import os

filepath = r'd:\works\Air_quality_in_data\LaTEX\main.tex'
picture_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'

# Read main.tex
with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# Remove the graphwavenet figure block from main.tex
import re

# Pattern to match the graphwavenet figure environment
pattern = r'\\begin\{figure\}\[htbp\].*?\\label\{fig:graphwavenet-adp\}.*?\\end\{figure\}'

# Find and remove it
content = re.sub(pattern, '', content, flags=re.DOTALL)
print("Removed Graph WaveNet figure from main.tex")

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print("Done removing figure reference!")

# Now list what should be in picture folder (only actual figure images, not PDFs)
print("\n=== Picture folder contents ===")
keep_extensions = ('.png', '.jpg', '.jpeg')
remove_files = []

for f in os.listdir(picture_dir):
    ext = os.path.splitext(f)[1].lower()
    if ext not in keep_extensions and f.endswith('.pdf'):
        remove_files.append(f)

print(f"\nPDF files to remove ({len(remove_files)}):")
for f in remove_files:
    size = os.path.getsize(os.path.join(picture_dir, f))
    print(f"  {f}: {size/1024:.1f} KB")

print(f"\nImage files to keep:")
for f in os.listdir(picture_dir):
    ext = os.path.splitext(f)[1].lower()
    if ext in keep_extensions:
        size = os.path.getsize(os.path.join(picture_dir, f))
        print(f"  {f}: {size/1024:.1f} KB")