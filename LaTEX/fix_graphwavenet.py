# -*- coding: utf-8 -*-
"""
Render Graph WaveNet pages to find correct figure
"""
import fitz
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'

# Find pages with "Figure 2" in Graph WaveNet
doc = fitz.open(os.path.join(output_dir, 'graphwavenet_paper.pdf'))

for i in range(min(12, len(doc))):
    text = doc[i].get_text()
    if 'Figure 2' in text:
        print(f"Page {i} has Figure 2")

        # Show what the figure is about
        lines = [l.strip() for l in text.split('\n') if l.strip() and len(l.strip()) > 2]
        for line in lines:
            if 'Figure' in line or 'adaptive' in line.lower() or 'graph' in line.lower() or 'build' in line.lower():
                try:
                    print(f"  {line[:100]}")
                except:
                    pass
        break

doc.close()

# Render page 6 for Graph WaveNet architecture
doc = fitz.open(os.path.join(output_dir, 'graphwavenet_paper.pdf'))
page = doc[6]
mat = fitz.Matrix(2.5, 2.5)
pix = page.get_pixmap(matrix=mat)
output_path = os.path.join(output_dir, 'fig_graphwavenet_full.png')
pix.save(output_path)
doc.close()
size = os.path.getsize(output_path)
print(f"\nRendered page 6 as fig_graphwavenet_full.png: {size/1024:.1f} KB")