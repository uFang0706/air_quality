# -*- coding: utf-8 -*-
"""
Find correct pages with figures in Graph WaveNet paper
"""
import fitz
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'

doc = fitz.open(os.path.join(output_dir, 'graphwavenet_paper.pdf'))

print(f"Graph WaveNet total pages: {len(doc)}")

# Search all pages for architecture-related figures
for i in range(len(doc)):
    text = doc[i].get_text()
    if 'Figure 1' in text or 'Figure 2' in text:
        # Find the caption
        lines = text.split('\n')
        for j, line in enumerate(lines):
            if 'Figure 1' in line or 'Figure 2' in line:
                caption = line.strip()
                # Check next few lines for more context
                context = ''
                for k in range(j+1, min(j+3, len(lines))):
                    if lines[k].strip():
                        context = lines[k].strip()[:80]
                        break
                print(f"Page {i}: {caption} {context}")

doc.close()