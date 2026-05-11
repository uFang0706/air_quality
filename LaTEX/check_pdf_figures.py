# -*- coding: utf-8 -*-
"""
Check PDF pages and their text content to verify correct pages
"""
import fitz
import os
import sys

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'

papers = {
    'dcrnn_paper.pdf': 'DCRNN',
    'stgcn_paper.pdf': 'STGCN',
    'transformer_paper.pdf': 'Transformer',
    'graphwavenet_paper.pdf': 'Graph WaveNet',
    'lstm_paper.pdf': 'LSTM',
}

for pdf_file, name in papers.items():
    pdf_path = os.path.join(output_dir, pdf_file)
    if not os.path.exists(pdf_path):
        print(f"=== {name}: PDF not found ===")
        continue

    doc = fitz.open(pdf_path)
    print(f"\n=== {name} ({pdf_file}): {len(doc)} pages ===")

    for page_num in range(min(15, len(doc))):
        page = doc[page_num]
        text = page.get_text()
        if 'Figure 1' in text or 'Figure 2' in text or 'Fig. 1' in text or 'Fig. 2' in text:
            lines = text.split('\n')
            for line in lines:
                if 'Fig' in line or 'Figure' in line:
                    line_clean = line.strip()
                    if len(line_clean) > 0:
                        print(f"  Page {page_num}: {line_clean[:120]}")

    doc.close()