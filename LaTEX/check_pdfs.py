# -*- coding: utf-8 -*-
"""
Check actual content of all PDFs to identify them
"""
import fitz
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'

pdfs = [
    'dcrnn_paper.pdf',
    'stgcn_paper.pdf',
    'transformer_paper.pdf',
    'graphwavenet_paper.pdf',
    'lstm_paper.pdf',
]

for pdf_file in pdfs:
    pdf_path = os.path.join(output_dir, pdf_file)
    if not os.path.exists(pdf_path):
        print(f"{pdf_file}: NOT FOUND")
        continue

    doc = fitz.open(pdf_path)
    page = doc[0]
    text = page.get_text()

    # Get first few lines of text to identify the paper
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    title = ''
    for line in lines[:10]:
        if len(line) > 10:
            title = line
            break

    print(f"\n{pdf_file}:")
    print(f"  Title line: {title[:100]}")
    print(f"  Pages: {len(doc)}")

    doc.close()