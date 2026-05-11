# -*- coding: utf-8 -*-
"""
Render specific pages from PDFs that contain architecture figures
"""
import fitz
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'

def render_page(pdf_path, page_num, output_name, zoom=2.5):
    """Render a PDF page to image"""
    doc = fitz.open(pdf_path)
    page = doc[page_num]
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    output_path = os.path.join(output_dir, output_name)
    pix.save(output_path)
    doc.close()
    size = os.path.getsize(output_path)
    print(f"Rendered {output_name}: {pix.width}x{pix.height}, {size/1024:.1f} KB")

# DCRNN - Figure 2 is on page 3 (architecture/system diagram)
render_page(
    os.path.join(output_dir, 'dcrnn_paper.pdf'),
    3,
    'fig_dcrnn_system.png'
)

# STGCN - Need to find the architecture figure
doc = fitz.open(os.path.join(output_dir, 'stgcn_paper.pdf'))
print(f"\nSTGCN total pages: {len(doc)}")
for i in range(min(10, len(doc))):
    text = doc[i].get_text()
    if 'architecture' in text.lower() or 'framework' in text.lower():
        print(f"  Page {i}: contains 'architecture' or 'framework'")
doc.close()

# STGCN architecture figure - typically Figure 2 on page 4 or 5
render_page(
    os.path.join(output_dir, 'stgcn_paper.pdf'),
    4,
    'fig_stgcn_architecture.png'
)

# Transformer - Figure 1 in the original paper "Attention is All You Need"
doc = fitz.open(os.path.join(output_dir, 'transformer_paper.pdf'))
print(f"\nTransformer total pages: {len(doc)}")
for i in range(min(5, len(doc))):
    text = doc[i].get_text()
    if 'Figure 1' in text or 'architecture' in text.lower():
        print(f"  Page {i}: contains 'Figure 1' or 'architecture'")
doc.close()

# Transformer architecture is Figure 1, typically on page 3 or 4
render_page(
    os.path.join(output_dir, 'transformer_paper.pdf'),
    3,
    'fig_transformer_full.png'
)

# Graph WaveNet - Figure 2 shows the adaptive adjacency matrix
doc = fitz.open(os.path.join(output_dir, 'graphwavenet_paper.pdf'))
print(f"\nGraph WaveNet total pages: {len(doc)}")
for i in range(min(10, len(doc))):
    text = doc[i].get_text()
    if 'Figure 2' in text:
        print(f"  Page {i}: contains 'Figure 2'")
doc.close()

render_page(
    os.path.join(output_dir, 'graphwavenet_paper.pdf'),
    3,
    'fig_graphwavenet_full.png'
)

# LSTM - Figure in the original paper by Hochreiter & Schmidhuber
doc = fitz.open(os.path.join(output_dir, 'lstm_paper.pdf'))
print(f"\nLSTM total pages: {len(doc)}")
for i in range(min(20, len(doc))):
    text = doc[i].get_text()
    if 'Figure' in text and ('cell' in text.lower() or 'lstm' in text.lower()):
        print(f"  Page {i}: contains 'Figure' and 'cell' or 'LSTM'")
doc.close()

# LSTM architecture - typically page 3 or so (the cell diagram)
render_page(
    os.path.join(output_dir, 'lstm_paper.pdf'),
    3,
    'fig_lstm_full.png'
)

print("\nDone! Architecture figures re-rendered.")