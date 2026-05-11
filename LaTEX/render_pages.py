# -*- coding: utf-8 -*-
"""
Extract architecture figures by rendering PDF pages to images
"""
import fitz  # PyMuPDF
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'

def render_page_to_image(pdf_path, page_num, output_name, zoom=2.0):
    """Render PDF page to image at specified zoom level"""
    doc = fitz.open(pdf_path)
    page = doc[page_num]

    # Calculate zoom to get good resolution
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)

    output_path = os.path.join(output_dir, output_name)
    pix.save(output_path)

    print(f"Rendered {pdf_path} page {page_num} -> {output_path} ({pix.width}x{pix.height})")
    doc.close()
    return output_path

def find_figure_page(doc, search_text):
    """Find the page containing a specific figure"""
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        if search_text.lower() in text.lower():
            return page_num
    return None

print("=== Rendering PDF pages to images ===\n")

# Define figures to extract with page numbers known to contain the figures
# (page 0-indexed from PDF)
figures = [
    ('dcrnn_paper.pdf', 3, 'fig_dcrnn_system.png'),      # DCRNN Figure 2 (system architecture)
    ('stgcn_paper.pdf', 1, 'fig_stgcn_architecture.png'), # STGCN Figure 2
    ('transformer_paper.pdf', 2, 'fig_transformer_full.png'), # Transformer Figure 1
    ('graphwavenet_paper.pdf', 4, 'fig_graphwavenet_full.png'), # Graph WaveNet
    ('lstm_paper.pdf', 0, 'fig_lstm_full.png'),          # LSTM cell
]

for pdf_file, page_num, output_name in figures:
    pdf_path = os.path.join(output_dir, pdf_file)
    if os.path.exists(pdf_path):
        try:
            render_page_to_image(pdf_path, page_num, output_name, zoom=2.5)
        except Exception as e:
            print(f"Error rendering {pdf_file} page {page_num}: {e}")
    else:
        print(f"PDF not found: {pdf_path}")

print("\n=== Done ===")

# List extracted images
print("\nExtracted images:")
for f in os.listdir(output_dir):
    if f.startswith('fig_') and (f.endswith('.png') or f.endswith('.jpg')):
        size = os.path.getsize(os.path.join(output_dir, f))
        print(f"  {f}: {size/1024:.1f} KB")