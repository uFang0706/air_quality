# -*- coding: utf-8 -*-
"""
Extract architecture figures from downloaded papers
"""
import fitz  # PyMuPDF
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'

def extract_figure(pdf_path, page_num, search_text, output_name):
    """Extract figure from PDF page"""
    doc = fitz.open(pdf_path)
    page = doc[page_num]

    # Get all images on the page
    image_list = page.get_images()

    print(f"Processing {pdf_path} page {page_num}: {len(image_list)} images found")

    if not image_list:
        return None

    # Try to find the figure by searching for text near it
    text_dict = page.get_text("dict")
    blocks = text_dict.get("blocks", [])

    # For now, just extract the first/largest image
    for img_index, img in enumerate(image_list):
        xref = img[0]
        pix = fitz.Pixmap(doc, xref)

        if pix.width > 200 and pix.height > 200:  # Filter small images
            output_path = os.path.join(output_dir, output_name)
            if pix.n - pix.alpha < 4:  # RGB or Grayscale
                pix.save(output_path)
            else:  # CMYK, convert to RGB
                pix = fitz.Pixmap(fitz.csRGB, pix)
                pix.save(output_path)

            print(f"  Extracted: {output_path} ({pix.width}x{pix.height})")
            doc.close()
            return output_path

    doc.close()
    return None

# Define figures to extract
# Format: (pdf_file, page_number, search_text_placeholder, output_name)
figures = [
    ('dcrnn_paper.pdf', 3, 'Figure 2', 'fig_dcrnn_architecture.png'),
    ('stgcn_paper.pdf', 1, 'Figure 2', 'fig_stgcn_architecture.png'),
    ('transformer_paper.pdf', 2, 'Figure 1', 'fig_transformer_architecture.png'),
    ('graphwavenet_paper.pdf', 4, 'Figure 2', 'fig_graphwavenet_adaptive.png'),
]

# LSTM is special - it's a small paper, we'll need to find the cell diagram
lstm_figures = [
    ('lstm_paper.pdf', 0, 'Figure', 'fig_lstm_cell.png'),
]

print("=== Extracting architecture figures ===\n")

for pdf_file, page_num, search, output_name in figures:
    pdf_path = os.path.join(output_dir, pdf_file)
    if os.path.exists(pdf_path):
        extract_figure(pdf_path, page_num, search, output_name)
    else:
        print(f"PDF not found: {pdf_path}")

print("\n=== LSTM Figure ===")
lstm_path = os.path.join(output_dir, 'lstm_paper.pdf')
if os.path.exists(lstm_path):
    extract_figure(lstm_path, 0, 'Figure', 'fig_lstm_cell.png')
    extract_figure(lstm_path, 1, 'Figure', 'fig_lstm_cell_p2.png')

print("\n=== Done ===")

# List extracted images
print("\nExtracted images:")
for f in os.listdir(output_dir):
    if f.startswith('fig_') and f.endswith('.png'):
        size = os.path.getsize(os.path.join(output_dir, f))
        print(f"  {f}: {size/1024:.1f} KB")