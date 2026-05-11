import fitz
import os
import json

picture_dir = r"d:\works\Air_quality_in_data\LaTEX\picture"

papers = {
    "lstm_1997.pdf": {"name": "LSTM", "pages": []},
    "dcrnn_2018.pdf": {"name": "DCRNN", "pages": [2, 3]},
    "stgcn_2018.pdf": {"name": "STGCN", "pages": [1, 2]},
    "transformer_2017.pdf": {"name": "Transformer", "pages": [3, 4, 5, 6, 7]},
    "prefix_tuning_2021.pdf": {"name": "Prefix-Tuning", "pages": [3, 4, 5]},
    "graph_wavenet_2019.pdf": {"name": "Graph WaveNet", "pages": [1, 2, 3]},
}

for pdf_name, info in papers.items():
    pdf_path = os.path.join(picture_dir, pdf_name)
    if not os.path.exists(pdf_path):
        print(f"[SKIP] {pdf_name} not found")
        continue

    doc = fitz.open(pdf_path)
    print(f"\n=== {info['name']} ({pdf_name}) ===")
    print(f"Total pages: {len(doc)}")

    for page_num in info.get("pages", []):
        if page_num < len(doc):
            page = doc[page_num]
            text = page.get_text()
            print(f"  Page {page_num}: {len(text)} chars")

    doc.close()
