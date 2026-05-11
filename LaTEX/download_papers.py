import urllib.request
import os

picture_dir = r"d:\works\Air_quality_in_data\LaTEX\picture"

papers = [
    ("lstm_1997.pdf", "https://www.bioinf.jku.at/papers/1997_lstm.pdf"),
    ("dcrnn_2018.pdf", "https://arxiv.org/pdf/1707.01926.pdf"),
    ("stgcn_2018.pdf", "https://arxiv.org/pdf/1709.04875.pdf"),
    ("transformer_2017.pdf", "https://arxiv.org/pdf/1706.03762.pdf"),
    ("prefix_tuning_2021.pdf", "https://arxiv.org/pdf/2101.00190.pdf"),
    ("graph_wavenet_2019.pdf", "https://arxiv.org/pdf/1906.00121.pdf"),
]

for filename, url in papers:
    filepath = os.path.join(picture_dir, filename)
    if os.path.exists(filepath):
        print(f"[SKIP] {filename} already exists")
        continue
    print(f"[DOWNLOAD] {filename} from {url}")
    try:
        urllib.request.urlretrieve(url, filepath)
        print(f"[OK] {filename} saved")
    except Exception as e:
        print(f"[ERROR] {filename}: {e}")

print("Done!")
