# -*- coding: utf-8 -*-
"""
Download correct Graph WaveNet paper
"""
import urllib.request
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'
pdf_path = os.path.join(output_dir, 'graphwavenet_paper.pdf')

# Graph WaveNet paper URL (from Wu et al. 2019)
# arXiv: https://arxiv.org/pdf/1908.02557.pdf
url = "https://arxiv.org/pdf/1908.02557.pdf"

print(f"Downloading Graph WaveNet paper from {url}...")

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}

req = urllib.request.Request(url, headers=headers)
with urllib.request.urlopen(req, timeout=60) as response:
    with open(pdf_path, 'wb') as f:
        f.write(response.read())

size = os.path.getsize(pdf_path)
print(f"Downloaded: {pdf_path} ({size/1024:.1f} KB)")

# Verify it's the correct paper
import fitz
doc = fitz.open(pdf_path)
page = doc[0]
text = page.get_text()
lines = [l.strip() for l in text.split('\n') if l.strip()][:5]
print("\nFirst lines of downloaded paper:")
for line in lines:
    print(f"  {line}")
doc.close()