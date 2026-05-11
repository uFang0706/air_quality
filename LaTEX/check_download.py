# -*- coding: utf-8 -*-
import urllib.request
import ssl
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

# Check existing files
print("=== Current PDF files ===")
for f in os.listdir(output_dir):
    if f.endswith('.pdf'):
        size = os.path.getsize(os.path.join(output_dir, f))
        print(f'{f}: {size/1024/1024:.2f} MB')

# Download missing ones
print("\n=== Downloading missing files ===")
papers = {
    'transformer_paper.pdf': 'https://arxiv.org/pdf/1706.03762',
    'lstm_paper.pdf': 'https://people.idsia.ch/~juergen/lstm1997-2024head.pdf',
    'graphwavenet_paper.pdf': 'https://arxiv.org/pdf/1910.08285',
}

for filename, url in papers.items():
    filepath = os.path.join(output_dir, filename)
    if os.path.exists(filepath) and os.path.getsize(filepath) > 1000000:
        print(f'{filename}: already exists, skipping')
        continue

    print(f'Downloading {filename}...')
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
        r = opener.open(req, timeout=120)
        data = r.read()
        with open(filepath, 'wb') as f:
            f.write(data)
        print(f'  Saved: {len(data)/1024/1024:.2f} MB')
    except Exception as e:
        print(f'  ERROR: {e}')

print("\n=== Final state ===")
for f in os.listdir(output_dir):
    if f.endswith('.pdf'):
        size = os.path.getsize(os.path.join(output_dir, f))
        print(f'{f}: {size/1024/1024:.2f} MB')