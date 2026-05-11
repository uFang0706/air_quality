# -*- coding: utf-8 -*-
"""
Download Graph WaveNet paper from alternative source
"""
import urllib.request
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'
pdf_path = os.path.join(output_dir, 'graphwavenet_paper.pdf')

# Try alternative sources
urls = [
    ("https://arxiv.org/pdf/1908.02557v1.pdf", "arXiv v1"),
    ("https://proceedings.neurips.cc/paper_files/v2019/wu19d/wu19d.pdf", "NeurIPS 2019"),
]

for url, desc in urls:
    print(f"Trying {desc}...")
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=90) as response:
            content = response.read()
            if content[:4] == b'%PDF' and len(content) > 100000:
                with open(pdf_path, 'wb') as f:
                    f.write(content)
                size = os.path.getsize(pdf_path)
                print(f"  Downloaded {size/1024:.1f} KB")

                import fitz
                doc = fitz.open(pdf_path)
                page = doc[0]
                text = page.get_text()
                if 'Graph' in text or 'Wave' in text or 'Wu' in text:
                    print(f"  SUCCESS: Verified Graph WaveNet paper!")
                    doc.close()
                    break
                else:
                    print(f"  Warning: Content may not be correct")
                    print(f"  Preview: {text[:300]}")
                doc.close()
    except Exception as e:
        print(f"  Error: {e}")