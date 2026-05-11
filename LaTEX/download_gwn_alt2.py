# -*- coding: utf-8 -*-
"""
Try alternative sources for Graph WaveNet paper
"""
import requests
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'
pdf_path = os.path.join(output_dir, 'graphwavenet_paper.pdf')

urls_to_try = [
    ("https://raw.githubusercontent.com/nnzhan/Graph-WaveNet/master/GraphWaveNet.pdf", "GitHub raw"),
    ("https://www.ijcai.org/proceedings/2019/0209.pdf", "IJCAI 2019"),
    ("https://arxiv.org/e-print/1908.02557", "arXiv e-print"),
]

session = requests.Session()

for url, desc in urls_to_try:
    print(f"\nTrying {desc}: {url}")
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        }
        response = session.get(url, headers=headers, timeout=120, allow_redirects=True)

        print(f"  Status: {response.status_code}")
        print(f"  Content-Type: {response.headers.get('Content-Type', 'unknown')}")
        print(f"  Content-Length: {len(response.content)/1024:.1f} KB")

        if response.status_code == 200:
            if response.content[:4] == b'%PDF':
                with open(pdf_path, 'wb') as f:
                    f.write(response.content)

                import fitz
                doc = fitz.open(pdf_path)
                page = doc[0]
                text = page.get_text()
                if 'Graph' in text or 'WaveNet' in text or 'Wu' in text:
                    print(f"  SUCCESS: Graph WaveNet paper found!")
                    doc.close()
                    break
                else:
                    print(f"  Not Graph WaveNet, trying next...")
                    print(f"  Preview: {text[:200]}")
                doc.close()
            else:
                print(f"  Not a PDF")
    except Exception as e:
        print(f"  Error: {e}")