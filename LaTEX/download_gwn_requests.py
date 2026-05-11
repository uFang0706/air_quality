# -*- coding: utf-8 -*-
"""
Try downloading Graph WaveNet with requests library
"""
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'
pdf_path = os.path.join(output_dir, 'graphwavenet_paper.pdf')

try:
    import requests
    print("Using requests library...")

    url = "https://arxiv.org/pdf/1908.02557.pdf"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
        'Accept-Encoding': 'gzip, deflate, br',
        'Connection': 'keep-alive',
    }

    session = requests.Session()
    # First visit arXiv to get cookies
    session.get('https://arxiv.org', headers=headers)

    # Now download the PDF
    response = session.get(url, headers=headers, timeout=120, stream=True)

    print(f"Response status: {response.status_code}")
    print(f"Content-Type: {response.headers.get('Content-Type')}")
    print(f"Content-Length: {response.headers.get('Content-Length', 'Unknown')}")

    if response.status_code == 200 and response.headers.get('Content-Type', '').startswith('application/pdf'):
        with open(pdf_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        size = os.path.getsize(pdf_path)
        print(f"Downloaded: {size/1024:.1f} KB")

        # Verify
        import fitz
        doc = fitz.open(pdf_path)
        page = doc[0]
        text = page.get_text()
        if 'Graph' in text or 'WaveNet' in text or 'Wu' in text:
            print("SUCCESS: Graph WaveNet paper verified!")
        else:
            print(f"Warning: Paper content doesn't look right")
            print(f"First 500 chars: {text[:500]}")
        doc.close()
    else:
        print("Failed to download PDF")

except ImportError:
    print("requests library not available")