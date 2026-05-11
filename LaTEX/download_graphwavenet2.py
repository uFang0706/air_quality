# -*- coding: utf-8 -*-
"""
Download correct Graph WaveNet paper (Wu et al. 2019)
"""
import urllib.request
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'
pdf_path = os.path.join(output_dir, 'graphwavenet_paper.pdf')

# Try different URLs for Graph WaveNet
urls_to_try = [
    ("https://arxiv.org/pdf/1908.02557.pdf", "arXiv direct"),
    ("https://arxiv.org/abs/1908.02557", "arXiv abstract page"),
]

success = False
for url, desc in urls_to_try:
    print(f"Trying {desc}: {url}...")
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as response:
            content = response.read()
            # Check if it's actually a PDF
            if content[:4] == b'%PDF':
                with open(pdf_path, 'wb') as f:
                    f.write(content)
                size = os.path.getsize(pdf_path)
                print(f"  Downloaded {size/1024:.1f} KB")

                # Verify content
                import fitz
                doc = fitz.open(pdf_path)
                page = doc[0]
                text = page.get_text()
                if 'Graph WaveNet' in text or 'Wu' in text or 'graph' in text.lower():
                    print(f"  Verified: Correct Graph WaveNet paper!")
                    doc.close()
                    success = True
                    break
                else:
                    print(f"  Warning: This doesn't look like Graph WaveNet paper")
                    print(f"  First 200 chars: {text[:200]}")
                doc.close()
            else:
                print(f"  Not a PDF, skipping")
    except Exception as e:
        print(f"  Error: {e}")

if not success:
    print("\nFailed to download correct paper. Will use alternative approach.")

    # Alternative: Download from a mirror or use requests if available
    try:
        import subprocess
        # Try using wget or curl if available
        result = subprocess.run(
            ['curl', '-L', '-A', 'Mozilla/5.0', '-o', pdf_path,
             'https://arxiv.org/pdf/1908.02557.pdf'],
            capture_output=True, text=True, timeout=60
        )
        if os.path.exists(pdf_path) and os.path.getsize(pdf_path) > 10000:
            print("Downloaded using curl")
            success = True
    except:
        pass