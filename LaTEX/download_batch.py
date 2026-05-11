# -*- coding: utf-8 -*-
import urllib.request
import ssl
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'
log_file = os.path.join(output_dir, 'download_log.txt')

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

with open(log_file, 'w') as log:
    def log_print(msg):
        print(msg)
        log.write(msg + '\n')
        log.flush()

    log_print("=== Starting download ===")

    papers = {
        'transformer_paper.pdf': 'https://arxiv.org/pdf/1706.03762',
        'lstm_paper.pdf': 'https://people.idsia.ch/~juergen/lstm1997-2024head.pdf',
        'graphwavenet_paper.pdf': 'https://arxiv.org/pdf/1910.08285',
    }

    for filename, url in papers.items():
        filepath = os.path.join(output_dir, filename)
        log_print(f'Downloading {filename} from {url}')

        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
            r = opener.open(req, timeout=120)
            data = r.read()
            with open(filepath, 'wb') as f:
                f.write(data)
            log_print(f'  SUCCESS: {len(data)/1024/1024:.2f} MB saved to {filepath}')
        except Exception as e:
            log_print(f'  ERROR: {type(e).__name__}: {e}')

    log_print("\n=== Final state ===")
    for f in os.listdir(output_dir):
        if f.endswith('.pdf'):
            size = os.path.getsize(os.path.join(output_dir, f))
            log_print(f'{f}: {size/1024/1024:.2f} MB')

    log_print("\n=== Done ===")