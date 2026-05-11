# -*- coding: utf-8 -*-
import urllib.request
import os
import ssl

filepath = r'd:\works\Air_quality_in_data\LaTEX\picture\dcrnn_paper.pdf'
url = 'https://arxiv.org/pdf/1707.01926v2'

print(f'Testing download from {url}')

ssl_context = ssl.create_default_context()
ssl_context.check_hostname = False
ssl_context.verify_mode = ssl.CERT_NONE

req = urllib.request.Request(url, headers={
    'User-Agent': 'Mozilla/5.0'
})

try:
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl_context))
    response = opener.open(req, timeout=60)
    print(f'Response code: {response.status}')
    print(f'Response headers: {dict(response.headers)}')
    data = response.read()
    print(f'Data length: {len(data)} bytes')

    with open(filepath, 'wb') as f:
        f.write(data)

    print(f'File size: {os.path.getsize(filepath)} bytes')
    print(f'First 200 bytes: {data[:200]}')

except Exception as e:
    print(f'Error: {type(e).__name__}: {e}')