# -*- coding: utf-8 -*-
import urllib.request
import ssl
import os

output_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

print("Starting downloads...")

# Fix LSTM
lstm_file = os.path.join(output_dir, 'lstm_paper.pdf')
print(f"LSTM current: {os.path.getsize(lstm_file)} bytes")

# Try alternative LSTM source
print("Trying alternative LSTM source...")
try:
    url = 'https://www.bioinf.jku.at/publications/older/2604.pdf'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    r = opener.open(req, timeout=120)
    data = r.read()
    print(f"LSTM from bioinf: {len(data)} bytes")
    with open(lstm_file, 'wb') as f:
        f.write(data)
    print(f"Saved to {lstm_file}")
except Exception as e:
    print(f"LSTM bioinf error: {e}")

# Graph WaveNet
gw_file = os.path.join(output_dir, 'graphwavenet_paper.pdf')
print("Trying Graph WaveNet...")
try:
    url = 'https://arxiv.org/pdf/1910.08285'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    r = opener.open(req, timeout=120)
    data = r.read()
    print(f"Graph WaveNet: {len(data)} bytes")
    with open(gw_file, 'wb') as f:
        f.write(data)
    print(f"Saved to {gw_file}")
except Exception as e:
    print(f"Graph WaveNet error: {e}")

print("\nFinal check:")
for f in os.listdir(output_dir):
    if f.endswith('.pdf'):
        size = os.path.getsize(os.path.join(output_dir, f))
        print(f"  {f}: {size/1024/1024:.2f} MB")