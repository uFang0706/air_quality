# -*- coding: utf-8 -*-
"""
Sync picture folder - copy from LaTEX to docs for Overleaf
"""
import os
import shutil

src_dir = r'd:\works\Air_quality_in_data\LaTEX\picture'
dst_dir = r'd:\works\Air_quality_in_data\docs\latex_paper\picture'

src_files = set(os.listdir(src_dir))
dst_files = set(os.listdir(dst_dir))

print("=== Syncing: LaTEX -> docs (for Overleaf) ===")

# Copy ALL files from LaTEX to docs (LaTEX is the master)
copied = 0
skipped = 0
for f in sorted(src_files):
    src_path = os.path.join(src_dir, f)
    dst_path = os.path.join(dst_dir, f)
    shutil.copy2(src_path, dst_path)
    size = os.path.getsize(dst_path)
    print(f"  {f}: {size/1024:.1f} KB")
    copied += 1

print(f"\nTotal files copied: {copied}")

# Verify docs folder
print("\n=== Final docs/latex_paper/picture contents ===")
for f in sorted(os.listdir(dst_dir)):
    size = os.path.getsize(os.path.join(dst_dir, f))
    print(f"  {f}: {size/1024:.1f} KB")