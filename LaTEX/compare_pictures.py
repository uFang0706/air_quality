# -*- coding: utf-8 -*-
"""
Compare two picture folders
"""
import os

dir1 = r'd:\works\Air_quality_in_data\docs\latex_paper\picture'
dir2 = r'd:\works\Air_quality_in_data\LaTEX\picture'

files1 = set(os.listdir(dir1))
files2 = set(os.listdir(dir2))

print("=== Files in docs/latex_paper/picture ===")
for f in sorted(files1):
    size = os.path.getsize(os.path.join(dir1, f))
    print(f"  {f}: {size/1024:.1f} KB")

print("\n=== Files in LaTEX/picture ===")
for f in sorted(files2):
    size = os.path.getsize(os.path.join(dir2, f))
    print(f"  {f}: {size/1024:.1f} KB")

print("\n=== Files ONLY in docs/latex_paper/picture ===")
only1 = files1 - files2
for f in sorted(only1):
    print(f"  {f}")

print("\n=== Files ONLY in LaTEX/picture ===")
only2 = files2 - files1
for f in sorted(only2):
    print(f"  {f}")

print("\n=== Common files (same name, check if same content) ===")
common = files1 & files2
same_content = []
diff_content = []
for f in sorted(common):
    path1 = os.path.join(dir1, f)
    path2 = os.path.join(dir2, f)
    size1 = os.path.getsize(path1)
    size2 = os.path.getsize(path2)
    if size1 == size2:
        same_content.append(f)
    else:
        diff_content.append(f)
        print(f"  DIFFERENT sizes: {f} - docs:{size1/1024:.1f}KB vs LaTEX:{size2/1024:.1f}KB")

print(f"\nSame content: {len(same_content)} files")
print(f"Different content: {len(diff_content)} files")