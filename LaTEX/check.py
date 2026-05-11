import re

with open(r'd:\works\Air_quality_in_data\LaTEX\main.tex', 'r', encoding='utf-8') as f:
    content = f.read()

issues = []

refs = set(re.findall(r'\\ref\{([^}]+)\}', content))
labels = set(re.findall(r'\\label\{([^}]+)\}', content))
undefined = refs - labels
if undefined:
    issues.append(f'Undefined refs: {sorted(undefined)}')

all_labels = re.findall(r'\\label\{([^}]+)\}', content)
duplicates = [l for l in set(all_labels) if all_labels.count(l) > 1]
if duplicates:
    issues.append(f'Duplicate labels: {duplicates}')

print('=== Issues Check ===')
if issues:
    for i in issues:
        print(f'  ISSUE: {i}')
else:
    print('  No issues found!')

print(f'\nFigures: {len(re.findall(r"\\begin{figure}", content))}')
print(f'Longtables: {len(re.findall(r"\\begin{longtable}", content))}')
print(f'Total refs: {len(refs)}, Total labels: {len(labels)}')