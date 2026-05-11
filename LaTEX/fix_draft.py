with open(r'd:\works\Air_quality_in_data\LaTEX\main.tex', 'r', encoding='utf-8') as f:
    lines = f.readlines()

with open(r'd:\works\Air_quality_in_data\LaTEX\main.tex', 'w', encoding='utf-8') as f:
    skip_next = False
    for i, line in enumerate(lines):
        if '以下条目可直接写入正文的' in line:
            skip_next = True
            continue
        if skip_next and i > 0 and lines[i-1].startswith('部分：'):
            skip_next = False
            continue
        f.write(line)

print("Done")