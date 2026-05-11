import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 读取数据
df = pd.read_csv('ablation_experiment.csv')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 颜色设置
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c', '#d35400', '#34495e', '#95a5a6']

# 创建图形
fig, ax = plt.subplots(figsize=(12, 6))

# 绘制RMSE条形图
x = np.arange(len(df))
y = df['RMSE'].values
width = 0.6

bars = ax.bar(x, y, width, color=colors, edgecolor='white', linewidth=2, zorder=3)

# 添加数值标签
for bar, val in zip(bars, y):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{val:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

# 绘制基线参考线
baseline = df.loc[df['model'] == 'Base Model', 'RMSE'].values[0]
ax.axhline(y=baseline, color='#e74c3c', linestyle='--', linewidth=2, alpha=0.7, zorder=2)
ax.text(len(df)-0.5, baseline + 0.5, '基线 (44.60)', fontsize=10, color='#e74c3c', ha='right')

# 设置轴标签和标题
ax.set_ylabel('RMSE (µg/m³)', fontsize=12, fontweight='bold')
ax.set_title('GraphPromptFormer 消融实验结果', fontsize=14, fontweight='bold', pad=20)

# 设置x轴标签
ax.set_xticks(x)
ax.set_xticklabels(df['model'], fontsize=10, rotation=45, ha='right')

# 设置y轴范围
ax.set_ylim(30, 46)

# 添加网格
ax.yaxis.grid(True, linestyle='-', alpha=0.3, zorder=1)
ax.set_axisbelow(True)

# 美化
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#cccccc')
ax.spines['bottom'].set_color('#cccccc')
ax.tick_params(colors='#555555')

# 调整布局
fig.tight_layout()

# 保存图片
plt.savefig('picture/fig_ablation_experiment.png', dpi=300, bbox_inches='tight')
plt.close()

print("消融实验图表已保存到 picture/fig_ablation_experiment.png")
