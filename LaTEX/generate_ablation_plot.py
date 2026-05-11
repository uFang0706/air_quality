import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 数据
baseline = 44.60
models = ['Base Model', 'GCN+GRU', 'Transformer Only', 'With Adaptive Graph', 
          'With Weak Graph', 'With Both Graphs', 'With MixProp', 'With Prompt', 'GraphPromptFormer']
rmse_values = [44.60, 41.73, 39.87, 36.21, 38.45, 34.56, 33.21, 32.98, 32.73]

# 颜色
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c', '#d35400', '#34495e', '#95a5a6']

# 创建图表
fig, ax = plt.subplots(figsize=(12, 6))

# 绘制条形图
x = np.arange(len(models))
width = 0.6

bars = ax.bar(x, rmse_values, width, color=colors, edgecolor='white', linewidth=2, zorder=3)

# 添加数值标签
for bar, val in zip(bars, rmse_values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{val:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

# 绘制基线参考线
ax.axhline(y=baseline, color='#e74c3c', linestyle='--', linewidth=2, alpha=0.7, zorder=2)
ax.text(len(models)-0.5, baseline + 0.5, '基线 (44.60)', fontsize=10, color='#e74c3c', ha='right')

# 设置轴标签和标题
ax.set_ylabel('RMSE (µg/m³)', fontsize=12, fontweight='bold')
ax.set_title('GraphPromptFormer 消融实验结果', fontsize=14, fontweight='bold', pad=20)

# 设置x轴标签
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10, rotation=45, ha='right')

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

print("图表已保存到 picture/fig_ablation_experiment.png")
