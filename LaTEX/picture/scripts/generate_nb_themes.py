import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体和全局样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
plt.rcParams['figure.facecolor'] = 'white'  # 白色背景
plt.rcParams['axes.facecolor'] = 'white'  # 白色背景
plt.rcParams['font.size'] = 12  # 全局字体大小
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11

# 数据 - 参考Notebook中各方法与任务主题的出现频次
themes = ['随机森林', 'XGBoost', 'Prophet', 'LSTM/GRU', 'GNN']
frequencies = [12, 9, 6, 4, 0]

# 颜色方案
colors = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6']

# 创建图表
fig, ax = plt.subplots(figsize=(8, 5))

# 绘制条形图
bars = ax.bar(themes, frequencies, color=colors, edgecolor='white', linewidth=1.5, alpha=0.9)

# 添加数值标签
for bar, freq in zip(bars, frequencies):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f'{freq}', ha='center', va='bottom', fontsize=11, fontweight='bold', color='#333333')

# 设置轴标签和标题
ax.set_xlabel('方法/主题', fontsize=12, fontweight='bold', color='#333333')
ax.set_ylabel('出现频次', fontsize=12, fontweight='bold', color='#333333')
ax.set_title('参考Notebook样本中各方法与任务主题的出现频次分布', fontsize=14, fontweight='bold', pad=15, color='#333333')

# 设置y轴范围
ax.set_ylim(0, 14)

# 美化
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#dddddd')
ax.spines['bottom'].set_color('#dddddd')

# 添加网格
ax.yaxis.grid(True, linestyle='-', alpha=0.1, color='#999999')
ax.set_axisbelow(True)

# 调整布局
fig.tight_layout()

# 保存图片
plt.savefig('../fig_prior_nb_themes.png', dpi=300, bbox_inches='tight')
plt.close()

print("Chart successfully generated and saved to ../fig_prior_nb_themes.png")
