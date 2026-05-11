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

# 数据 - 第三方库的出现频次
libs = ['scikit-learn', 'pandas', 'XGBoost/LightGBM', 'Keras/TensorFlow', 'PyTorch', 'Prophet', 'statsmodels']
frequencies = [14, 13, 11, 4, 2, 6, 3]

# 颜色方案
colors = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#6366f1', '#f97316']

# 创建图表
fig, ax = plt.subplots(figsize=(10, 5))

# 绘制条形图
bars = ax.bar(libs, frequencies, color=colors, edgecolor='white', linewidth=1.5, alpha=0.9)

# 添加数值标签
for bar, freq in zip(bars, frequencies):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f'{freq}', ha='center', va='bottom', fontsize=11, fontweight='bold', color='#333333')

# 设置轴标签和标题
ax.set_xlabel('第三方库', fontsize=12, fontweight='bold', color='#333333')
ax.set_ylabel('出现频次', fontsize=12, fontweight='bold', color='#333333')
ax.set_title('同批16份Notebook中第三方库的出现频次', fontsize=14, fontweight='bold', pad=15, color='#333333')

# 设置y轴范围
ax.set_ylim(0, 16)

# 美化
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#dddddd')
ax.spines['bottom'].set_color('#dddddd')

# 添加网格
ax.yaxis.grid(True, linestyle='-', alpha=0.1, color='#999999')
ax.set_axisbelow(True)

# 旋转x轴标签
plt.xticks(rotation=45, ha='right')

# 调整布局
fig.tight_layout()

# 保存图片
plt.savefig('../fig_prior_nb_libs.png', dpi=300, bbox_inches='tight')
plt.close()

print("Chart successfully generated and saved to ../fig_prior_nb_libs.png")
