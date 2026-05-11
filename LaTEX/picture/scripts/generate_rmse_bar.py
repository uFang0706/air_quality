import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体和全局样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
plt.rcParams['figure.facecolor'] = 'white'  # 白色背景
plt.rcParams['axes.facecolor'] = 'white'  # 白色背景
plt.rcParams['font.size'] = 10  # 全局字体大小

# 数据 - RMSE对比
models = ['持久性', '日周期', '周周期', '方案A (LSTM)', '方案B (GCN+GRU)', '方案C (AirFormerLite)', '方案D (GraphPromptFormer)']
rmse_values = [44.60, 43.68, 42.15, 40.23, 41.73, 38.97, 32.73]

# 颜色方案
colors = ['#9ca3af', '#9ca3af', '#9ca3af', '#3b82f6', '#10b981', '#f59e0b', '#ef4444']

# 创建图表
fig, ax = plt.subplots(figsize=(12, 6))

# 绘制条形图
bars = ax.bar(models, rmse_values, color=colors, edgecolor='white', linewidth=1.5, alpha=0.9)

# 添加数值标签
for bar, val in zip(bars, rmse_values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{val:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#333333')

# 设置轴标签和标题
ax.set_xlabel('模型', fontsize=11, fontweight='bold', color='#333333')
ax.set_ylabel('RMSE (μg/m³)', fontsize=11, fontweight='bold', color='#333333')
ax.set_title('协议v1下测试集整体RMSE对比', fontsize=12, fontweight='bold', pad=15, color='#333333')

# 设置y轴范围
ax.set_ylim(30, 48)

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
plt.savefig('fig01_rmse_bar.png', dpi=300, bbox_inches='tight')
plt.close()

print("Chart successfully generated and saved to fig01_rmse_bar.png")
