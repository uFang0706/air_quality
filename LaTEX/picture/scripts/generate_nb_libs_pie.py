import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体和全局样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
plt.rcParams['figure.facecolor'] = 'white'  # 白色背景
plt.rcParams['axes.facecolor'] = 'white'  # 白色背景
plt.rcParams['font.size'] = 12  # 全局字体大小
plt.rcParams['axes.titlesize'] = 14

# 数据 - 第三方库的出现频次
libs = ['scikit-learn', 'pandas', 'XGBoost/LightGBM', 'Keras/TensorFlow', 'PyTorch', 'Prophet', 'statsmodels']
frequencies = [14, 13, 11, 4, 2, 6, 3]

# 颜色方案
colors = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#6366f1', '#f97316']

# 创建饼图
fig, ax = plt.subplots(figsize=(9, 6))

# 绘制饼图
wedges, texts, autotexts = ax.pie(frequencies, labels=libs, autopct='%1.1f%%',
                                  startangle=90, colors=colors, wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})

# 设置文本样式
for text in texts:
    text.set_fontsize(11)
    text.set_color('#333333')
    text.set_fontweight('bold')

for autotext in autotexts:
    autotext.set_fontsize(10)
    autotext.set_color('white')
    autotext.set_fontweight('bold')

# 设置标题
ax.set_title('同批16份Notebook中第三方库的使用分布', fontsize=14, fontweight='bold', pad=20, color='#333333')

# 添加图例
ax.legend(wedges, libs, title="第三方库", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1), fontsize=11)

# 调整布局
fig.tight_layout()

# 保存图片
plt.savefig('fig_prior_nb_libs_pie.png', dpi=300, bbox_inches='tight')
plt.close()

print("Pie chart successfully generated and saved to fig_prior_nb_libs_pie.png")