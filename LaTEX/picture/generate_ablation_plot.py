import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体和全局样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
plt.rcParams['figure.facecolor'] = 'white'  # 白色背景
plt.rcParams['axes.facecolor'] = 'white'  # 白色背景
plt.rcParams['font.size'] = 12  # 增大全局字体大小
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11

# 数据
models = ['Base Model', 'GCN+GRU', 'Transformer Only', 'With Adaptive Graph', 
          'With Weak Graph', 'With Both Graphs', 'With MixProp', 'With Prompt', 'GraphPromptFormer']
rmse_values = [44.60, 41.73, 39.87, 36.21, 38.45, 34.56, 33.21, 32.98, 32.73]

# 计算性能提升
baseline = 44.60
improvements = [(baseline - val) / baseline * 100 for val in rmse_values]

# 按RMSE值排序（从低到高）
sorted_indices = np.argsort(rmse_values)
sorted_models = [models[i] for i in sorted_indices]
sorted_rmse = [rmse_values[i] for i in sorted_indices]
sorted_improvements = [improvements[i] for i in sorted_indices]

# 创建专业的颜色方案（从绿色到黄色，表示性能从好到差）
colors = ['#10b981', '#34d399', '#6ee7b7', '#a7f3d0', '#d1fae5', 
          '#fef3c7', '#fde68a', '#fcd34d', '#f59e0b']

# 创建图表
fig, ax = plt.subplots(figsize=(14, 7))

# 绘制水平条形图
y = np.arange(len(sorted_models))
width = 0.7

bars = ax.barh(y, sorted_rmse, width, color=colors, edgecolor='white', linewidth=2, alpha=0.9)

# 添加数值标签和提升百分比
for i, (bar, val, imp) in enumerate(zip(bars, sorted_rmse, sorted_improvements)):
    # RMSE值 - 统一靠右对齐
    ax.text(val + 0.3, bar.get_y() + bar.get_height()/2,
            f'{val:.1f}', ha='left', va='center', fontsize=11, fontweight='bold', color='#333333')
    # 提升百分比 - 统一左对齐，固定位置
    if i < len(sorted_models) - 1:  # 跳过基线模型（最后一个）
        # 固定在条形左侧的位置
        ax.text(31, bar.get_y() + bar.get_height()/2,
                f'+{imp:.1f}%', ha='left', va='center', fontsize=10, fontweight='bold', 
                color='#333333', bbox=dict(facecolor='white', edgecolor='#333333', pad=2, boxstyle='round,pad=0.5'))

# 绘制基线参考线
baseline = 44.60
ax.axvline(x=baseline, color='#ef4444', linestyle='--', linewidth=2, alpha=0.8)
ax.text(baseline + 0.5, len(sorted_models) - 0.5, '基线 (44.60)', fontsize=11, color='#ef4444', 
        ha='left', va='center', fontweight='bold', bbox=dict(facecolor='white', edgecolor='#ef4444', pad=2))

# 设置轴标签和标题 - 使用不同的单位显示方式
ax.set_xlabel('RMSE (ug/m3)', fontsize=12, fontweight='bold', color='#333333')
ax.set_title('GraphPromptFormer 消融实验性能分析', fontsize=16, fontweight='bold', pad=20, color='#333333')

# 设置y轴标签
ax.set_yticks(y)
ax.set_yticklabels(sorted_models, fontsize=11, color='#333333')

# 设置x轴范围和刻度
ax.set_xlim(30, 48)
ax.set_xticks(np.arange(30, 49, 2))
ax.set_xticklabels([f'{x}' for x in np.arange(30, 49, 2)], fontsize=11, color='#333333')

# 添加网格
ax.xaxis.grid(True, linestyle='-', alpha=0.1, color='#999999')
ax.set_axisbelow(True)

# 美化 - 确保所有元素对齐
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#dddddd')
ax.spines['bottom'].set_color('#dddddd')

# 调整布局
fig.tight_layout()

# 保存图片
plt.savefig('fig_ablation_experiment.png', dpi=300, bbox_inches='tight')
plt.close()

print("Chart successfully generated and saved to fig_ablation_experiment.png")
