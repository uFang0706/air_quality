import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 设置中文字体和全局样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

# 创建图表
fig, ax = plt.subplots(figsize=(10, 7))

# 定义学术配色方案
colors = {
    'baseline': '#E8F4F8',      # 浅蓝色 - 基线
    'st': '#D4E6F1',             # 中蓝色 - 时空
    'graph': '#FDEDEC',          # 浅红色 - 图相关
    'final': '#FEF9E7'           # 浅黄色 - 最终模型
}

edge_color = '#2C3E50'
text_color = '#2C3E50'

# 定义节点位置和大小
box_width = 2.4
box_height = 0.9

# 节点位置
nodes = [
    {'x': 5, 'y': 6, 'text': '基础LSTM模型', 'color': colors['baseline']},
    {'x': 2.5, 'y': 4, 'text': 'GCN+GRU\n(时空建模)', 'color': colors['st']},
    {'x': 7.5, 'y': 4, 'text': '自适应图+MixProp', 'color': colors['graph']},
    {'x': 5, 'y': 2, 'text': 'GraphPromptFormer\n(自适应图+MixProp)', 'color': colors['final']}
]

# 绘制节点
for node in nodes:
    x = node['x']
    y = node['y']
    
    # 绘制矩形框
    rect = patches.Rectangle((x - box_width/2, y - box_height/2), 
                           box_width, box_height,
                           linewidth=1.2, edgecolor=edge_color, 
                           facecolor=node['color'])
    ax.add_patch(rect)
    
    # 添加文本
    ax.text(x, y, node['text'], ha='center', va='center', 
            fontsize=16, color=text_color, fontweight='normal')

# 绘制箭头
arrows = [
    (4.6, 5.5, 3, 4.5),  # LSTM -> GCN+GRU
    (5.4, 5.5, 7, 4.5),  # LSTM -> 自适应图+MixProp
    (3.6, 4, 6.4, 4),    # GCN+GRU -> 自适应图+MixProp
    (2.5, 3.5, 5, 2.5),  # GCN+GRU -> GraphPromptFormer
    (7.5, 3.5, 5, 2.5),  # 自适应图+MixProp -> GraphPromptFormer
]

for arrow in arrows:
    ax.annotate('', xy=(arrow[2], arrow[3]), xytext=(arrow[0], arrow[1]),
               arrowprops=dict(arrowstyle='->', lw=2.0, color=edge_color))

# 设置标题
ax.set_title('方案递进关系', fontsize=18, fontweight='bold', pad=15, color='#2C3E50')

# 设置坐标轴范围
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
ax.axis('off')

# 调整布局
plt.tight_layout()

# 保存图片
plt.savefig('../fig_mindmap_stage_pipeline.png', dpi=300, bbox_inches='tight')
plt.close()

print("Chart successfully generated and saved to ../fig_mindmap_stage_pipeline.png")
