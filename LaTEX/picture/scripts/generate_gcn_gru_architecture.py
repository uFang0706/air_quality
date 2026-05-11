import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 设置中文字体和全局样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

# 创建图表
fig, ax = plt.subplots(figsize=(12, 5))

# 定义学术配色方案
colors = {
    'input': '#E8F4F8',      # 浅蓝色 - 输入
    'gcn': '#D4E6F1',        # 中蓝色 - GCN
    'gru': '#FDEDEC',        # 浅红色 - GRU
    'residual': '#FEF9E7',   # 浅黄色 - 残差
    'output': '#E8F4F8'      # 浅蓝色 - 输出
}

edge_color = '#2C3E50'
text_color = '#2C3E50'

# 定义节点位置和大小
box_width = 1.6
box_height = 0.7

# 节点位置
nodes = [
    {'x': 1, 'y': 0.5, 'text': '多站点输入\n[B,L,N,F]', 'color': colors['input']},
    {'x': 3, 'y': 0.8, 'text': 'GCN层1\n(隐藏维度64)', 'color': colors['gcn']},
    {'x': 3, 'y': 0.2, 'text': 'GCN层2\n(隐藏维度64)', 'color': colors['gcn']},
    {'x': 5, 'y': 0.5, 'text': 'GRU\n(隐藏维度64)', 'color': colors['gru']},
    {'x': 7, 'y': 0.8, 'text': '残差基线\n(持久性预测)', 'color': colors['residual']},
    {'x': 7, 'y': 0.2, 'text': '增量预测头', 'color': colors['residual']},
    {'x': 9, 'y': 0.5, 'text': '输出预测\n[B,H,N]', 'color': colors['output']}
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
            fontsize=14, color=text_color, fontweight='normal')

# 绘制箭头
arrows = [
    (1.8, 0.5, 2.2, 0.8),  # 输入 -> GCN层1
    (1.8, 0.5, 2.2, 0.2),  # 输入 -> GCN层2
    (3.8, 0.8, 4.2, 0.5),  # GCN层1 -> GRU
    (3.8, 0.2, 4.2, 0.5),  # GCN层2 -> GRU
    (5.8, 0.5, 6.2, 0.8),  # GRU -> 残差基线
    (5.8, 0.5, 6.2, 0.2),  # GRU -> 增量预测头
    (7.8, 0.8, 8.2, 0.5),  # 残差基线 -> 输出
    (7.8, 0.2, 8.2, 0.5),  # 增量预测头 -> 输出
]

for arrow in arrows:
    ax.annotate('', xy=(arrow[2], arrow[3]), xytext=(arrow[0], arrow[1]),
               arrowprops=dict(arrowstyle='->', lw=2.0, color=edge_color))

# 设置标题
ax.set_title('方案B（GCN+GRU）系统结构', fontsize=18, fontweight='bold', pad=15, color='#2C3E50')

# 设置坐标轴范围
ax.set_xlim(0, 10)
ax.set_ylim(-0.2, 1.2)
ax.axis('off')

# 调整布局
plt.tight_layout()

# 保存图片
plt.savefig('../fig_dcrnn_system.png', dpi=300, bbox_inches='tight')
plt.close()

print("Chart successfully generated and saved to ../fig_dcrnn_system.png")
