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
    'lstm': '#D4E6F1',       # 中蓝色 - LSTM
    'fc': '#FDEDEC',         # 浅红色 - 全连接
    'output': '#E8F4F8'      # 浅蓝色 - 输出
}

edge_color = '#2C3E50'
text_color = '#2C3E50'

# 定义节点位置和大小
box_width = 1.6
box_height = 0.7
y_pos = 0.5

# 节点位置
nodes = [
    {'x': 1, 'text': '输入特征\n[B,L,F]', 'color': colors['input']},
    {'x': 3, 'text': 'LSTM层1\n(隐藏维度128)', 'color': colors['lstm']},
    {'x': 5, 'text': 'LSTM层2\n(隐藏维度128)', 'color': colors['lstm']},
    {'x': 7, 'text': '全连接层\n(中间层)', 'color': colors['fc']},
    {'x': 9, 'text': '输出层\n[B,H]', 'color': colors['output']}
]

# 绘制节点
for node in nodes:
    x = node['x']
    y = y_pos
    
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
    (1.8, y_pos, 2.2, y_pos),  # 输入 -> LSTM层1
    (3.8, y_pos, 4.2, y_pos),  # LSTM层1 -> LSTM层2
    (5.8, y_pos, 6.2, y_pos),  # LSTM层2 -> 全连接层
    (7.8, y_pos, 8.2, y_pos),  # 全连接层 -> 输出层
]

for arrow in arrows:
    ax.annotate('', xy=(arrow[2], arrow[3]), xytext=(arrow[0], arrow[1]),
               arrowprops=dict(arrowstyle='->', lw=2.0, color=edge_color))

# 设置标题
ax.set_title('方案A（LSTM）网络结构', fontsize=18, fontweight='bold', pad=15, color='#2C3E50')

# 设置坐标轴范围
ax.set_xlim(0, 10)
ax.set_ylim(0, 1.2)
ax.axis('off')

# 调整布局
plt.tight_layout()

# 保存图片
plt.savefig('../fig_lstm_full.png', dpi=300, bbox_inches='tight')
plt.close()

print("Chart successfully generated and saved to ../fig_lstm_full.png")
