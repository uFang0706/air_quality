import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 设置中文字体和全局样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

# 创建图表
fig, ax = plt.subplots(figsize=(14, 5))

# 定义学术配色方案
colors = {
    'input': '#E8F4F8',      # 浅蓝色 - 输入
    'transformer': '#D4E6F1', # 中蓝色 - Transformer
    'graph': '#FDEDEC',      # 浅红色 - 图相关
    'fusion': '#FEF9E7',     # 浅黄色 - 融合
    'propagation': '#E8F8F5', # 浅绿色 - 传播
    'output': '#E8F4F8'      # 浅蓝色 - 输出
}

edge_color = '#2C3E50'
text_color = '#2C3E50'

# 定义节点位置和大小
box_width = 1.6
box_height = 0.7
y_main = 0.5
y_upper = 1.3
y_lower = -0.3

# 节点位置
nodes = [
    {'x': 1, 'y': y_main, 'text': '多站点输入\nX∈R^{N×L×F}', 'color': colors['input']},
    {'x': 2.8, 'y': y_main, 'text': '时间Transformer\n(3层,8头)', 'color': colors['transformer']},
    {'x': 4.6, 'y': y_upper, 'text': '自适应图学习', 'color': colors['graph']},
    {'x': 4.6, 'y': y_lower, 'text': '弱图构建\n(行政边界)', 'color': colors['graph']},
    {'x': 6.4, 'y': y_main, 'text': '图融合\n(α=0.15)', 'color': colors['fusion']},
    {'x': 8.2, 'y': y_main, 'text': 'MixProp\n(K=3步)', 'color': colors['propagation']},
    {'x': 10, 'y': y_main, 'text': '残差预测头', 'color': colors['propagation']},
    {'x': 11.8, 'y': y_main, 'text': '输出预测\n[B,H,N]', 'color': colors['output']}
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
    (1.8, y_main, 2.2, y_main),  # 输入 -> Transformer
    (3.6, y_main, 4.2, y_upper),  # Transformer -> 自适应图
    (3.6, y_main, 4.2, y_lower),  # Transformer -> 弱图
    (5.2, y_upper, 5.8, y_main),  # 自适应图 -> 图融合
    (5.2, y_lower, 5.8, y_main),  # 弱图 -> 图融合
    (7, y_main, 7.6, y_main),     # 图融合 -> MixProp
    (9, y_main, 9.4, y_main),     # MixProp -> 残差头
    (10.8, y_main, 11.2, y_main)  # 残差头 -> 输出
]

for arrow in arrows:
    ax.annotate('', xy=(arrow[2], arrow[3]), xytext=(arrow[0], arrow[1]),
               arrowprops=dict(arrowstyle='->', lw=2.0, color=edge_color))

# 设置标题
ax.set_title('GraphPromptFormer 整体架构', fontsize=18, fontweight='bold', pad=15, color='#2C3E50')

# 设置坐标轴范围
ax.set_xlim(0, 13)
ax.set_ylim(-0.8, 1.8)
ax.axis('off')

# 调整布局
plt.tight_layout()

# 保存图片
plt.savefig('../fig_graphprompt_architecture.png', dpi=300, bbox_inches='tight')
plt.close()

print("Chart successfully generated and saved to ../fig_graphprompt_architecture.png")
