# -*- coding: utf-8 -*-
"""
Improved GraphPromptFormer Architecture Diagram
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch, ArrowStyle
import numpy as np

fig, ax = plt.subplots(1, 1, figsize=(14, 9))
ax.set_xlim(0, 14)
ax.set_ylim(0, 9)
ax.axis('off')

colors = {
    'input': '#E3F2FD',
    'embedding': '#BBDEFB',
    'temporal': '#90CAF9',
    'weak_graph': '#FFF3E0',
    'adaptive': '#E8F5E9',
    'fusion': '#FFFDE7',
    'mixprop': '#E1F5FE',
    'output': '#E3F2FD',
    'arrow': '#616161'
}

def draw_box(ax, x, y, w, h, text, color, fontsize=8.5, edgecolor='#333333'):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.05",
                         facecolor=color, edgecolor=edgecolor, linewidth=1.5)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize,
            fontweight='normal', wrap=True)

def draw_arrow(ax, x1, y1, x2, y2, label='', color='#616161'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.8))
    if label:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x + 0.15, mid_y, label, fontsize=7, color='#424242')

# Title
ax.text(7, 8.6, 'GraphPromptFormer Architecture', ha='center', va='center',
        fontsize=14, fontweight='bold', color='#1A237E')

# Input Layer
draw_box(ax, 0.3, 6.2, 1.8, 1.2, 'Input\n$X \in \mathbb{R}^{N \times L \times F}$', colors['input'])
ax.text(1.2, 5.9, 'N stations\nL lookback\nF features', ha='center', va='top', fontsize=7, color='#666666')

# Missing Indicator (optional input)
draw_box(ax, 0.3, 4.4, 1.8, 0.9, 'Missingness\nIndicator $M$', '#F5F5F5', fontsize=8)
draw_arrow(ax, 1.2, 6.2, 1.2, 5.3)

# Embedding Layer
draw_box(ax, 2.8, 6.0, 1.6, 1.6, 'Linear\nEmbedding\n$\mathbb{R}^F \to \mathbb{R}^d$', colors['embedding'])

# Prompt Tokens
draw_box(ax, 2.8, 4.4, 1.6, 0.9, 'Prompt (optional)', '#C8E6C9', fontsize=8)
draw_arrow(ax, 3.6, 5.3, 3.6, 6.0)

# Temporal Transformer Encoder
draw_box(ax, 5.0, 5.8, 1.8, 2.0, 'Temporal\nTransformer\nEncoder\n(4 layers)', colors['temporal'], fontsize=8)
draw_arrow(ax, 4.4, 6.8, 5.0, 6.8)

# Weak Graph
draw_box(ax, 5.0, 3.8, 1.8, 1.0, 'Weak Graph $A_{weak}$\n(City/State)', colors['weak_graph'], fontsize=8)

# Adaptive Graph Learner
draw_box(ax, 5.0, 2.0, 1.8, 1.2, 'Adaptive Graph\nLearner\n$E_1 E_2^\top \to A_{adp}$', colors['adaptive'], fontsize=8)

# Graph Fusion
draw_box(ax, 7.4, 3.5, 1.6, 1.8, 'Graph Fusion\n$A = \alpha A_{weak}$\n$+ (1-\alpha)A_{adp}$', colors['fusion'], fontsize=8)
draw_arrow(ax, 6.8, 4.3, 7.4, 4.5)
draw_arrow(ax, 6.8, 2.6, 7.4, 4.0)

# MixProp
draw_box(ax, 9.6, 3.5, 1.4, 1.8, 'MixProp\n$K$-step\nPropagation', colors['mixprop'], fontsize=8)
draw_arrow(ax, 9.0, 4.4, 9.6, 4.4)

# Spatial Aggregation
draw_box(ax, 9.6, 5.8, 1.6, 2.0, 'Spatial\nAggregation\n(GCN)', '#64B5F6', fontsize=8)
draw_arrow(ax, 7.0, 6.8, 9.6, 6.8)

# Step Embedding
draw_box(ax, 9.6, 5.1, 1.6, 0.5, 'Step Embedding', '#E1BEE7', fontsize=7)

# Fusion Layer
draw_box(ax, 11.8, 5.5, 1.4, 2.6, 'Fusion\n+ GRU', '#B39DDB', fontsize=8)
draw_arrow(ax, 11.2, 6.8, 11.8, 6.8)
draw_arrow(ax, 11.2, 4.4, 11.8, 5.5)

# Residual Head
draw_box(ax, 11.8, 3.5, 1.4, 1.2, 'Residual Head\n$\Delta = MLP(H)$', '#7986CB', fontsize=7)
draw_arrow(ax, 12.5, 5.5, 12.5, 4.7)

# Final Output
draw_box(ax, 11.8, 1.8, 1.8, 1.2, 'Output\n$\hat{Y} = X_{last} + \Delta$', colors['output'], fontsize=8)
draw_arrow(ax, 12.5, 3.5, 12.5, 3.0)

# Base prediction
draw_box(ax, 13.6, 1.8, 0.0, 0.0, '', '#FFFFFF', fontsize=0)
ax.annotate('', xy=(13.6, 2.4), xytext=(13.5, 2.4),
            arrowprops=dict(arrowstyle='->', color='#616161', lw=1.5))
ax.text(13.55, 2.1, '$+$', fontsize=10, ha='center', va='center')

# Legend
legend_y = 0.4
patches = [
    mpatches.Patch(color=colors['input'], label='Input/Data'),
    mpatches.Patch(color=colors['embedding'], label='Embedding'),
    mpatches.Patch(color=colors['temporal'], label='Temporal Encoder'),
    mpatches.Patch(color='#64B5F6', label='Spatial GCN'),
    mpatches.Patch(color=colors['mixprop'], label='MixProp'),
    mpatches.Patch(color='#7986CB', label='Residual Head'),
    mpatches.Patch(color=colors['weak_graph'], label='Weak Graph'),
    mpatches.Patch(color=colors['adaptive'], label='Adaptive Graph'),
]
ax.legend(handles=patches, loc='upper center', fontsize=7, ncol=4,
          bbox_to_anchor=(0.5, -0.02), frameon=True)

# Data flow labels
ax.text(0.9, 7.6, 'Time Series\nInput', ha='center', va='center', fontsize=7, style='italic', color='#666666')
ax.text(3.6, 7.6, 'Temporal\nEncoding', ha='center', va='center', fontsize=7, style='italic', color='#666666')
ax.text(5.9, 7.6, 'Spatial\nLearning', ha='center', va='center', fontsize=7, style='italic', color='#666666')
ax.text(10.4, 7.6, 'Spatio-temporal\nFusion', ha='center', va='center', fontsize=7, style='italic', color='#666666')
ax.text(12.5, 7.6, 'Prediction', ha='center', va='center', fontsize=7, style='italic', color='#666666')

plt.tight_layout()
plt.savefig('d:/works/Air_quality_in_data/LaTEX/picture/fig_graphprompt_architecture.png',
            dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print('Improved architecture diagram saved')