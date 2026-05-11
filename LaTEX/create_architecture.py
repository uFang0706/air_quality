# -*- coding: utf-8 -*-
"""
GraphPromptFormer Architecture Diagram
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

fig, ax = plt.subplots(1, 1, figsize=(16, 10))
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis('off')
ax.set_aspect('equal')

# Color scheme
colors = {
    'input': '#E3F2FD',
    'embedding': '#BBDEFB',
    'temporal': '#90CAF9',
    'spatial': '#64B5F6',
    'mixprop': '#42A5F5',
    'residual': '#1E88E5',
    'output': '#1565C0',
    'weak': '#FFECB3',
    'adaptive': '#FFE082',
    'arrow': '#424242'
}

def draw_box(ax, x, y, w, h, text, color, fontsize=9, bold=False):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.1",
                         facecolor=color, edgecolor='black', linewidth=1.5)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize,
            fontweight=weight, wrap=True)

def draw_arrow(ax, x1, y1, x2, y2, label='', color='#424242'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.5))
    if label:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x, mid_y + 0.2, label, ha='center', va='bottom', fontsize=7, color=color)

# Title
ax.text(8, 9.5, 'GraphPromptFormer Architecture', ha='center', va='center',
        fontsize=14, fontweight='bold')

# Input: Multi-station time series
draw_box(ax, 0.3, 7, 2.5, 1.2, 'Multi-station\nTime Series\n$X \\in \\mathbb{R}^{N \\times L \\times F}$', colors['input'], fontsize=8)
# N stations, L lookback, F features

# Missing indicator (C+)
draw_box(ax, 0.3, 5.3, 2.5, 0.8, 'Missingness\nIndicator $M$', colors['input'], fontsize=8)
draw_arrow(ax, 1.55, 7, 1.55, 6.1, color=colors['arrow'])

# Embedding layer
draw_box(ax, 3.2, 6.5, 2.2, 1.8, 'Linear Embedding\n+ Positional Encoding\n$\\mathbb{R}^{F} \\to \\mathbb{R}^{d_{model}}$', colors['embedding'], fontsize=8)

# Prompt tokens (optional)
draw_box(ax, 3.2, 4.8, 2.2, 1.0, 'Prompt Tokens\n(learnable)', '#C8E6C9', fontsize=8)
draw_arrow(ax, 4.3, 5.8, 4.3, 6.5, color=colors['arrow'])

# Temporal Transformer
draw_box(ax, 5.8, 6.5, 2.4, 1.8, 'Temporal\nTransformer\nEncoder\n$N$ parallel', colors['temporal'], fontsize=8)
draw_arrow(ax, 5.4, 7.4, 5.8, 7.4, color=colors['arrow'])

# Weak Graph
draw_box(ax, 5.8, 3.5, 2.4, 1.0, 'Weak Graph $A_{weak}$\n(City/State)', colors['weak'], fontsize=8)

# Adaptive Graph Learner
draw_box(ax, 5.8, 1.5, 2.4, 1.5, 'Adaptive Graph\nLearner\n$E_1 E_2^T \\to A_{adp}$', colors['adaptive'], fontsize=8)

# Graph Fusion
draw_box(ax, 8.6, 2.3, 1.8, 1.5, 'Graph Fusion\n$A = \\alpha A_{weak}$\n$+ (1-\\alpha)A_{adp}$', '#FFF9C4', fontsize=8)
draw_arrow(ax, 8.2, 4.0, 8.6, 3.5, color=colors['arrow'])
draw_arrow(ax, 8.2, 2.25, 8.6, 2.75, color=colors['arrow'])

# MixProp
draw_box(ax, 10.8, 2.3, 1.6, 1.5, 'MixProp\n$K$-step\nPropagation', colors['mixprop'], fontsize=8)
draw_arrow(ax, 10.4, 3.05, 10.8, 3.05, color=colors['arrow'])

# Spatial Aggregation
draw_box(ax, 10.8, 6.5, 2.2, 1.8, 'Spatial\nAggregation\n(GCN)', colors['spatial'], fontsize=8)
draw_arrow(ax, 8.2, 7.4, 10.8, 7.4, color=colors['arrow'])

# Step Embedding
draw_box(ax, 10.8, 4.3, 2.2, 1.4, 'Step Embedding\n(for each horizon $h$)', '#E1BEE7', fontsize=8)

# Fusion + GRU/Temporal
draw_box(ax, 10.8, 4.3, 2.2, 0.0, '', '#FFFFFF', fontsize=8)
draw_arrow(ax, 12.4, 4.3, 12.4, 4.3, color=colors['arrow'])

# Residual Head
draw_box(ax, 10.8, 5.9, 2.2, 0.4, '', colors['residual'], fontsize=0)
draw_arrow(ax, 8.2, 5.9, 10.8, 5.9, color=colors['arrow'])

# Final output
draw_box(ax, 13.4, 6.5, 2.2, 1.8, 'Residual Head\n$\\Delta_h = MLP(H_h)$\n$\\hat{Y} = X_{last} + \\Delta$', colors['output'], fontsize=8)

# Output
draw_box(ax, 13.4, 4.3, 2.2, 1.5, 'Output\n$\\hat{Y} \\in \\mathbb{R}^{N \\times H}$', colors['output'], fontsize=8)
draw_arrow(ax, 13.0, 7.4, 13.4, 7.4, color=colors['arrow'])
draw_arrow(ax, 12.4, 3.8, 13.4, 4.3, color=colors['arrow'])

# Legend
legend_y = 0.5
ax.text(0.5, legend_y + 0.3, 'Legend:', fontsize=9, fontweight='bold')
patches = [
    mpatches.Patch(color=colors['input'], label='Input/Data'),
    mpatches.Patch(color=colors['embedding'], label='Embedding'),
    mpatches.Patch(color=colors['temporal'], label='Temporal Encoder'),
    mpatches.Patch(color=colors['spatial'], label='Spatial GCN'),
    mpatches.Patch(color=colors['mixprop'], label='MixProp'),
    mpatches.Patch(color=colors['residual'], label='Residual Head'),
    mpatches.Patch(color=colors['weak'], label='Weak Graph (Prior)'),
    mpatches.Patch(color=colors['adaptive'], label='Adaptive Graph'),
]
ax.legend(handles=patches, loc='lower right', fontsize=7, ncol=4,
          bbox_to_anchor=(1.0, -0.15), frameon=True)

plt.tight_layout()
plt.savefig('d:/works/Air_quality_in_data/LaTEX/picture/fig_graphprompt_architecture.png',
            dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print('Architecture diagram saved')