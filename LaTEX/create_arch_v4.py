# -*- coding: utf-8 -*-
"""
Professional GraphPromptFormer Architecture Diagram
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

fig = plt.figure(figsize=(16, 10))
ax = fig.add_subplot(111)
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis('off')

# Color palette
colors = {
    'input': '#FFFFFF',
    'embedding': '#E3F2FD',
    'temporal': '#90CAF9',
    'spatial': '#42A5F5',
    'mixprop': '#1E88E5',
    'fusion': '#1565C0',
    'output': '#0D47A1',
    'weak_graph': '#FFF8E1',
    'adaptive': '#E8F5E9',
    'prompt': '#C8E6C9',
    'residual': '#7986CB',
}

def draw_box(ax, x, y, w, h, text, color, fontsize=9, text_color='#212121'):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                         facecolor=color, edgecolor='#424242', linewidth=2)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize,
            color=text_color, fontweight='medium')

def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color='#424242', lw=2,
                               mutation_scale=15))

def double_arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='<->', color='#424242', lw=2,
                               mutation_scale=15))

# Title
ax.text(8, 9.5, 'GraphPromptFormer', ha='center', va='center',
        fontsize=18, fontweight='bold', color='#1A237E')
ax.text(8, 9.0, 'Spatio-Temporal Graph Neural Network for Air Quality Prediction',
        ha='center', va='center', fontsize=11, color='#424242')

# ============ LEFT SIDE: INPUT ============
draw_box(ax, 0.5, 6.5, 2.5, 1.5,
         'Multi-Station\nTime Series\nX ∈ ℝ^(N×L×F)',
         colors['input'], fontsize=9)

# Missing indicator
draw_box(ax, 0.5, 4.5, 2.5, 1.2,
         'Missingness\nIndicator M',
         colors['prompt'], fontsize=9)
arrow(ax, 1.75, 6.5, 1.75, 5.7)

ax.text(1.75, 5.35, '⊕', fontsize=14, ha='center', va='center', color='#424242')

# ============ EMBEDDING ============
draw_box(ax, 0.5, 2.5, 2.5, 1.5,
         'Feature\nEmbedding\n+ Positional Encoding',
         colors['embedding'], fontsize=9)

# ============ CENTER: MAIN PROCESSING ============
# Temporal Encoder
draw_box(ax, 4.0, 5.5, 2.8, 2.5,
         'Temporal\nTransformer\nEncoder\n(4 layers)',
         colors['temporal'], fontsize=10)

# Weak Graph
draw_box(ax, 4.0, 2.0, 2.8, 1.3,
         'Weak Graph\n(City/State)\nA_weak',
         colors['weak_graph'], fontsize=9)

# Adaptive Graph Learner
draw_box(ax, 4.0, 0.3, 2.8, 1.3,
         'Adaptive Graph\nLearner\nE₁E₂^T → A_adp',
         colors['adaptive'], fontsize=9)

# Graph Fusion
draw_box(ax, 7.8, 3.3, 2.2, 2.0,
         'Graph Fusion\nA = α·A_weak\n+ (1-α)·A_adp',
         '#E1F5FE', fontsize=9)
arrow(ax, 6.8, 2.65, 7.8, 4.3)
arrow(ax, 6.8, 0.95, 7.8, 3.8)

# MixProp
draw_box(ax, 11.0, 3.3, 2.0, 2.0,
         'MixProp\nK-step\nPropagation',
         colors['mixprop'], fontsize=9)
arrow(ax, 10.0, 4.3, 11.0, 4.3)

# Spatial GCN
draw_box(ax, 11.0, 5.8, 2.0, 1.5,
         'Spatial\nAggregation\n(GCN)',
         colors['spatial'], fontsize=9)
arrow(ax, 6.8, 6.75, 11.0, 6.55)

# Fusion + GRU
draw_box(ax, 11.0, 1.0, 2.0, 1.5,
         'Temporal-\nSpatial Fusion\n+ GRU',
         '#B39DDB', fontsize=9)
arrow(ax, 11.5, 3.3, 11.5, 2.5)

# Step Embedding
draw_box(ax, 13.8, 5.5, 1.6, 0.8,
         'Step\nEmbedding',
         '#CE93D8', fontsize=8)
arrow(ax, 13.0, 6.55, 13.8, 5.9)

# ============ RIGHT SIDE: OUTPUT ============
draw_box(ax, 13.8, 3.5, 1.8, 1.8,
         'Residual\nHead\nMLP(·)',
         colors['residual'], fontsize=9)
arrow(ax, 13.5, 5.5, 14.5, 5.3)

# Output
draw_box(ax, 13.8, 1.0, 1.8, 1.5,
         'Output\nY_hat\n= X_last + Δ',
         colors['fusion'], fontsize=9)
arrow(ax, 14.7, 3.5, 14.7, 2.5)

# ============ CONNECTIONS ============
arrow(ax, 3.0, 7.25, 4.0, 6.75)
arrow(ax, 3.0, 3.25, 4.0, 3.3)

# ============ LEGEND ============
legend_x = 0.5
legend_y = -0.3
patches = [
    mpatches.Patch(facecolor=colors['input'], edgecolor='#424242', label='Input'),
    mpatches.Patch(facecolor=colors['embedding'], edgecolor='#424242', label='Embedding'),
    mpatches.Patch(facecolor=colors['temporal'], edgecolor='#424242', label='Temporal Encoder'),
    mpatches.Patch(facecolor=colors['spatial'], edgecolor='#424242', label='Spatial GCN'),
    mpatches.Patch(facecolor=colors['mixprop'], edgecolor='#424242', label='MixProp'),
    mpatches.Patch(facecolor=colors['residual'], edgecolor='#424242', label='Residual Head'),
    mpatches.Patch(facecolor=colors['weak_graph'], edgecolor='#424242', label='Weak Graph'),
    mpatches.Patch(facecolor=colors['adaptive'], edgecolor='#424242', label='Adaptive Graph'),
]
ax.legend(handles=patches, loc='upper center', fontsize=8, ncol=4,
          bbox_to_anchor=(0.5, -0.02), frameon=True, edgecolor='#424242')

# ============ ANNOTATIONS ============
# Stage labels at top
ax.text(1.75, 8.2, 'INPUT', ha='center', fontsize=9, fontweight='bold', color='#424242')
ax.text(5.4, 8.2, 'TEMPORAL', ha='center', fontsize=9, fontweight='bold', color='#424242')
ax.text(9.0, 8.2, 'SPATIAL', ha='center', fontsize=9, fontweight='bold', color='#424242')
ax.text(12.5, 8.2, 'FUSION', ha='center', fontsize=9, fontweight='bold', color='#424242')
ax.text(14.7, 8.2, 'OUTPUT', ha='center', fontsize=9, fontweight='bold', color='#424242')

# Vertical dashed lines separating stages
ax.plot([3.3, 3.3], [0.2, 8.0], 'k--', alpha=0.2, linewidth=1)
ax.plot([7.5, 7.5], [0.2, 8.0], 'k--', alpha=0.2, linewidth=1)
ax.plot([10.7, 10.7], [0.2, 8.0], 'k--', alpha=0.2, linewidth=1)
ax.plot([13.5, 13.5], [0.2, 8.0], 'k--', alpha=0.2, linewidth=1)

# Arrows between stages at top
ax.annotate('', xy=(3.3, 8.0), xytext=(1.75, 8.0),
            arrowprops=dict(arrowstyle='->', color='#424242', lw=1.5))
ax.annotate('', xy=(7.5, 8.0), xytext=(5.4, 8.0),
            arrowprops=dict(arrowstyle='->', color='#424242', lw=1.5))
ax.annotate('', xy=(10.7, 8.0), xytext=(9.0, 8.0),
            arrowprops=dict(arrowstyle='->', color='#424242', lw=1.5))
ax.annotate('', xy=(13.5, 8.0), xytext=(12.5, 8.0),
            arrowprops=dict(arrowstyle='->', color='#424242', lw=1.5))

plt.tight_layout()
plt.savefig('d:/works/Air_quality_in_data/LaTEX/picture/fig_graphprompt_architecture.png',
            dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print('Professional architecture diagram saved')