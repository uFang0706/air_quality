# -*- coding: utf-8 -*-
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stage_a_train import LSTMForecaster, TinyTransformerForecaster
from stage_b_train import STGCN_GRU
from stage_c_train import AirFormerLite
from stage_c_graphprompt_train import GraphPromptFormer

def count_params(m):
    return sum(p.numel() for p in m.parameters())

def fmt_params(n):
    if n >= 1e6:
        return f"{n/1e6:.2f}M"
    elif n >= 1e3:
        return f"{n/1e3:.1f}K"
    return str(n)

# Model configs matching paper settings
nfeat_a = 13  # 11 pollutants + year + month
horizon_a = 1

models = [
    ("LSTM (方案A)", LSTMForecaster(n_features=nfeat_a, hidden=64, horizon=horizon_a)),
    ("TinyTransformer (方案A)", TinyTransformerForecaster(n_features=nfeat_a, d_model=64, horizon=horizon_a)),
    ("GCN+GRU (方案B)", STGCN_GRU(n_features=8, hidden=64, horizon=1)),
    ("AirFormerLite (方案C)", AirFormerLite(n_features=8, n_nodes=25, d_model=64, horizon=1, nhead=4, nlayers=2)),
]

for name, m in models:
    n = count_params(m)
    print(f"{name}: {fmt_params(n)} 参数 (~{n*4/1024:.1f}KB float32)")

# GraphPromptFormer (approximate for 50 stations)
gpf = GraphPromptFormer(
    n_nodes=50, n_features=8, d_model=64,
    nlayers_time=4, nhead=4,
    graph_emb_dim=16, graph_topk=40,
    prop_steps=3, alpha_weak=0.15,
    dropout=0.1, horizon=24
)
n = count_params(gpf)
print(f"GraphPromptFormer: {fmt_params(n)} 参数 (~{n*4/1024/1024:.2f}MB float32)")