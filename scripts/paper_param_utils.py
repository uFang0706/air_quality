"""
论文用：参数量对比、STGCN hidden 与 GraphPrompt 参数量对齐搜索。
需在项目根下、sys.path 含 scripts 时 import（由 paper_eval_suite / 命令行调用）。
"""

from __future__ import annotations

import torch.nn as nn


def count_trainable_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def stgcn_gru_from_scripts(n_features: int, hidden: int, horizon: int) -> nn.Module:
    from stage_b_train import STGCN_GRU

    return STGCN_GRU(n_features=n_features, hidden=hidden, horizon=horizon)


def graphprompt_from_scripts(
    n_features: int,
    n_nodes: int,
    *,
    d_model: int,
    horizon: int,
    nhead: int,
    nlayers_time: int,
    prompt_len: int,
    dropout: float,
    graph_emb_dim: int,
    graph_topk: int,
    alpha_weak: float,
    prop_steps: int,
) -> nn.Module:
    from stage_c_graphprompt_train import GraphPromptFormer

    return GraphPromptFormer(
        n_features=n_features,
        n_nodes=n_nodes,
        d_model=d_model,
        horizon=horizon,
        nhead=nhead,
        nlayers_time=nlayers_time,
        prompt_len=prompt_len,
        dropout=dropout,
        graph_emb_dim=graph_emb_dim,
        graph_topk=graph_topk,
        alpha_weak=alpha_weak,
        prop_steps=prop_steps,
    )


def suggest_stgcn_hidden_for_param_budget(
    n_features: int,
    n_nodes: int,
    horizon: int,
    c_model: nn.Module,
    *,
    h_min: int = 8,
    h_max: int = 2048,
) -> dict[str, int | float]:
    """
    在 [h_min, h_max] 内扫描 hidden，使 STGCN_GRU 可训练参数尽量接近 c_model（粗步长 + 邻域细扫）。
    """
    target = count_trainable_parameters(c_model)
    best_h, best_diff = h_min, float("inf")
    for h in range(h_min, h_max + 1, 4):
        cnt = count_trainable_parameters(stgcn_gru_from_scripts(n_features, h, horizon))
        diff = abs(cnt - target)
        if diff < best_diff:
            best_diff, best_h = diff, h
    for h in range(max(h_min, best_h - 24), min(h_max, best_h + 24) + 1):
        cnt = count_trainable_parameters(stgcn_gru_from_scripts(n_features, h, horizon))
        diff = abs(cnt - target)
        if diff < best_diff:
            best_diff, best_h = diff, h
    b_model = stgcn_gru_from_scripts(n_features, best_h, horizon)
    return {
        "suggested_hidden": int(best_h),
        "stgcn_params": count_trainable_parameters(b_model),
        "graphprompt_params": int(target),
        "abs_param_gap": float(best_diff),
    }
