from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stage_a_train import LSTMForecaster, TinyTransformerForecaster  # noqa: E402
from stage_b_train import STGCN_GRU  # noqa: E402
from stage_c_train import AirFormerLite  # noqa: E402


def count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def fmt_bytes(b: int) -> str:
    b = float(b)
    for unit in ["B", "KB", "MB", "GB"]:
        if b < 1024 or unit == "GB":
            return (str(int(b)) + "B") if unit == "B" else ("{:.1f}" + unit).format(b)
        b /= 1024
    return "{:.1f}GB".format(b)


def main() -> None:
    # Stage A features = 11 pollutants + year + month = 13
    nfeat_a = 13
    horizon_a = 1

    models = [
        ("Stage A - LSTM", LSTMForecaster(n_features=nfeat_a, hidden=64, horizon=horizon_a)),
        ("Stage A - Transformer", TinyTransformerForecaster(n_features=nfeat_a, d_model=64, horizon=horizon_a)),
        ("Stage B - STGCN+GRU", STGCN_GRU(n_features=8, hidden=64, horizon=1)),
        ("Stage C - AirFormerLite", AirFormerLite(n_features=8, n_nodes=25, d_model=64, horizon=1, nhead=4, nlayers=2)),
    ]

    for name, m in models:
        n = count_params(m)
        size_f32 = n * 4
        print(f"{name}: params={n:,} (~{fmt_bytes(size_f32)} float32 weights)")


if __name__ == "__main__":
    main()

