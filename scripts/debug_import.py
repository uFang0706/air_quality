# -*- coding: utf-8 -*-
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

try:
    from stage_a_train import LSTMForecaster, TinyTransformerForecaster
    print("Imported stage_a models")
except Exception as e:
    print(f"Error importing stage_a: {e}")

try:
    from stage_b_train import STGCN_GRU
    print("Imported STGCN_GRU")
except Exception as e:
    print(f"Error importing stage_b: {e}")