"""
论文向：多随机种子重复训练（协议 v1）并汇总测试 RMSE/MAE 的均值±标准差。

示例::

  .venv\\Scripts\\python scripts/paper_multiseed_run.py --seeds 42,43,44 --run_train

每个 seed 写入独立子目录 ``<协议id>_seed<seed>``，避免互相覆盖。
训练完成后可再跑 ``paper_eval_suite.py --artifact_subdir <同上>`` 生成分层/bootstrap 报告。
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from paper_protocol_run import PAPER_PROTOCOL_V1, build_commands  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--protocol", type=str, default="v1", choices=["v1"])
    p.add_argument("--seeds", type=str, default="42,43,44,45,46", help="逗号分隔 seed 列表")
    p.add_argument("--run_train", action="store_true", help="对每个 seed 依次跑 Stage B 与 GraphPrompt")
    p.add_argument("--out", type=Path, default=None, help="汇总 JSON 路径")
    args = p.parse_args()

    if args.protocol != "v1":
        raise SystemExit("unknown protocol")
    proto = dict(PAPER_PROTOCOL_V1)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if not seeds:
        raise SystemExit("empty --seeds")

    root = ROOT
    results = root / "results" / "paper_protocol"
    results.mkdir(parents=True, exist_ok=True)

    per_seed: list[dict[str, object]] = []
    rc_b_list: list[int] = []
    rc_c_list: list[int] = []

    for s in seeds:
        sub = f"{proto['id']}_seed{s}"
        cmd_b, cmd_c = build_commands(root, proto, seed=s, out_subdir=sub)
        rec: dict[str, object] = {"seed": s, "out_subdir": sub, "cmd_b": cmd_b, "cmd_c": cmd_c}
        if args.run_train:
            print("\n>>> Seed", s, "Stage B ...")
            r1 = subprocess.run(cmd_b, cwd=str(root))
            print(">>> returncode B:", r1.returncode)
            print(">>> Seed", s, "Stage C ...")
            r2 = subprocess.run(cmd_c, cwd=str(root))
            print(">>> returncode C:", r2.returncode)
            rc_b_list.append(int(r1.returncode))
            rc_c_list.append(int(r2.returncode))
            mb = root / "results" / "stage_b" / sub / "stage_b_metrics.json"
            mc = root / "results" / "stage_c_graphprompt" / sub / "stage_c_graphprompt_metrics.json"
            if mb.is_file():
                rec["stage_b_metrics"] = json.loads(mb.read_text(encoding="utf-8")).get("metrics")
            if mc.is_file():
                rec["stage_c_metrics"] = json.loads(mc.read_text(encoding="utf-8")).get("metrics")
        per_seed.append(rec)

    def collect(key: str, metrics_key: str) -> dict[str, float | None]:
        xs: list[float] = []
        for r in per_seed:
            m = r.get(metrics_key)
            if isinstance(m, dict) and m.get(key) is not None and np.isfinite(m[key]):
                xs.append(float(m[key]))
        if len(xs) == 0:
            return {"n": 0.0, "mean": None, "std_sample": None, "min": None, "max": None}
        if len(xs) == 1:
            return {"n": 1.0, "mean": float(xs[0]), "std_sample": None, "min": float(xs[0]), "max": float(xs[0])}
        return {
            "n": float(len(xs)),
            "mean": float(np.mean(xs)),
            "std_sample": float(statistics.stdev(xs)),
            "min": float(np.min(xs)),
            "max": float(np.max(xs)),
        }

    summary: dict[str, object] = {
        "protocol_id": proto["id"],
        "seeds": seeds,
        "run_train": bool(args.run_train),
        "per_seed": per_seed,
        "aggregate": {
            "stage_b": {"rmse": collect("rmse", "stage_b_metrics"), "mae": collect("mae", "stage_b_metrics")},
            "stage_c_graphprompt": {"rmse": collect("rmse", "stage_c_metrics"), "mae": collect("mae", "stage_c_metrics")},
        },
    }
    if args.run_train:
        summary["returncodes"] = {"stage_b": rc_b_list, "stage_c": rc_c_list}

    out_path = args.out or (results / f"multiseed_{proto['id']}.json")
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nWrote:", out_path)
    print(json.dumps(summary["aggregate"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
