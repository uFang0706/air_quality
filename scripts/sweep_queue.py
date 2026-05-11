from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Job:
    name: str
    cmd: list[str]
    # optional path to metrics json to snapshot after job
    metrics_path: Path | None = None


def run_job(job: Job, root: Path, out_jsonl: Path) -> None:
    started = time.time()
    print("\n==> JOB", job.name)
    print("    CMD", " ".join(job.cmd))
    env = os.environ.copy()
    p = subprocess.run(job.cmd, cwd=str(root), env=env)
    ended = time.time()

    rec: dict[str, object] = {
        "job": job.name,
        "cmd": job.cmd,
        "returncode": int(p.returncode),
        "started_at": started,
        "ended_at": ended,
        "elapsed_s": ended - started,
    }
    if job.metrics_path is not None and job.metrics_path.exists():
        try:
            rec["metrics"] = json.loads(job.metrics_path.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            rec["metrics_read_error"] = repr(e)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text(out_jsonl.read_text(encoding="utf-8") + json.dumps(rec, ensure_ascii=False) + "\n" if out_jsonl.exists() else json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    # Prefer project venv if present (so CUDA torch is used).
    venv_py = root / ".venv" / "Scripts" / "python.exe"
    py = str(venv_py) if venv_py.exists() else sys.executable
    results = root / "results"
    out_jsonl = results / "sweeps.jsonl"

    # Horizon-1 sanity jobs（各自 --out_subdir，避免并行覆盖 metrics）
    jobs: list[Job] = [
        Job(
            name="B_stage_b_train_seed42",
            cmd=[
                py,
                str(root / "scripts" / "stage_b_train.py"),
                "--n_stations",
                "100",
                "--horizon",
                "1",
                "--max_epochs",
                "20",
                "--seed",
                "42",
                "--out_subdir",
                "sweep_b_h1_s42",
            ],
            metrics_path=results / "stage_b" / "sweep_b_h1_s42" / "stage_b_metrics.json",
        ),
        Job(
            name="C_stage_c_graphprompt_seed42",
            cmd=[
                py,
                str(root / "scripts" / "stage_c_graphprompt_train.py"),
                "--n_stations",
                "100",
                "--horizon",
                "1",
                "--max_epochs",
                "30",
                "--seed",
                "42",
                "--out_subdir",
                "sweep_cgp_h1_s42",
            ],
            metrics_path=results / "stage_c_graphprompt" / "sweep_cgp_h1_s42" / "stage_c_graphprompt_metrics.json",
        ),
        Job(
            name="B_stage_b_h7_seed42",
            cmd=[
                py,
                str(root / "scripts" / "stage_b_train.py"),
                "--n_stations",
                "100",
                "--horizon",
                "7",
                "--max_epochs",
                "25",
                "--seed",
                "42",
                "--out_subdir",
                "sweep_b_h7_s42",
            ],
            metrics_path=results / "stage_b" / "sweep_b_h7_s42" / "stage_b_metrics.json",
        ),
        Job(
            name="C_stage_c_graphprompt_h7_seed42",
            cmd=[
                py,
                str(root / "scripts" / "stage_c_graphprompt_train.py"),
                "--n_stations",
                "100",
                "--horizon",
                "7",
                "--max_epochs",
                "35",
                "--seed",
                "42",
                "--out_subdir",
                "sweep_cgp_h7_s42",
            ],
            metrics_path=results / "stage_c_graphprompt" / "sweep_cgp_h7_s42" / "stage_c_graphprompt_metrics.json",
        ),
    ]

    for job in jobs:
        run_job(job, root=root, out_jsonl=out_jsonl)

    print("\nDone. Sweep log:", str(out_jsonl))


if __name__ == "__main__":
    main()

