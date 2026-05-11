from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("\n==>", " ".join(cmd))
    subprocess.check_call(cmd)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    venv_py = root / ".venv" / "Scripts" / "python.exe"
    py = str(venv_py) if venv_py.exists() else sys.executable

    run([py, str(root / "scripts" / "stage_a_train.py")])
    run([py, str(root / "scripts" / "stage_b_train.py")])
    run([py, str(root / "scripts" / "stage_c_train.py")])
    run([py, str(root / "scripts" / "stage_c_graphprompt_train.py")])


if __name__ == "__main__":
    main()
