from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path
    datasets: Path
    results: Path
    docs_assets: Path
    latex_picture: Path


def get_paths() -> Paths:
    root = Path(__file__).resolve().parents[2]
    return Paths(
        root=root,
        datasets=root / "datasets",
        results=root / "results",
        docs_assets=root / "docs" / "assets",
        latex_picture=root / "LaTEX" / "picture",
    )


def stage_output_dir(paths: Paths, stage: str, out_subdir: str | None = None) -> Path:
    """results/{stage}/ 或 results/{stage}/{subdir}/（subdir 会去掉危险片段）。"""
    base = paths.results / stage
    if out_subdir:
        s = out_subdir.strip().replace("\\", "/").split("/")[-1]
        if ".." in s or not s:
            s = "run"
        base = base / s
    return base

