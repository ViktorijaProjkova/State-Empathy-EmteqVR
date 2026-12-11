"""Resolve canonical output locations and restore archived path compatibility."""

import argparse
import os
from pathlib import Path

from .io import read_json

MAIN_OUTPUT = Path("outputs/07_ml_multimodal_fusion")
EXPERIMENT_OUTPUT = Path("outputs/experiments")
LAYOUT = Path("configs/research_output_layout.json")
FUSION_ARCHIVE_VIEW = EXPERIMENT_OUTPUT / "06_multimodal_fusion_and_ensembles/multimodal_fusion_optimisation"


def _link(alias: Path, target: Path, root: Path) -> None:
    alias.parent.mkdir(parents=True, exist_ok=True)
    if alias.is_symlink() and alias.resolve() == target.resolve():
        return
    if alias.exists() or alias.is_symlink():
        raise FileExistsError(f"Archive path already in use at {alias.relative_to(root)}.")
    alias.symlink_to(os.path.relpath(target, alias.parent), target_is_directory=target.is_dir())


def restore_archive_paths(root: Path, *, strict=True) -> None:
    """Use relative links to preserve archived path provenance without copying artifacts."""
    outputs = root / "outputs"
    legacy = outputs / ".legacy"
    routes = read_json(root / LAYOUT)
    names = set()
    for old, new in routes.items():
        alias, target = legacy / old, outputs / new
        if not target.exists():
            if strict:
                raise FileNotFoundError(f"Restore the archived artifact at {target.relative_to(root)}.")
            continue
        _link(alias, target, root)
        names.add(Path(old).parts[0])
    for name in sorted(names):
        _link(outputs / name, legacy / name, root)
    fusion = root / MAIN_OUTPUT / "evaluation"
    if fusion.is_dir():
        _link(root / FUSION_ARCHIVE_VIEW, fusion, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    restore_archive_paths(parser.parse_args().root.resolve())


if __name__ == "__main__":
    main()
