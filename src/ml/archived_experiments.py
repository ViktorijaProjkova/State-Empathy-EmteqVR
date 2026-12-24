"""Read and verify archived experiment panels without launching model fits."""

from pathlib import Path

import pandas as pd

from .feature_selection_stability import _verified_record


def archive_inventory(phase: Path) -> pd.DataFrame:
    """Verify each stored configuration and its prediction and fit-artifact checksums."""
    groups = []
    for configs in sorted(phase.rglob("configurations")):
        ids = sorted(configs.glob("*.json"))
        if not ids:
            continue
        coverages = set()
        for item in ids:
            _, _, result = _verified_record(configs.parent, item.stem)
            coverages.add((result["observations"], result["participants"]))
        if len(coverages) != 1:
            raise ValueError(f"Archive has inconsistent cohort coverage in {configs.parent}.")
        observations, participants = coverages.pop()
        groups.append({"archive_group": configs.parent.relative_to(phase).as_posix(),
                       "verified_configurations": len(ids), "observations_per_fit": observations,
                       "participants_per_fit": participants})
    if not groups:
        raise FileNotFoundError(f"No fingerprints to verify under {phase}.")
    return pd.DataFrame(groups)
