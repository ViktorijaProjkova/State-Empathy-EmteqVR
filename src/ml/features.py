"""Sensor feature definitions and descriptive diagnostics for the study."""

from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODALITY_LABELS = {
    "facial_activation": "Facial activation",
    "emg_activation": "EMG activation",
    "expression": "Expression",
    "breathing": "Breathing",
    "hrv": "HRV",
}
FEATURE_ORIGINS = {
    "facial_activation": "Emotion AI Engine (EMG-derived facial activation)",
    "emg_activation": "Facial EMG (calibrated muscle activation)",
    "expression": "Emotion AI Engine (EMG-derived expression intensity)",
    "breathing": "PPG (derived breathing rate)",
    "hrv": "PPG (derived heart rate and beat intervals)",
}
NEAR_CONSTANT_SHARE = 0.99
HIGH_CORRELATION = 0.95


def empathy_feature_name(name: str) -> str:
    """Name the export's engineered extrema midpoint explicitly."""
    return name.removesuffix("_mean") + "_midrange" if name.endswith("_mean") else name


@dataclass(frozen=True)
class FeatureManifest:
    """Keep the explicit, exported column order and modality membership."""

    original: tuple[str, ...]
    extended: tuple[str, ...]
    modalities: dict[str, tuple[str, ...]]

    @property
    def pairs(self) -> tuple[str, ...]:
        """Return the stems of the verified minimum and maximum pairs."""
        return tuple(name.removesuffix("_min") for name in self.original if name.endswith("_min"))

    def groups(self, representation: str) -> dict[str, tuple[str, ...]]:
        """Return modality columns for either FS01 or FS02 in their exported order."""
        columns = set(self.columns(representation))
        return {name: tuple(column for column in group if column in columns)
                for name, group in self.modalities.items()}

    def columns(self, representation: str) -> tuple[str, ...]:
        """Select the explicit sensor-only column order."""
        return {"FS01": self.original, "FS02": self.extended}[representation]


def load_feature_manifest(path: Path) -> FeatureManifest:
    """Load and verify the original Valence and Arousal feature contract."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    manifest = FeatureManifest(
        tuple(payload["raw_feature_order"]),
        tuple(map(empathy_feature_name, payload["engineered_feature_order"])),
        {key: tuple(map(empathy_feature_name, values))
         for key, values in payload["modality_feature_order"].items()},
    )
    paired_columns = {f"{stem}_{suffix}" for stem in manifest.pairs for suffix in ("min", "max")}
    derived = tuple(f"{stem}_{suffix}" for stem in manifest.pairs for suffix in ("midrange", "range"))
    grouped_columns = [name for group in manifest.modalities.values() for name in group]
    if (
        len(manifest.original) != 36 or len(manifest.pairs) != 18
        or set(manifest.original) != paired_columns
        or manifest.extended != manifest.original + derived
        or set(manifest.modalities) != set(MODALITY_LABELS)
        or sorted(grouped_columns) != sorted(manifest.extended)
        or payload["derived_rules"] != {"mean": "(min + max) / 2", "range": "max - min"}
    ):
        raise ValueError("The Valence manifest differs from the expected 36/72-feature contract.")
    for columns in manifest.modalities.values():
        for stem in manifest.pairs:
            expected = {f"{stem}_{suffix}" for suffix in ("min", "max", "midrange", "range")}
            if expected.intersection(columns) and not expected.issubset(columns):
                raise ValueError(f"The extrema and derived features for {stem} span multiple groups.")
    return manifest


def sensor_features(
    frame: pd.DataFrame, manifest: FeatureManifest, representation: str,
) -> pd.DataFrame:
    """Construct the representation without fitting any transformations or removing rows."""
    columns = manifest.columns(representation)
    if representation == "FS01":
        return frame.loc[:, list(columns)].copy()

    from valence_model.pipeline import engineer_features

    extended = engineer_features(frame, manifest.original).rename(columns=empathy_feature_name)
    if tuple(extended.columns) != columns:
        raise ValueError("Valence engineering returned columns that differ from the manifest.")
    return extended


def feature_inventory(manifest: FeatureManifest, representation: str) -> pd.DataFrame:
    """Describe each feature in modality order, with stable heatmap indices."""
    rows = []
    for modality, columns in manifest.groups(representation).items():
        for column in columns:
            stem, statistic = column.rsplit("_", 1)
            origin = FEATURE_ORIGINS[modality]
            if stem in {"breathingrate_imu_motionintensity", "hrv_imu_motionintensity"}:
                origin = "IMU (derived motion intensity)"
            rows.append({
                "feature": column, "heatmap_id": len(rows) + 1, "modality": modality,
                "modality_label": MODALITY_LABELS[modality], "origin": origin,
                "extrema_pair": stem, "statistic": statistic,
            })
    return pd.DataFrame(rows).set_index("feature")


def feature_audit(features: pd.DataFrame) -> pd.DataFrame:
    """Measure missingness, finite-value spread and concentration without filtering inputs."""
    rows = []
    for name, column in features.items():
        finite = column[np.isfinite(column)]
        frequencies = finite.value_counts()
        distinct = len(frequencies)
        share = frequencies.iloc[0] / len(finite) if distinct else np.nan
        rows.append({
            "feature": name, "dtype": str(column.dtype),
            "missing": int(column.isna().sum()), "infinite": int(np.isinf(column).sum()),
            "finite": len(finite), "distinct_finite": distinct,
            "minimum": finite.min(), "maximum": finite.max(),
            "observed_span": finite.max() - finite.min(), "sample_sd": finite.std(),
            "most_common_finite_share": share, "constant": distinct == 1,
            "near_constant": distinct > 1 and share >= NEAR_CONSTANT_SHARE,
        })
    return pd.DataFrame(rows).set_index("feature")


def extrema_audit(features: pd.DataFrame, manifest: FeatureManifest) -> pd.DataFrame:
    """Check for reversed extrema and report how many pairs could be compared."""
    rows = []
    for stem in manifest.pairs:
        minimum, maximum = features[f"{stem}_min"], features[f"{stem}_max"]
        comparable = np.isfinite(minimum) & np.isfinite(maximum)
        rows.append({
            "pair": stem, "minimum_feature": minimum.name, "maximum_feature": maximum.name,
            "comparable_rows": int(comparable.sum()), "non_comparable_rows": int((~comparable).sum()),
            "reversed_extrema_rows": int((comparable & minimum.gt(maximum)).sum()),
        })
    return pd.DataFrame(rows).set_index("pair")


def redundancy_audit(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute pairwise Spearman correlations and flag duplicates and derived dependencies."""
    finite = features.where(np.isfinite(features))
    correlation = finite.corr(method="spearman")
    rows = []
    for first, second in combinations(features.columns, 2):
        rho = correlation.at[first, second]
        exact = features[first].eq(features[second]) | (
            features[first].isna() & features[second].isna()
        )
        same_pair = first.rsplit("_", 1)[0] == second.rsplit("_", 1)[0]
        derived = same_pair and any(
            column.endswith(("_midrange", "_range")) for column in (first, second)
        )
        rows.append({
            "feature_1": first, "feature_2": second, "spearman_rho": rho,
            "pairwise_finite_rows": int((finite[first].notna() & finite[second].notna()).sum()),
            "high_correlation": abs(rho) >= HIGH_CORRELATION, "exact_duplicate": bool(exact.all()),
            "same_extrema_pair": same_pair, "shared_derived_dependency": derived,
        })
    return correlation, pd.DataFrame(rows)
