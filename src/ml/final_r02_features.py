"""Enumerate the frozen sensor inputs and describe outer-fold R02 retention."""

import pandas as pd

from .extended_sensor_features import signal_spec
from .features import feature_inventory, load_feature_manifest
from .final_r02_evaluation import ARMS
from .io import write_csv

AGGREGATION = {
    "min": "Minimum finite value in the archived trimmed scene window",
    "max": "Maximum finite value in the archived trimmed scene window",
    "midrange": "(Minimum + maximum) / 2",
    "range": "Maximum - minimum",
}


def sensor_inventory(root, frame):
    """Join the frozen 36/72 feature contract with audited source channel and units."""
    manifest = load_feature_manifest(root / "valence_model/feature_manifest.json")
    signals = {signal.stem: signal for signal in signal_spec(root)}
    basic = feature_inventory(manifest, "FS02").loc[list(manifest.columns("FS02"))]
    rows = []
    for position, (name, item) in enumerate(basic.iterrows(), 1):
        signal = signals[item.extrema_pair]
        direct = name in manifest.original
        if item.modality != signal.modality or (direct and not pd.api.types.is_numeric_dtype(frame[name])):
            raise ValueError(f"Source feature metadata mismatch for {name}.")
        rows.append({"feature": name, "position_fs01": position if direct else None, "position_fs02": position,
                     "modality": item.modality, "source_stream": signal.file_type, "source_channel": signal.channel,
                     "expression_category": signal.category, "statistic": item.statistic,
                     "aggregation": AGGREGATION[item.statistic], "units": signal.units,
                     "fs01": direct, "fs02": True, "derivation": "extracted" if direct else "algebraic",
                     "source_metadata": "Frozen Valence manifest and previously verified Split-6 signal definitions"})
    table = pd.DataFrame(rows)
    table["position_fs01"] = table["position_fs01"].astype("Int64")
    return table


def summarise_retention(output, run, records, inventory):
    """Count eligible representations, filtering outcomes and final feature use."""
    components, folds, counts, categories, feature_rows = [], [], [], [], []
    names = inventory["feature"].tolist()
    modalities = inventory.set_index("feature")["modality"].to_dict()
    for record in records:
        for arm in ARMS:
            payload = record["arms"][arm]["fit"]
            fit = payload["metadata"]
            candidate = fit["selected_pipeline"]
            representation = candidate["representation"]
            config = run.fusion.arms[arm].configuration
            chosen_rep = set(config["sensor_columns"][representation])
            used = set().union(*(set(field["retained"]) for field in payload["sensor_components"].values()))
            if not used <= chosen_rep:
                raise ValueError("A selected component has sensor features outside its declared representation.")
            identity = {"arm": arm, "outer_fold": record["fold"]}
            for name in names:
                feature_rows.append({**identity, "feature": name, "modality": modalities[name],
                                     "eligible_in_candidate_panel": True, "eligible_in_selected_representation": name in chosen_rep,
                                     "survived_selected_preprocessing": name in used, "used_by_selected_architecture": name in used})
            for modality in run.fusion.modality_inputs[representation]:
                count = sum(modalities[name] == modality for name in used)
                counts.append({**identity, "modality": modality, "unique_retained": count, "represented": count > 0})
            freq = {"representation": representation, "architecture": candidate["architecture"],
                    "fusion_classifier": candidate["model"]}
            for component, field in payload["sensor_components"].items():
                retained = set(field["retained"])
                for name in field["eligible"]:
                    components.append({**identity, "component": component, "filter": field["filter"],
                                       "feature": name, "modality": modalities[name], "eligible": True,
                                       "survived_preprocessing": name in retained, "used": name in retained})
                freq[f"{component}_filter"] = field["filter"]
            profile_name = candidate.get("profile")
            if profile_name:
                profile = config["plan"]["modality_profiles"][profile_name]
                freq.update({"base_profile": profile_name, "base_classifier": profile["model"]})
            categories.extend({"arm": arm, "category": category, "value": value} for category, value in freq.items())
            folds.append({**identity, **freq, "candidate_key": fit["candidate_key"], "unique_sensor_features": len(used),
                          "sensor_features_direct_to_fusion": sum(name in used for name in fit["selected_features"]),
                          "final_classifier_features": len(fit["selected_features"]), "threshold_candidate": fit["threshold_candidate"]})
    outcome = pd.DataFrame(feature_rows)
    staged = pd.DataFrame(components)
    by_feature = outcome.groupby(["arm", "feature", "modality"], sort=False, as_index=False).agg(
        candidate_eligible_folds=("eligible_in_candidate_panel", "sum"),
        eligible_selected_representation_folds=("eligible_in_selected_representation", "sum"),
        survived_preprocessing_folds=("survived_selected_preprocessing", "sum"),
        used_selected_architecture_folds=("used_by_selected_architecture", "sum"))
    by_component = staged.groupby(["arm", "component", "feature", "modality"], sort=False, as_index=False).agg(
        eligible_folds=("eligible", "sum"), survived_preprocessing_folds=("survived_preprocessing", "sum"),
        used_folds=("used", "sum"))
    coverage = pd.DataFrame(counts)
    tables = {"candidate_sensor_manifest": inventory, "fold_feature_counts": pd.DataFrame(folds),
              "fold_modality_counts": coverage,
              "modality_coverage": coverage.groupby(["arm", "modality"], as_index=False).agg(
                  represented_folds=("represented", "sum"), mean_retained=("unique_retained", "mean"),
                  minimum_retained=("unique_retained", "min"), maximum_retained=("unique_retained", "max")),
              "selection_frequencies": pd.DataFrame(categories).groupby(["arm", "category", "value"], as_index=False).size(),
              "feature_retention": by_feature, "feature_retention_by_component": by_component,
              "fold_component_features": staged}
    for name, table in tables.items():
        write_csv(output / "tables" / f"{name}.csv", table)
    return tables
