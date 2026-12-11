"""Interpret the frozen R02 held-out predictions without selecting new models."""

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

import pandas as pd

from .data import by_scene_key, file_sha256, load_dataset
from .features import load_feature_manifest
from .final_r02_diagnostics import MODALITIES, diagnostic_tables, display_feature
from .final_r02_evaluation import ARMS, FINAL_OUTPUT
from .final_r02_figures import export_figures
from .final_r02_importance import REPEATS, SEED, compute_importance
from .final_r02_workflow import verify_files
from .io import fingerprint, read_json, write_csv, write_json
from .repository_layout import MAIN_OUTPUT
from .splits import load_split_manifest

INTERPRETATION = FINAL_OUTPUT / "interpretation"


def verify_frozen(root):
    """Check the complete Iteration 1 release and previously protected originals."""
    directory = root / FINAL_OUTPUT
    freeze = read_json(directory / "freeze_manifest.json")
    protected = read_json(directory / "validation/protected_files.json")
    if freeze["version"] != "r02_standardised_v1" or fingerprint(freeze["release_files"]) != freeze["release_sha256"]:
        raise ValueError("The R02 release checksum manifest is invalid.")
    verify_files(root, freeze["release_files"])
    verify_files(root, protected)
    return freeze, protected


def _directory(root):
    """Expose reporting in the version folder without adding files to its frozen inventory."""
    output = root / INTERPRETATION
    storage = root / MAIN_OUTPUT / "interpretation_r02"
    if output.is_symlink() and output.resolve() != storage:
        raise ValueError("The R02 reporting link points outside its expected output directory.")
    if not output.exists():
        storage.mkdir(parents=True, exist_ok=True)
        if not output.is_symlink():
            output.symlink_to("../interpretation_r02", target_is_directory=True)
    return output


def load_iteration_one(root):
    """Read verified Iteration 1 outputs for read-only execution of the main notebook."""
    freeze, _ = verify_frozen(root)
    directory = root / FINAL_OUTPUT
    models = root / MAIN_OUTPUT / "models" / freeze["version"]
    specification = read_json(directory / "final_model_specification.json")
    manifests = {arm: read_json(models / f"{arm}.json") for arm in ARMS}
    tables = {path.stem: pd.read_csv(path, float_precision="round_trip") for path in (directory / "tables").glob("*.csv")}
    return specification, manifests, tables, read_json(directory / "validation/protected_verification.json")


def _draws(root, output, frozen, freeze, *, workers, recompute):
    directory = output / "metadata"
    draws_path = directory / "importance_draws.csv"
    verify_path = directory / "importance_validation.json"
    signature = fingerprint({"frozen_release": freeze["release_sha256"], "repeats": REPEATS, "seed": SEED,
                             "implementation": file_sha256(Path(__file__).with_name("final_r02_importance.py"))})
    if draws_path.is_file() and verify_path.is_file() and not recompute:
        receipt = read_json(verify_path)
        if receipt.get("interpretation_signature") == signature and receipt.get("draws_sha256") == file_sha256(draws_path):
            return pd.read_csv(draws_path, float_precision="round_trip"), receipt
        if "interpretation_signature" in receipt:
            raise ValueError("The importance cache differs from its verified recipe or checksum.")
    draws, receipt = compute_importance(root, frozen, workers=workers)
    if draws_path.is_file():
        previous = pd.read_csv(draws_path, float_precision="round_trip")
        pd.testing.assert_frame_equal(draws, previous, check_exact=True)
        receipt["independent_repeat_equal"] = True
    else:
        write_csv(draws_path, draws)
        receipt["independent_repeat_equal"] = False
    receipt.update(interpretation_signature=signature, draws_sha256=file_sha256(draws_path))
    write_json(verify_path, receipt)
    return draws, receipt


def _importance_tables(root, spec, draws):
    summary = draws.groupby(["arm", "perturbation", "input"], sort=False, as_index=False).agg(
        repeats=("repeat", "size"), mean_decrease_pp=("ba_decrease_pp", "mean"),
        sd_permutation_pp=("ba_decrease_pp", "std"),
        perm_lower_pp=("ba_decrease_pp", lambda values: values.quantile(.025)),
        perm_upper_pp=("ba_decrease_pp", lambda values: values.quantile(.975)),
        moved_participant_fraction=("moved_participant_fraction", "first"),
        changed_scene_fraction=("changed_scene_fraction", "first"))
    source = root / FINAL_OUTPUT / "tables"
    retained = pd.read_csv(source / "fold_component_features.csv").query("used == True")
    directory = {arm: set(spec["refits"][arm]["features"]["direct_sensor_features"]) for arm in ARMS}
    raw = summary.loc[summary.perturbation.eq("Raw sensor feature")].copy()
    raw["display_name"] = raw["input"].map(display_feature)
    native, active = [], []
    for row in raw.itertuples():
        stem = row.input.rsplit("_", 1)[0]
        use = retained.loc[retained.arm.eq(row.arm)]
        native.append(use.loc[use.feature.eq(row.input), "outer_fold"].nunique())
        active.append(use.loc[use.feature.isin((row.input, f"{stem}_midrange", f"{stem}_range")), "outer_fold"].nunique())
    raw["raw_retained_folds"] = native
    raw["raw_or_derived_dependency_folds"] = active
    raw["retained_in_deployment"] = [row.input in directory[row.arm] for row in raw.itertuples()]
    modality = summary.loc[summary.perturbation.isin(("Direct modality", "End-to-end modality"))].copy()
    modality["display_name"] = modality["input"].map(MODALITIES)
    valence = summary.loc[summary.perturbation.eq("Valence bit")].copy()
    return raw, modality, valence


def _write_summary(output, tables, signals, modalities, bit, checks):
    metrics = tables["performance"].set_index("arm")
    contrast = tables["participant_bootstrap"].query("comparison == 'E02 − E01' and metric == 'balanced_accuracy'").iloc[0]
    cases = tables["valence_paired_outcomes"].set_index("outcome")["scenes"]
    people = tables["valence_participant_outcomes"].set_index("outcome")["participants"]
    leading = signals.loc[signals.groupby("arm")["mean_decrease_pp"].idxmax()].set_index("arm")
    grouped = modalities.loc[modalities.perturbation.eq("Direct modality")].set_index(["arm", "input"])
    end = modalities.loc[modalities.perturbation.eq("End-to-end modality")].set_index("input")
    bit = bit.iloc[0]
    scene = tables["scene_differences"].set_index("scene")["balanced_accuracy_difference_pp"]
    by_scene = tables["scene_performance"].pivot(index="scene", columns="arm", values="balanced_accuracy")
    lowest = by_scene["E02"].idxmin()
    boundary = tables["midpoint_errors"].set_index(["encoded_target", "near_midpoint"])
    status = tables["upstream_valence_correctness"].set_index("status")
    observations = f"""# Frozen R02 interpretation

## Held-out performance

| Arm | Balanced accuracy | Accuracy | Macro precision | Macro F1 | Low recall | High recall | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for arm in ARMS:
        r = metrics.loc[arm]
        observations += (f"| {arm} | {r.balanced_accuracy:.2%} | {r.accuracy:.2%} | {r.macro_precision:.2%} "
                         f"| {r.macro_f1:.2%} | {r.low_recall:.2%} | {r.high_recall:.2%} | {r.roc_auc:.3f} |\n")
    observations += f"""
Matched E02 minus E01 balanced accuracy was **{100*contrast.estimate:+.2f} pp** (95% CI {100*contrast.ci_lower:+.2f} to {100*contrast.ci_upper:+.2f}). The paired bootstrap resamples participants with all four scenes. Its intervals condition on the 384 saved held-out rows per arm and exclude uncertainty from retrospective selection across experiments.

## Sensor feature and modality sensitivity

**{leading.loc['E02', 'display_name']}** produced the largest mean E02 balanced-accuracy decrease among individual raw inputs ({leading.loc['E02', 'mean_decrease_pp']:.2f} pp). The most sensitive E01 input was **{leading.loc['E01', 'display_name']}** ({leading.loc['E01', 'mean_decrease_pp']:.2f} pp). For E02, grouped facial activation produced a {grouped.loc[('E02', 'facial_activation'), 'mean_decrease_pp']:.2f} pp mean decrease with the Valence bit held fixed and {end.loc['facial_activation', 'mean_decrease_pp']:.2f} pp when Valence was recomputed through the original fold-specific stack. Grouped breathing produced {grouped.loc[('E02', 'breathing'), 'mean_decrease_pp']:.2f} pp directly and {end.loc['breathing', 'mean_decrease_pp']:.2f} pp end to end. Expression and EMG were the strongest direct grouped inputs in E01.

Each perturbed block uses a one-to-one mapping of participant donors at the same scene positions. Donor sensor values come from other held-out participant blocks and may have appeared in the receiving model’s training set. Donor labels are excluded from the calculation of perturbed predictions. Single-extremum permutations preserve its original missingness pattern and keep minima at or below maxima. This constrains the permutations and can reduce the amount of variation for some features. FS02 derives both the midrange and range again from the perturbed extrema. Grouped modality permutation preserves relationships between inputs within the modality. Reported permutation SDs and central 95% permutation ranges describe variability across {checks['repeats']} fixed perturbations. Correlation and deterministic feature relationships can distribute importance across inputs. Negative values indicate higher balanced accuracy under the perturbation. These measures describe dataset- and model-specific sensitivity.

## Predicted Valence and errors

E02 corrected {cases['corrected']} E01 errors and introduced {cases['introduced']} errors. Both arms correctly classified {cases['both_correct']} scenes and missed {cases['both_incorrect']}. E02 improved classification for {people['Improved']} participants, worsened it for {people['Worsened']}, and left {people['Unchanged']} unchanged. Permuting just E02's Valence bit reduced average balanced accuracy by {bit.mean_decrease_pp:.2f} pp (central permutation range {bit.perm_lower_pp:+.2f} to {bit.perm_upper_pp:+.2f}). This sensitivity of the fixed E02 fold models answers a different predictive question from the matched E02–E01 comparison, whose architectures and fits can differ.

The largest scene-level E02 gain was {scene.idxmax()} ({scene.max():+.2f} pp). {lowest} had the lowest E02 balanced accuracy ({by_scene.loc[lowest, 'E02']:.2%}). Happiness contained only seven Low scenes, making its Low recall and balanced accuracy sensitive to a few decisions. For High Empathy scenes, E02's error rate was {boundary.loc[(1, True), 'E02_error_rate']:.1%} near the midpoint (1.7–2.3) and {boundary.loc[(1, False), 'E02_error_rate']:.1%} farther away. For Low Empathy the rates were {boundary.loc[(0, True), 'E02_error_rate']:.1%} and {boundary.loc[(0, False), 'E02_error_rate']:.1%}. Among valid binary Valence ratings, E02 error rates were {status.loc['Correct binary Valence', 'E02_error_rate']:.1%} with correct Valence and {status.loc['Incorrect binary Valence', 'E02_error_rate']:.1%} with incorrect Valence. Medium and out-of-scale ratings have separate descriptive rows.

## Scope and provenance

The held-out interpretation uses the nested-selected R02 winners and their original preprocessing, thresholds and Valence producers. The two full-development refits use early fusion with 23 FS01 sensor inputs. E02 adds the binary Valence output as its 24th classifier input. The deployment fits have a separate 36-column raw input contract, and the frozen Valence stack has its own upstream feature contract.

The procedure was nominated retrospectively. The 58.75% result remains a development-cohort estimate and requires independent validation. The results do not establish superiority or causal physiological relationships. The model, predictions, thresholds, feature manifests and original data retain their frozen checksums.
"""
    (output / "summary.md").write_text(observations, encoding="utf-8")
    return observations


def interpret_frozen(root, *, workers=1, recompute=False):
    if workers < 1:
        raise ValueError("Choose at least one interpretation worker.")
    freeze, protected = verify_frozen(root)
    output = _directory(root)
    with (output / ".interpretation.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        frozen = root / FINAL_OUTPUT
        spec = read_json(frozen / "final_model_specification.json")
        features = load_feature_manifest(root / "valence_model/feature_manifest.json")
        frame = load_dataset(root / spec["dataset"], features.original)
        folds = load_split_manifest(root / MAIN_OUTPUT / "validation/splits/nested_participant_splits.json",
                                    frame, freeze["dataset_sha256"])
        predictions = {arm: by_scene_key(pd.read_csv(frozen / "predictions" / f"{arm}.csv", float_precision="round_trip"))
                       for arm in ARMS}
        tables = diagnostic_tables(root, spec, frame, predictions, folds)
        draws, check = _draws(root, output, predictions, freeze, workers=workers, recompute=recompute)
        feature, modality, bit = _importance_tables(root, spec, draws)
        table_index = []

        def catalogue(path, role, rows):
            table_index.append({"role": role, "path": path.relative_to(root).as_posix(), "rows": rows})

        for name, table in tables.items():
            folder = "prediction_diagnostics" if name in {
                "valence_paired_outcomes", "valence_participant_outcomes", "valence_participant_change_distribution",
                "scene_performance", "scene_differences", "score_level_errors", "midpoint_errors", "upstream_valence_correctness",
            } else "tables"
            path = output / folder / f"{name}.csv"
            write_csv(path, table)
            catalogue(path, folder, len(table))
        for file, table in (("feature_importance/raw_sensor_importance.csv", feature),
                            ("modality_importance/grouped_modality_importance.csv", modality),
                            ("prediction_diagnostics/valence_bit_importance.csv", bit)):
            path = output / file
            write_csv(path, table)
            catalogue(path, "Permutation summary", len(table))
        catalogue(output / "metadata/importance_draws.csv", "Permutation draws", len(draws))
        importance = pd.concat((feature, modality), ignore_index=True)
        figures = export_figures(root, output, tables, predictions, importance)
        for row in figures.itertuples():
            source = root / row.source
            catalogue(source, "Figure source", len(pd.read_csv(source)))
        write_csv(output / "table_inventory.csv", pd.DataFrame(table_index))
        summary = _write_summary(output, tables, feature, modality, bit, check)
        final_freeze, final_protected = verify_frozen(root)
        if freeze != final_freeze or protected != final_protected:
            raise ValueError("Interpretation changed a protected checksum manifest.")
        write_json(output / "metadata/protected_verification.json", {
            "version": freeze["version"], "release_sha256": freeze["release_sha256"],
            "freeze_manifest_file_sha256": file_sha256(frozen / "freeze_manifest.json"),
            "release_files_verified": len(freeze["release_files"]), "protected_files_verified": len(protected),
            "frozen_valence_files_verified": sum(path.startswith("valence_model/") for path in protected),
        })
    return tables, feature, modality, bit, figures, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--recompute-importance", action="store_true")
    args = parser.parse_args()
    tables, _, _, _, _, _ = interpret_frozen(Path.cwd(), workers=args.workers, recompute=args.recompute_importance)
    print(tables["performance"][["arm", "balanced_accuracy", "roc_auc", "accuracy"]].to_string(index=False))


if __name__ == "__main__":
    main()
