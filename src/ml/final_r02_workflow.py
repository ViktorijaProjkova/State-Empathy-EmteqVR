"""Run or verify the final exploratory R02 release, including deployment."""

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .data import file_sha256
from .final_r02_deployment import export_final_refits, load_final_model, select_refits
from .final_r02_evaluation import (
    ARMS, FINAL_CONFIG, FINAL_OUTPUT, evaluate_r02, prepare_final_run, replay_r02,
)
from .final_r02_features import sensor_inventory, summarise_retention
from .io import fingerprint, read_json, write_csv, write_json
from .repository_layout import MAIN_OUTPUT

ARCHIVED_NOTEBOOK = Path("notebooks/experiments/07_multimodal_fusion_iteration_3_archive.ipynb")


def protected_inventory(root, output, directory):
    path = output / "validation/protected_files.json"
    if path.is_file():
        return read_json(path)
    files = {file for glob in ("valence_model", "outputs", "notebooks") for file in (root / glob).rglob("*")
             if file.is_file() and "__pycache__" not in file.parts and file.name not in {".DS_Store", ".fit.lock"}
             and not file.is_relative_to(output) and not file.is_relative_to(directory)
             and file != root / "notebooks/07_ml_multimodal_fusion.ipynb"}
    files.update((root / "data").glob("*.csv"))
    files.update(p for p in (root / "data/data3").glob("final_data_questionnaires*.csv")
                 if p.is_file() and not getattr(p.stat(), "st_flags", 0) & 0x40000000)
    snapshots = {file.relative_to(root).as_posix(): file_sha256(file) for file in sorted(files)}
    write_json(path, snapshots)
    return snapshots


def verify_files(root, expected):
    failures = [name for name, value in expected.items()
                if not (root / name).is_file() or file_sha256(root / name) != value]
    if failures:
        raise ValueError(f"File integrity check failed: {failures[:10]}")


def _specification(root, output, final, run, performance, intervals, manifests):
    release = {
        "version": final["version"], "dataset": final["dataset"], "target": final["target"],
        "participants": 96, "observations": 384, "validation": final["evaluation"],
        "candidate_feature_representations": final["feature_representations"], "candidate_budget_per_arm": len(run.candidates),
        "primary_metric": final["primary_metric"], "nomination": "Retrospective exploratory selection on the same cohort",
        "independent_validation_required": True, "frozen_valence": final["inference_valence"],
        "performance": performance.to_dict(orient="records"),
        "paired_balanced_accuracy": intervals.loc[intervals["metric"].eq("balanced_accuracy")].to_dict(orient="records"),
        "refits": {
            arm: {"candidate": model["candidate"], "candidate_key": model["candidate_key"],
                  "threshold_candidate": model["grouped_selection"]["threshold_candidate"],
                  "native_threshold_applied": model["training_trace"]["threshold_on_native_score"],
                  "training_class_weights": model["classifier_preprocessing"]["sampling"]["class_weights"],
                  "empathy_score_standardisation_active": model["empathy_score_standardisation_active"],
                  "features": model["features"],
                  "artifact": (MAIN_OUTPUT / "models" / final["version"] / f"{arm}.joblib").as_posix(),
                  "manifest": (MAIN_OUTPUT / "models" / final["version"] / f"{arm}.json").as_posix()}
            for arm, model in manifests.items()
        },
    }
    write_json(output / "final_model_specification.json", release)
    counts = performance.set_index("arm")
    lines = [
        f"# Final exploratory model specification · {final['version']}", "",
        "The official dataset contains 384 scenes from 96 participants. T02-A encodes scores below 2.0 as Low "
        "and scores at or above 2.0 as High. Validation used the saved nested LOPO design and 42 equivalent candidates "
        "per arm across FS01 and FS02.", "",
        "| Procedure | Balanced accuracy | Low recall | High recall | Macro F1 | Accuracy | ROC AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        row = counts.loc[arm]
        lines.append(f"| R02 {arm} | {row.balanced_accuracy:.2%} | {row.low_recall:.2%} | {row.high_recall:.2%}"
                     f" | {row.macro_f1:.2%} | {row.accuracy:.2%} | {row.roc_auc:.3f} |")
    lines.extend(["", "Each interval uses 5,000 paired participant-bootstrap draws and conditions on the saved held-out predictions.", ""])
    for comparison in release["paired_balanced_accuracy"]:
        lines.append(f"- {comparison['comparison']} changed balanced accuracy by {comparison['difference_pp']:+.2f} pp "
                     f"(95% CI {comparison['ci_lower_pp']:+.2f} to {comparison['ci_upper_pp']:+.2f}).")
    lines.extend(["", "The 60% objective was unmet. R02 was nominated retrospectively on the same development cohort. "
                  "Its advantage over Iteration 3 remains unestablished. Independent validation is required.", "",
                  "## Full-development inference", "",
                  "Deployment selection averaged pooled balanced accuracy at each R02 candidate and cut across the saved "
                  "inner grids, using the same native-threshold and candidate-order tie-breaks. The final fits used all "
                  "development scenes. E02 used each development scene's single verified outer-held-out Valence code and "
                  "calls the original frozen Valence model at inference.", ""])
    for arm, model in manifests.items():
        c, schema, trace = model["candidate"], model["features"], model["training_trace"]
        offset = model["grouped_selection"]["threshold_candidate"]
        lines.extend([f"### {arm}", "",
                      f"{c['architecture']} using {c['representation']} and the {c['model']} estimator with "
                      f"`{c['parameters']}` and `{c['balancing']}`. Selected threshold coordinate {offset:g}. "
                      f"Applied classifier cutoff {trace['threshold_on_native_score']:.9g}.",
                      "", f"The raw API expects {len(schema['raw_feature_schema'])} numeric sensor columns. "
                      f"Stage 3 retains {len(schema['retained_sensor_features'])} sensor features and the classifier "
                      f"receives {len(schema['final_classifier_inputs'])} ordered inputs. "
                      f"Modality score standardisation is {'active' if model['empathy_score_standardisation_active'] else 'inactive for this early-fusion refit'}.",
                      "", "| Modality | Retained sensor features |", "|---|---:|"])
        lines.extend(f"| {name} | {count} |" for name, count in schema["retained_sensor_counts_by_modality"].items())
        lines.extend(["", "Ordered final classifier inputs", ""])
        lines.extend(f"{i}. `{column}`" for i, column in enumerate(schema["final_classifier_inputs"], 1))
        lines.extend(["", f"Artifact `{release['refits'][arm]['artifact']}`.", ""])
    lines.extend(["Each arm's JSON manifest gives the raw column order, sensor units, retained sensor schema, training "
                  "transformations, threshold, dependencies and checksums. E02 lists the upstream frozen Valence schema separately.", ""])
    (output / "final_model_specification.md").write_text("\n".join(lines), encoding="utf-8")
    return release


def execute_final(root, *, workers=1, full_training=False):
    output = root / FINAL_OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".freeze.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        return _execute(root, output, workers=workers, full_training=full_training)


def _execute(root, output, *, workers, full_training):
    freeze_path = output / "freeze_manifest.json"
    frozen = read_json(freeze_path) if freeze_path.is_file() else None
    if frozen:
        if fingerprint(frozen["release_files"]) != frozen["release_sha256"]:
            raise ValueError("The final release manifest fingerprint differs.")
        verify_files(root, frozen["release_files"])
    final, run, reference, source_signature = prepare_final_run(root, output)
    directory = root / MAIN_OUTPUT / "models" / final["version"]
    protected = protected_inventory(root, output, directory)
    verify_files(root, protected)
    if ARCHIVED_NOTEBOOK.as_posix() not in protected:
        raise ValueError("Archive the previous main notebook before promoting R02.")
    records = replay_r02(root, output, run, source_signature, workers=workers, full_training=full_training)
    performance, intervals = evaluate_r02(root, output, run, records, reference)
    features = sensor_inventory(root, run.fusion.arms["E01"].data.frame)
    tables = summarise_retention(output, run, records, features)
    chosen = select_refits(run, records)
    with threadpool_limits(limits=1):
        manifests = export_final_refits(root, directory, final, run, chosen, features, full_training=full_training)
    for arm in ARMS:
        if not manifests[arm]["reload_inference_verified"]:
            raise ValueError(f"Refit for {arm} has not passed reloaded inference.")
    release = _specification(root, output, final, run, performance, intervals, manifests)
    verify_files(root, protected)
    protected_summary = {
        "verified_protected_files": len(protected), "file_hashes_match": True,
        "original_dataset_sha256": protected[final["dataset"]],
        "frozen_valence_files": sum(path.startswith("valence_model/") for path in protected),
        "archived_iteration_3_notebook_sha256": protected[ARCHIVED_NOTEBOOK.as_posix()],
    }
    write_json(output / "validation/protected_verification.json", protected_summary)
    release_paths = {path for base in (output, directory) for path in base.rglob("*")
                     if path.is_file() and not path.name.endswith(".lock") and path != freeze_path}
    release_paths.update({root / FINAL_CONFIG, root / "configs/multimodal_fusion_refinement.yaml",
                          root / "configs/multimodal_fusion_optimisation_experiments.yaml"})
    modules = {"final_r02_workflow", "final_r02_evaluation", "final_r02_deployment", "final_r02_features",
               "fusion_deployment", "refinement_scores", "refinement_selection", "multimodal_fusion_refinement"}
    release_paths.update(Path(__file__).with_name(name + ".py") for name in modules)
    hashes = {path.relative_to(root).as_posix(): file_sha256(path) for path in sorted(release_paths)}
    manifest = {"version": final["version"], "release_sha256": fingerprint(hashes), "release_files": hashes,
                "dataset_sha256": protected[final["dataset"]], "r02_archive_fingerprint": source_signature,
                "repository_commit": run.fusion.sources["E01"].configuration["repository_base_commit"],
                "exploratory": True}
    if frozen and frozen != manifest:
        raise ValueError("Re-execution changed the frozen R02 release.")
    if not frozen:
        write_json(freeze_path, manifest)
    return release, manifests, tables, protected_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--full-training", action="store_true")
    parser.add_argument("--arm", choices=ARMS, default="E02")
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--prediction-output", type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    if (args.predict is None) != (args.prediction_output is None):
        parser.error("Supply both --predict and --prediction-output for inference.")
    if args.predict:
        model = load_final_model(root, args.arm)
        write_csv(args.prediction_output, model.predict(pd.read_csv(args.predict)))
    else:
        release, _, _, protected = execute_final(root, workers=args.workers, full_training=args.full_training)
        print(pd.DataFrame(release["performance"])[["arm", "balanced_accuracy", "low_recall", "high_recall",
                                                   "macro_f1", "accuracy", "roc_auc"]].to_string(index=False))
        print(f"Version {release['version']}. Verified {protected['verified_protected_files']} protected files.")


if __name__ == "__main__":
    main()
