"""Run and resume config-driven participant-independent sensor baselines."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import subprocess
from time import perf_counter

import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

from .data import KEYS, file_sha256, load_dataset
from .evaluation import PRIMARY_METRICS, evaluate, smaller_is_better
from .features import load_feature_manifest, sensor_features
from .io import artifact_paths, completed_metrics, fingerprint, read_json, software_versions, write_csv, write_json
from .models import model_family
from .preprocessing import validate_sensor_matrix
from .splits import OuterSplit, load_split_manifest
from .targets import TARGET_DEFINITIONS
from .training import train_outer_fold, verify_predictions

DEFINITIONS = {definition.identifier: definition for definition in TARGET_DEFINITIONS}


@dataclass(frozen=True)
class Experiment:
    """An expanded target, sensor representation, algorithm and candidate budget."""

    target: str
    representation: str
    model: str
    candidates: tuple[dict, ...]

    @property
    def identifier(self) -> str:
        return f"{self.target}_{self.representation}_{self.model}"


@dataclass
class RunData:
    """Verified, read-only inputs shared by configurations in the same run."""

    frame: pd.DataFrame
    features: dict
    folds: tuple[OuterSplit, ...]
    config: dict
    provenance: dict
    output: Path
    experiments: tuple[Experiment, ...]


def load_plan(path: Path) -> dict:
    """Validate supported research choices before expanding the search matrix."""
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        plan["experiment"] != "E01" or plan["architecture"] != "early_fusion"
        or plan["inputs"] != ["sensors"] or plan["balancing"] != "none"
        or plan["feature_selection"] != "none" or plan["output"]["persist_estimators"]
        or plan["preprocessing"] != {"imputation": "median", "scaling": "model_specific"}
        or plan["validation"]["outer"] != "leave_one_participant_out"
        or plan["validation"]["inner"] != "saved_participant_groups"
        or plan["validation"]["inner_folds"] != 5
    ):
        raise ValueError("The implemented runner supports unbalanced early-fusion E01 with saved nested LOPO splits.")
    if plan["output"]["checkpoint_every_outer_folds"] < 1:
        raise ValueError("Checkpoint intervals must be positive.")
    representations = plan["feature_representations"]
    if not representations or len(set(representations)) != len(representations) or set(representations) - {"FS01", "FS02"}:
        raise ValueError("Choose distinct known sensor representations.")
    for target, task in plan["targets"].items():
        if target not in DEFINITIONS or task != DEFINITIONS[target].task:
            raise ValueError(f"Task does not match the audited target definition for {target}.")
        if plan["evaluation"][task]["primary"] != PRIMARY_METRICS[task]:
            raise ValueError(f"The primary metric does not match {task}.")
        for name, candidates in plan["models"][task].items():
            model_family(task, name)
            if not isinstance(candidates, list) or not candidates or any(not isinstance(p, dict) for p in candidates):
                raise ValueError(f"Provide at least one parameter dictionary for {name}.")
    return plan


def prepare_run(root: Path, path: Path) -> RunData:
    """Load the audited dataset, column manifest and frozen split assignments."""
    plan = load_plan(path)
    data_path = root / "data" / "state_empathy_dataset.csv"
    feature_path = root / "valence_model" / "feature_manifest.json"
    split_path = root / plan["validation"]["split_manifest"]
    dataset_hash = file_sha256(data_path)
    manifest = load_feature_manifest(feature_path)
    frame = load_dataset(data_path, manifest.original)
    folds = load_split_manifest(split_path, frame, dataset_hash)
    features = {}
    for representation in plan["feature_representations"]:
        matrix = sensor_features(frame, manifest, representation)
        validate_sensor_matrix(matrix, manifest.columns(representation), frame.index)
        features[representation] = matrix.to_numpy(dtype=float)
    experiments = tuple(
        Experiment(target, representation, name, tuple(candidates))
        for target, task in plan["targets"].items()
        for representation in plan["feature_representations"]
        for name, candidates in plan["models"][task].items()
    )
    protocol_modules = ("data", "targets", "features", "splits", "preprocessing", "models", "training", "evaluation")
    provenance = {
        "dataset_sha256": dataset_hash, "split_sha256": file_sha256(split_path),
        "feature_manifest_sha256": file_sha256(feature_path),
        "valence_feature_engineering_sha256": file_sha256(root / "valence_model" / "pipeline.py"),
        "protocol_code_sha256": {
            name: file_sha256(Path(__file__).with_name(name + ".py")) for name in protocol_modules
        },
        "software_versions": software_versions(),
    }
    return RunData(frame, features, folds, plan, provenance, root / plan["output"]["directory"], experiments)


def _configuration(data: RunData, experiment: Experiment) -> dict:
    definition = DEFINITIONS[experiment.target]
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                              capture_output=True, text=True, check=False).stdout.strip()
    return {
        "experiment": data.config["experiment"], "configuration_id": experiment.identifier,
        "target": experiment.target, "task": definition.task, "class_order": list(definition.classes),
        "adaptive_target": bool(definition.quantiles),
        "boundaries": list(definition.boundaries), "training_quantiles": list(definition.quantiles),
        "representation": experiment.representation, "model": experiment.model,
        "model_label": model_family(definition.task, experiment.model).label,
        "candidate_parameters": list(experiment.candidates),
        "feature_count": data.features[experiment.representation].shape[1],
        "architecture": data.config["architecture"], "inputs": data.config["inputs"],
        "random_seed": data.config["random_seed"], "balancing": data.config["balancing"],
        "feature_selection": data.config["feature_selection"], "preprocessing": {
            "imputation": data.config["preprocessing"]["imputation"],
            "standardize": model_family(definition.task, experiment.model).scale,
        },
        "validation": data.config["validation"], "evaluation": data.config["evaluation"][definition.task],
        "repository_base_commit": revision or None, **data.provenance,
    }


def run_configuration(data: RunData, experiment: Experiment) -> dict:
    """Run a single configuration with resumable outer-fold checkpoints."""
    config = _configuration(data, experiment)
    signature = fingerprint(config)
    paths = artifact_paths(data.output, experiment.identifier)
    cached = completed_metrics(paths, signature)
    if cached is not None:
        return cached

    checkpoint = paths["checkpoint"]
    state = {"configuration_fingerprint": signature, "completed_folds": {}}
    if checkpoint.is_file():
        saved = read_json(checkpoint)
        if saved.get("configuration_fingerprint") == signature:
            state = saved
    fold_outputs = state["completed_folds"]
    definition = DEFINITIONS[experiment.target]
    interval = data.config["output"]["checkpoint_every_outer_folds"]
    new_folds = 0
    with threadpool_limits(limits=1):
        for fold in data.folds:
            name = fold.outer.name
            if name not in fold_outputs:
                predicted, metadata = train_outer_fold(
                    data.frame, data.features[experiment.representation], fold, definition,
                    experiment.model, experiment.candidates, data.config["random_seed"],
                )
                fold_outputs[name] = {"predictions": predicted.to_dict(orient="records"), "training": metadata}
                new_folds += 1
                if new_folds % interval == 0:
                    write_json(checkpoint, state)
    write_json(checkpoint, state)
    rows = pd.DataFrame([
        row for fold in data.folds for row in fold_outputs[fold.outer.name]["predictions"]
    ]).sort_values(KEYS)
    verify_predictions(data.frame, rows, data.folds)
    binary_scores = rows.get("probability_class_1", rows.get("decision_score_class_1"))
    metrics = evaluate(definition.task, rows["encoded_target"].to_numpy(), rows["prediction"].to_numpy(),
                       definition.classes, binary_scores.to_numpy() if binary_scores is not None else None)
    details = [fold_outputs[fold.outer.name]["training"] for fold in data.folds]
    write_csv(paths["predictions"], rows)
    write_json(paths["configuration"], {**config, "configuration_fingerprint": signature})
    write_json(paths["training_metadata"], {"configuration_fingerprint": signature, "folds": details})
    result = {
        "configuration_id": experiment.identifier, "configuration_fingerprint": signature,
        "target": experiment.target, "task": definition.task, "representation": experiment.representation,
        "model": experiment.model, "model_label": config["model_label"],
        "observations": len(rows), "participants": rows[KEYS[0]].nunique(),
        "primary_metric": PRIMARY_METRICS[definition.task], "adaptive_target": bool(definition.quantiles),
        "training_seconds": sum(fold["duration_seconds"] for fold in details),
        "folds_with_fit_warnings": sum(bool(fold["warnings"]) for fold in details),
        "artifact_sha256": {name: file_sha256(paths[name]) for name in (
            "predictions", "configuration", "training_metadata",
        )},
        "metrics": metrics,
    }
    write_json(paths["metrics"], result)
    checkpoint.unlink(missing_ok=True)
    return result


def estimate_budget(data: RunData) -> dict:
    """Smoke-test actual training and estimate the pilot runtime without screening models."""
    sampled = {}
    phase_labels = {"binary": "T02-A", "multiclass": "T03-A", "ordinal": "T04-A", "regression": "T01"}
    fits = sum(len(data.folds) * (1 + len(data.folds[0].inner) * len(e.candidates)) for e in data.experiments)
    with threadpool_limits(limits=1):
        for experiment in data.experiments:
            definition = DEFINITIONS[experiment.target]
            key = (definition.task, experiment.model, experiment.representation)
            if experiment.target == phase_labels[definition.task]:
                start = perf_counter()
                train_outer_fold(data.frame, data.features[experiment.representation], data.folds[0],
                                 definition, experiment.model, experiment.candidates, data.config["random_seed"])
                sampled[key] = perf_counter() - start
    estimated = len(data.folds) * sum(
        sampled[(DEFINITIONS[e.target].task, e.model, e.representation)] for e in data.experiments
    )
    return {"configurations": len(data.experiments), "planned_pipeline_fits": fits,
            "smoke_outer_folds": len(sampled), "estimated_serial_seconds": estimated,
            "seconds_per_smoke_fold": {"/".join(key): value for key, value in sampled.items()}}


def run_experiments(data: RunData, *, workers: int = 1, verbose: bool = False) -> tuple[list[dict], list[dict]]:
    """Execute the complete plan, reusing verified outputs and reporting failures."""
    if workers < 1:
        raise ValueError("At least one worker is required.")
    completed, failures = [], []
    pending = []
    for experiment in data.experiments:
        config = _configuration(data, experiment)
        existing = completed_metrics(artifact_paths(data.output, experiment.identifier), fingerprint(config))
        if existing is None:
            pending.append(experiment)
        else:
            completed.append(existing)

    def collect(experiment, resolve):
        try:
            completed.append(resolve())
        except Exception as exc:
            failures.append({"configuration_id": experiment.identifier, "error": f"{type(exc).__name__}: {exc}"})
        if verbose:
            status = "failed" if failures and failures[-1]["configuration_id"] == experiment.identifier else "complete"
            print(f"{len(completed) + len(failures)}/{len(data.experiments)} {experiment.identifier} {status}", flush=True)

    if pending and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_configuration, data, experiment): experiment for experiment in pending}
            for future in as_completed(futures):
                collect(futures[future], future.result)
    else:
        for experiment in pending:
            collect(experiment, lambda: run_configuration(data, experiment))
    completed.sort(key=lambda result: result["configuration_id"])
    failures.sort(key=lambda result: result["configuration_id"])
    write_json(data.output / "metrics" / "execution_summary.json", {
        "planned": len(data.experiments), "completed": len(completed), "failures": failures,
    })
    return completed, failures


def performance_table(results: list[dict]) -> pd.DataFrame:
    """Flatten overall metrics and add matched differences from the dummy and FS01."""
    table = pd.DataFrame([
        {**{key: value for key, value in result.items() if key not in {"metrics", "artifact_sha256"}},
         **{key: value for key, value in result["metrics"].items() if not isinstance(value, (dict, list))}}
        for result in results
    ])
    if table.empty:
        return table
    table["primary_value"] = [row[metric] for (_, row), metric in zip(table.iterrows(), table["primary_metric"])]
    table["utility"] = table["primary_value"].where(~table["task"].map(smaller_is_better), -table["primary_value"])
    dummy = table.loc[table["model"].eq("dummy")].set_index(["target", "representation"])["utility"]
    original = table.loc[table["representation"].eq("FS01")].set_index(["target", "model"])["utility"]
    table["improvement_over_dummy"] = table["utility"] - pd.MultiIndex.from_frame(
        table[["target", "representation"]]
    ).map(dummy)
    table["fs02_improvement_over_fs01"] = (table["utility"] - pd.MultiIndex.from_frame(
        table[["target", "model"]]
    ).map(original)).where(table["representation"].eq("FS02"))
    return table.drop(columns="utility")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_experiments.yaml"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    data = prepare_run(Path.cwd(), args.config)
    if args.smoke:
        budget = estimate_budget(data)
        write_json(data.output / "training_metadata" / "smoke_budget.json", budget)
        print({key: value for key, value in budget.items() if key != "seconds_per_smoke_fold"})
    else:
        results, failures = run_experiments(data, workers=args.workers, verbose=True)
        print(f"Completed {len(results)} configurations. Failures: {failures}", flush=True)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
