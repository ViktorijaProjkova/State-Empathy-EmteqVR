"""Run and resume config-driven participant-independent sensor baselines."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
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
from .sampling import BALANCING_STRATEGIES
from .splits import OuterSplit, load_split_manifest
from .targets import TARGET_DEFINITIONS
from .training import train_outer_fold, verify_predictions
from .valence_integration import PREDICTED_VALENCE, align_valence, audit_valence

DEFINITIONS = {definition.identifier: definition for definition in TARGET_DEFINITIONS}


@dataclass(frozen=True)
class Experiment:
    """An expanded target, sensor representation, algorithm and candidate budget."""

    target: str
    representation: str
    model: str
    candidates: tuple[dict, ...]
    balancing: str = "none"

    @property
    def identifier(self) -> str:
        name = f"{self.target}_{self.representation}_{self.model}"
        return name if self.balancing == "none" else f"{name}_{self.balancing}"

    @property
    def initial_id(self) -> str:
        return f"{self.target}_{self.representation}_{self.model}"

    @property
    def baseline_id(self) -> str:
        return f"{self.target}_{self.representation.removesuffix('-V')}_{self.model}"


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
    valence: dict | None = None
    baseline_output: Path | None = None
    baseline_results: dict | None = None
    initial_output: Path | None = None
    initial_results: dict | None = None
    matched_output: Path | None = None
    matched_results: dict | None = None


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


def prepare_run(root: Path, path: Path, *, experiment: str | None = None) -> RunData:
    """Load the audited dataset, column manifest and frozen split assignments."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    if spec.get("phase") == "class_balancing":
        return _prepare_class_balancing(root, spec, experiment)
    if spec["experiment"] == "E02":
        return _prepare_e02(root, spec)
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


def _prepare_e02(root: Path, spec: dict) -> RunData:
    from .matched_comparison import verify_baseline

    baseline = prepare_run(root, root / spec["baseline_plan"])
    references = verify_baseline(baseline, spec["expected_baseline_configurations"])
    representations = spec["feature_representations"]
    if representations != {"FS01-V": "FS01", "FS02-V": "FS02"}:
        raise ValueError("E02 must augment the two frozen E01 feature sets.")
    if spec["output"]["checkpoint_every_outer_folds"] < 1 or spec["output"]["persist_estimators"]:
        raise ValueError("E02 requires a positive checkpoint interval and no estimator exports.")
    output = root / spec["output"]["directory"]
    notebook_output = root / "outputs/08_three_stage_model"
    if output.resolve() != (notebook_output / "experiments/initial_experiments/E02").resolve():
        raise ValueError("E02 outputs must use the separate Notebook 08 result directory.")
    valence = audit_valence(
        baseline.frame, baseline.folds, root / spec["valence_directory"], root / spec["valence_source"],
    )
    if not valence.summary["ready"]:
        valence.save(notebook_output / "metadata" / "valence_recheck")
    aligned = align_valence(valence, baseline.frame, baseline.folds)
    experiments = tuple(
        replace(experiment, representation=f"{experiment.representation}-V")
        for experiment in baseline.experiments if experiment.model != "dummy"
    )
    plan = {**baseline.config, "experiment": "E02", "inputs": ["sensors", PREDICTED_VALENCE],
            "feature_representations": list(representations), "output": spec["output"]}
    provenance = {
        **baseline.provenance,
        "baseline_configuration_count": len(references),
        "valence_artifact_sha256": valence.summary["artifact_sha256"],
        "valence_prediction_sha256": valence.summary["prediction_sha256"],
        "valence_integration_sha256": file_sha256(Path(__file__).with_name("valence_integration.py")),
    }
    return RunData(baseline.frame, {name: baseline.features[sensor] for name, sensor in representations.items()},
                   baseline.folds, plan, provenance, output, experiments, aligned, baseline.output, references)


def _prepare_class_balancing(root: Path, spec: dict, arm: str | None) -> RunData:
    from .matched_comparison import verify_finished
    from .target_integrity import audit_targets

    if arm not in {"E01", "E02"}:
        raise ValueError("Select E01 or E02 for the matched class balancing plan.")
    if (
        spec["target"] != "T02-A" or spec["sensor_representations"] != ["FS01", "FS02"]
        or set(spec["algorithms"]) != {"logistic", "rbf_svm", "random_forest", "extra_trees", "xgboost"}
        or tuple(spec["strategies"]) != BALANCING_STRATEGIES
    ):
        raise ValueError("The class balancing phase must use the approved midpoint matrix.")
    initial = prepare_run(root, root / spec["initial_plans"][arm])
    references = verify_finished(initial, len(initial.experiments), historical=True)
    integrity = audit_targets(initial.frame, initial.folds, root / "data", root / "outputs/07_baseline_models")
    experiments = tuple(
        replace(item, balancing=strategy)
        for item in initial.experiments if item.target == spec["target"] and item.model in spec["algorithms"]
        and item.representation.removesuffix("-V") in spec["sensor_representations"]
        for strategy in spec["strategies"]
    )
    if len(experiments) * 2 != spec["expected_new_configurations"] or len(experiments) != 20:
        raise ValueError("Expected exactly 20 balanced configurations per architecture.")
    provenance = {
        **initial.provenance,
        "sampling_code_sha256": file_sha256(Path(__file__).with_name("sampling.py")),
        "target_integrity_code_sha256": file_sha256(Path(__file__).with_name("target_integrity.py")),
        "target_integrity": integrity,
    }
    balanced = replace(
        initial, config={**initial.config, "phase": "class_balancing"},
        provenance=provenance, output=initial.output.parents[1] / "class_balancing" / arm,
        experiments=experiments, initial_output=initial.output, initial_results=references,
    )
    if arm == "E02":
        e01 = _prepare_class_balancing(root, spec, "E01")
        return replace(balanced, matched_output=e01.output,
                       matched_results=verify_finished(e01, len(e01.experiments)))
    return balanced


def _configuration(data: RunData, experiment: Experiment) -> dict:
    definition = DEFINITIONS[experiment.target]
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                              capture_output=True, text=True, check=False).stdout.strip()
    result = {
        "experiment": data.config["experiment"], "configuration_id": experiment.identifier,
        "target": experiment.target, "task": definition.task, "class_order": list(definition.classes),
        "adaptive_target": bool(definition.quantiles),
        "boundaries": list(definition.boundaries), "training_quantiles": list(definition.quantiles),
        "representation": experiment.representation, "model": experiment.model,
        "model_label": model_family(definition.task, experiment.model).label,
        "candidate_parameters": list(experiment.candidates),
        "feature_count": data.features[experiment.representation].shape[1] + int(data.valence is not None),
        "architecture": data.config["architecture"], "inputs": data.config["inputs"],
        "random_seed": data.config["random_seed"], "balancing": experiment.balancing,
        "feature_selection": data.config["feature_selection"], "preprocessing": {
            "imputation": data.config["preprocessing"]["imputation"],
            "standardize": model_family(definition.task, experiment.model).scale,
        },
        "validation": data.config["validation"], "evaluation": data.config["evaluation"][definition.task],
        "repository_base_commit": revision or None, **data.provenance,
    }
    if data.baseline_results is not None:
        reference = data.baseline_results[experiment.baseline_id]
        result["baseline_configuration_id"] = experiment.baseline_id
        result["baseline_configuration_fingerprint"] = reference["configuration_fingerprint"]
    if data.initial_results is not None:
        result["phase"] = data.config["phase"]
        result["initial_configuration_id"] = experiment.initial_id
        result["initial_configuration_fingerprint"] = data.initial_results[experiment.initial_id]["configuration_fingerprint"]
    if data.matched_results is not None:
        name = f"{experiment.baseline_id}_{experiment.balancing}"
        result["matched_balanced_e01_id"] = name
        result["matched_balanced_e01_fingerprint"] = data.matched_results[name]["configuration_fingerprint"]
    return result


def _train_fold(data: RunData, experiment: Experiment, fold: OuterSplit):
    extra = {} if data.valence is None else {"valence_by_split": data.valence[fold.outer.name]}
    if experiment.balancing != "none":
        extra["balancing"] = experiment.balancing
    rows, metadata = train_outer_fold(
        data.frame, data.features[experiment.representation], fold, DEFINITIONS[experiment.target],
        experiment.model, experiment.candidates, data.config["random_seed"], **extra,
    )
    if data.config.get("attach_svm_percentile_scores") and experiment.model == "rbf_svm":
        from .actual_valence_reference import attach_svm_percentile_scores

        attach_svm_percentile_scores(data, experiment, fold, rows, metadata)
    return rows, metadata


def _cached_configuration(paths: dict[str, Path], config: dict) -> dict | None:
    """A documentation commit can change the revision while leaving the fitted protocol identical."""
    cached = completed_metrics(paths, fingerprint(config))
    if cached is not None or not paths["configuration"].is_file():
        return cached
    try:
        saved = read_json(paths["configuration"])
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict):
        return None
    previous_signature = saved.pop("configuration_fingerprint", None)
    if previous_signature == fingerprint(saved) and {
        key: value for key, value in saved.items() if key != "repository_base_commit"
    } == {key: value for key, value in config.items() if key != "repository_base_commit"}:
        return completed_metrics(paths, previous_signature)
    return None


def run_configuration(data: RunData, experiment: Experiment) -> dict:
    """Run a single configuration with resumable outer-fold checkpoints."""
    config = _configuration(data, experiment)
    signature = fingerprint(config)
    paths = artifact_paths(data.output, experiment.identifier)
    cached = _cached_configuration(paths, config)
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
                predicted, metadata = _train_fold(data, experiment, fold)
                fold_outputs[name] = {"predictions": predicted.to_dict(orient="records"), "training": metadata}
                new_folds += 1
                if new_folds % interval == 0:
                    write_json(checkpoint, state)
    write_json(checkpoint, state)
    rows = pd.DataFrame([
        row for fold in data.folds for row in fold_outputs[fold.outer.name]["predictions"]
    ]).sort_values(KEYS)
    verify_predictions(data.frame, rows, data.folds)
    binary_scores = rows.get("roc_score", rows.get("probability_class_1", rows.get("decision_score_class_1")))
    metrics = evaluate(definition.task, rows["encoded_target"].to_numpy(), rows["prediction"].to_numpy(),
                       definition.classes, binary_scores.to_numpy() if binary_scores is not None else None)
    details = [fold_outputs[fold.outer.name]["training"] for fold in data.folds]
    from .matched_comparison import verify_target_match
    if data.baseline_output is not None:
        verify_target_match(data.baseline_output, experiment.baseline_id, rows, details)
    if data.initial_output is not None:
        verify_target_match(data.initial_output, experiment.initial_id, rows, details)
    if data.matched_output is not None:
        verify_target_match(data.matched_output, config["matched_balanced_e01_id"], rows, details)
    write_csv(paths["predictions"], rows)
    write_json(paths["configuration"], {**config, "configuration_fingerprint": signature})
    write_json(paths["training_metadata"], {"configuration_fingerprint": signature, "folds": details})
    result = {
        "configuration_id": experiment.identifier, "configuration_fingerprint": signature,
        "target": experiment.target, "task": definition.task, "representation": experiment.representation,
        "model": experiment.model, "model_label": config["model_label"],
        "balancing": experiment.balancing,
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
            key = (definition.task, experiment.model, experiment.representation, experiment.balancing)
            if experiment.target == phase_labels[definition.task]:
                start = perf_counter()
                _train_fold(data, experiment, data.folds[0])
                sampled[key] = perf_counter() - start
    estimated = len(data.folds) * sum(
        sampled[(DEFINITIONS[e.target].task, e.model, e.representation, e.balancing)] for e in data.experiments
    )
    return {"configurations": len(data.experiments), "planned_pipeline_fits": fits,
            "smoke_outer_folds": len(sampled), "estimated_serial_seconds": estimated,
            "seconds_per_smoke_fold": {"/".join(key): value for key, value in sampled.items()}}


def _initialise_worker(data: RunData) -> None:
    global _worker_data
    _worker_data = data


def _run_in_worker(experiment: Experiment) -> dict:
    return run_configuration(_worker_data, experiment)


def run_experiments(data: RunData, *, workers: int = 1, verbose: bool = False) -> tuple[list[dict], list[dict]]:
    """Execute the complete plan, reusing verified outputs and reporting failures."""
    if workers < 1:
        raise ValueError("At least one worker is required.")
    if data.output.parent.name == "initial_experiments" and (data.output / "configurations").is_dir():
        from .matched_comparison import verify_finished

        verified = verify_finished(data, len(data.experiments), historical=True)
        return sorted(verified.values(), key=lambda row: row["configuration_id"]), []
    completed, failures = [], []
    pending = []
    for experiment in data.experiments:
        config = _configuration(data, experiment)
        existing = _cached_configuration(artifact_paths(data.output, experiment.identifier), config)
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
        with ProcessPoolExecutor(max_workers=workers, initializer=_initialise_worker, initargs=(data,)) as pool:
            futures = {pool.submit(_run_in_worker, experiment): experiment for experiment in pending}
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
    parser.add_argument("--experiment", choices=("E01", "E02"))
    args = parser.parse_args()
    data = prepare_run(Path.cwd(), args.config, experiment=args.experiment)
    if args.smoke:
        budget_path = data.output / "training_metadata" / "smoke_budget.json"
        if data.output.parent.name == "initial_experiments" and budget_path.is_file():
            budget = read_json(budget_path)
        else:
            budget = estimate_budget(data)
            write_json(budget_path, budget)
        print({key: value for key, value in budget.items() if key != "seconds_per_smoke_fold"})
    else:
        results, failures = run_experiments(data, workers=args.workers, verbose=True)
        print(f"Completed {len(results)} configurations. Failures: {failures}", flush=True)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
