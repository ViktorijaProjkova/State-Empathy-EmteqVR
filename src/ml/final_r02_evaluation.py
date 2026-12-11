"""Reproduce the nominated R02 pipeline from the original nested participant splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET, by_scene_key, file_sha256
from .fusion_workflow import _differences
from .io import fingerprint, read_json, write_csv, write_json
from .joint_optimisation import DEFINITION
from .multimodal_fusion_optimisation import _finish_fold
from .multimodal_fusion_refinement import ARMS, OUTPUT, _fit_candidate, prepare_refinement
from .multimodal_stacking import positional_rows, sensor_indices
from .refinement_scores import ScoreBank
from .refinement_selection import choose_candidate, choose_cut, threshold_grid
from .repository_layout import MAIN_OUTPUT
from .threshold_optimisation import BASE_THRESHOLDS
from .training import verify_predictions

FINAL_CONFIG = Path("configs/final_r02.yaml")
FINAL_OUTPUT = MAIN_OUTPUT / "final_r02"
ARCHIVE_PATH = OUTPUT / "folds"


def prepare_final_run(root, output):
    final = yaml.safe_load((root / FINAL_CONFIG).read_text())
    run, reference = prepare_refinement(root, output / "reference_verification")
    panel, threshold, selection = run.panels[final["experiment"]]
    if (final["dataset"] != "data/state_empathy_dataset.csv" or final["target"] != DEFINITION.identifier
        or final["feature_representations"] != ["FS01", "FS02"] or final["primary_metric"] != "balanced_accuracy"
        or final["evaluation"] != "saved_nested_lopo" or len(panel) != final["candidate_budget_per_arm"]
        or (threshold, selection) != ("best", "pooled")):
        raise ValueError("The final specification differs from the original R02 protocol.")
    saved = read_json(root / OUTPUT / "configuration.json")
    signature = saved.pop("signature")
    if (fingerprint(saved) != signature or saved["plan"] != run.plan
        or fingerprint(saved["panels"][final["experiment"]]) != fingerprint(run.panels[final["experiment"]])
        or any(saved["candidates"][key] != run.candidates[key] for key in panel)
        or saved["reference"] != {arm: fingerprint(run.fusion.arms[arm].configuration) for arm in ARMS}
        or any(file_sha256(Path(__file__).with_name(name + ".py")) != digest
               for name, digest in saved["code"].items())):
        raise ValueError("The frozen R02 source panel, code or fit protocol differs from its archive.")
    selected_run = replace(run, panels={final["experiment"]: run.panels[final["experiment"]]},
                           candidates={key: run.candidates[key] for key in panel}, archive={})
    return final, selected_run, reference, signature


def retained_sensor_components(run, arm, fold, candidate, final_features):
    """Reapply each selected component's exact training-only sensor filter."""
    setup = run.fusion.arms[arm].configuration
    representation = candidate["representation"]
    frame = run.fusion.arms[arm].data.frame
    manifest_columns = setup["sensor_columns"][representation]
    direct = tuple(column for column in final_features if column in manifest_columns)
    rows = {}
    if direct:
        if candidate["architecture"] == "M01":
            filter_name = candidate["feature_preparation"]["method"]
        else:
            filter_name = candidate["preparation"]
        rows["direct_sensor"] = {"eligible": manifest_columns, "retained": list(direct), "filter": filter_name}
    if candidate["architecture"] != "M01":
        profile = setup["plan"]["modality_profiles"][candidate["profile"]]
        train = positional_rows(frame[KEYS[0]].to_numpy(), fold.outer.train)
        for modality, matrix in run.fusion.modality_inputs[representation].items():
            names = setup["modalities"][representation][modality]
            indices = sensor_indices(matrix[train], profile["preparation"], setup["plan"]["spearman_cutoff"])
            rows[f"base_{modality}"] = {
                "eligible": names, "retained": [names[i] for i in indices], "filter": profile["preparation"],
            }
    return rows


def refit_outer_fold(run, fold):
    data = run.fusion.arms["E01"].data
    configuration = run.fusion.arms["E01"].configuration
    panel, _, _ = next(iter(run.panels.values()))
    bank = ScoreBank(data.frame[KEYS[0]].to_numpy(), DEFINITION.encode(data.frame[TARGET]).cat.codes.to_numpy(),
                     fold, run.plan["random_seed"], configuration["plan"]["spearman_cutoff"], run.plan["sigmoid_C"])
    caches = ({}, {})
    arms = {}
    for arm in ARMS:
        grids, trials = {}, []
        for order, key in enumerate(panel):
            candidate = run.candidates[key]
            svm = candidate["model"] == "rbf_svm"
            scores = [_fit_candidate(run, candidate, bank, arm, split, caches)[1] for split in fold.inner]
            cuts = configuration["threshold_search"]["svm_percentile_offset" if svm else "probability"]
            grids[key] = threshold_grid(scores, cuts, svm)
            choice = choose_cut(grids[key], svm, "best", run.plan)
            trials.append({**choice, "key": key, "order": order, "native": choice["cut"] == BASE_THRESHOLDS[svm]})
        choice = choose_candidate(trials, "pooled", run.plan)
        key = choice["key"]
        candidate = run.candidates[key]
        part, scores, warnings, features, meta = _fit_candidate(run, candidate, bank, arm, fold.outer, caches)
        score_hash = None if meta is None else fingerprint(
            {"train": meta.train_scores.tolist(), "held": meta.held_scores.tolist()})
        picked = {"threshold_candidate": choice["cut"], "inner_balanced_accuracy": choice["ba"],
                  "native_threshold": choice["native"]}
        fit = _finish_fold(run.fusion, arm, fold, candidate, picked, [], part, scores, warnings, features, score_hash)
        fit["metadata"]["candidate_key"] = key
        fit["sensor_components"] = retained_sensor_components(run, arm, fold, candidate, features)
        arms[arm] = {"fit": fit, "inner_grid": grids}
    return {"fold": fold.outer.name, "arms": arms, "producer_warnings": sorted(bank.warnings)}


def verify_replayed_fold(result, archived, source_signature):
    expected = archived["fold_result"]
    if (archived["signature"] != source_signature or fingerprint(expected) != archived["content_sha256"]
        or result["fold"] != expected["fold"]):
        raise ValueError(f"R02 archive failed integrity or fold-order checks for {result['fold']}.")
    for arm, arm_result in result["arms"].items():
        fit = arm_result["fit"]
        saved = expected["arms"][arm]["R02 standardised"]
        keys = ("selected_pipeline", "candidate_key", "selected_features", "selected_inner_balanced_accuracy",
                "threshold_candidate", "outer_applied_threshold", "threshold_kind", "native_threshold",
                "outer_training_margin_quantile", "shared_outer_modality_scores_sha256", "inner_boundaries")
        for key in keys:
            if fit["metadata"][key] != saved["metadata"][key]:
                raise ValueError(f"R02 {key} differs in {arm} {result['fold']}.")
        pd.testing.assert_frame_equal(pd.DataFrame(fit["predictions"]), pd.DataFrame(saved["predictions"]), check_exact=True)
        for key, rows in arm_result["inner_grid"].items():
            if rows != expected["inner_grids"][arm][key]:
                raise ValueError(f"R02 grouped inner grid differs for {arm} {result['fold']} {key}.")


def _init(run):
    global _run
    _run = run


def _work(fold):
    with threadpool_limits(limits=1):
        return refit_outer_fold(_run, fold)


def replay_r02(root, output, run, source_signature, *, workers=1, full_training=False):
    if workers < 1:
        raise ValueError("Set a positive number of workers.")
    directory = output / "folds"
    directory.mkdir(parents=True, exist_ok=True)
    folds = run.fusion.arms["E01"].data.folds
    signature = fingerprint({"archive": source_signature, "panel": run.candidates,
                             "code": file_sha256(Path(__file__)),
                             "frozen_inputs": run.fusion.sources["E02"].configuration["data_provenance"]})
    complete, pending = {}, []
    with (directory / ".fit.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        for fold in folds:
            path = directory / f"{fold.outer.name}.json"
            if path.is_file() and not full_training:
                saved = read_json(path)
                result = saved["payload"]
                if (saved["signature"] != signature or saved["content_sha256"] != fingerprint(result)
                    or result["fold"] != fold.outer.name):
                    raise ValueError(f"R02 reproduction cache failed integrity checks at {path}.")
                complete[fold.outer.name] = result
            else:
                pending.append(fold)

        def save(result):
            name = result["fold"]
            verify_replayed_fold(result, read_json(root / ARCHIVE_PATH / f"{name}.json"), source_signature)
            digest = fingerprint(result)
            path = directory / f"{name}.json"
            receipt = {"signature": signature, "content_sha256": digest, "payload": result}
            if path.is_file() and read_json(path) != receipt:
                raise ValueError(f"The fresh reproduction differs from the existing verified result in {name}.")
            if not path.is_file():
                write_json(path, receipt)
            complete[name] = result
            if len(complete) == 1 or len(complete) % 12 == 0:
                print(f"Verified fresh R02 folds: {len(complete)}/{len(folds)}", flush=True)

        if pending and workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(run,)) as pool:
                for future in as_completed([pool.submit(_work, fold) for fold in pending]):
                    save(future.result())
        elif pending:
            _init(run)
            for fold in pending:
                save(_work(fold))
    return [complete[fold.outer.name] for fold in folds]


def evaluate_r02(root, output, run, records, reference):
    frame = run.fusion.arms["E01"].data.frame
    folds = run.fusion.arms["E01"].data.folds
    truth = DEFINITION.encode(by_scene_key(frame)[TARGET]).cat.codes.to_numpy()
    predictions, metrics = {}, []
    for arm in ARMS:
        pred = pd.DataFrame([row for fold in records for row in fold["arms"][arm]["fit"]["predictions"]])
        verify_predictions(frame, pred, folds)
        ordered = by_scene_key(pred)
        np.testing.assert_array_equal(ordered["encoded_target"], truth)
        previous = root / OUTPUT / "predictions" / f"r02_standardised_{arm}.csv"
        archived = by_scene_key(pd.read_csv(previous, float_precision="round_trip"))
        pd.testing.assert_frame_equal(ordered, archived, check_exact=True)
        predictions[arm] = ordered
        from .evaluation import evaluate

        values = evaluate("binary", truth, ordered["prediction"].to_numpy(), DEFINITION.classes,
                          ordered["roc_score"].to_numpy())
        metrics.append({"arm": arm, **{name: values[name] for name in ("balanced_accuracy", "accuracy", "macro_f1", "roc_auc")},
                        **{f"{label.lower()}_{name}": value for label, row in values["per_class"].items()
                           for name, value in row.items()}})
        write_csv(output / "predictions" / f"{arm}.csv", ordered.reset_index())
        if file_sha256(output / "predictions" / f"{arm}.csv") != file_sha256(previous):
            raise ValueError(f"Exported {arm} prediction bytes differ from the R02 archive.")
    groups, people = pd.factorize(predictions["E01"].index.get_level_values(KEYS[0]), sort=True)
    pairs = [("E02 − E01", predictions), *[
        (f"R02 − Iteration 3 {arm}", {"E01": reference.predictions[arm], "E02": predictions[arm]}) for arm in ARMS
    ]]
    intervals = pd.concat([_differences(pair, truth, groups, len(people), run.plan["bootstrap_draws"],
                                       run.plan["random_seed"]).assign(comparison=label) for label, pair in pairs],
                          ignore_index=True)
    table = pd.DataFrame(metrics)
    old_metrics = pd.read_csv(root / OUTPUT / "tables/performance.csv").query("procedure == 'R02 standardised'")
    np.testing.assert_allclose(table["balanced_accuracy"], old_metrics["balanced_accuracy"], rtol=0, atol=1e-15)
    write_csv(output / "tables/performance.csv", table)
    write_csv(output / "tables/paired_intervals.csv", intervals)
    write_json(output / "validation/reproduction.json", {
        "folds": len(records), "rows_per_arm": len(truth), "equal_archived_prediction_files": True,
        "exact_candidate_cut_and_inner_grids": True, "seed": run.plan["random_seed"],
        "sensor_fit_warnings": sorted({warning for record in records for warning in record["producer_warnings"]}),
        "prediction_sha256": {arm: file_sha256(output / "predictions" / f"{arm}.csv") for arm in ARMS},
    })
    return table, intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--full-training", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    out = root / FINAL_OUTPUT
    _, run, reference, signature = prepare_final_run(root, out)
    records = replay_r02(root, out, run, signature, workers=args.workers, full_training=args.full_training)
    performance, _ = evaluate_r02(root, out, run, records, reference)
    print(performance.to_string(index=False))


if __name__ == "__main__":
    main()
