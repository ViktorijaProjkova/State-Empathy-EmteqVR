"""Select and freeze the two final R02 full-development refits."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from valence_model import load_pipeline

from .data import KEYS, TARGET, file_sha256
from .features import load_feature_manifest
from .final_r02_evaluation import ARMS, FINAL_OUTPUT
from .fusion_deployment import (
    FROZEN_VALENCE, EmpathyModel, ModalityModel, _fit_classifier, _fit_deployment, _outer_valence, _score,
    load_empathy_model, select_deployment_pipeline,
)
from .io import fingerprint, read_json, software_versions, write_csv, write_json
from .joint_optimisation import DEFINITION, _fit_scores
from .multimodal_stacking import positional_rows, sensor_indices
from .refinement_scores import standardised_score
from .repository_layout import MAIN_OUTPUT
from .sampling import training_sample
from .threshold_optimisation import Scores, _rule
from .training import FoldData
from .valence_integration import PREDICTED_VALENCE, VALENCE_CLASSES, VALENCE_LABELS


class StandardisedModalityModel(ModalityModel):
    """Persist the R02 original training scores and apply the same scored transform."""

    def predict(self, sensors):
        score = _score(self.model, sensors.loc[:, list(self.columns)].to_numpy(dtype=float), self.svm)
        logistic = isinstance(self.model.named_steps["model"], LogisticRegression)
        return standardised_score(self.score_reference, score, logistic=logistic)


def select_refits(run, records):
    """Pick one candidate and cut per arm from all archived-design inner grids."""
    candidates = [{**candidate, "candidate_id": index} for index, candidate in enumerate(run.candidates.values(), 1)]
    result = {}
    for arm in ARMS:
        grouped = [{"trials": [
            {"candidate_id": i, "threshold_scores": [
                {"candidate": row["cut"], "pooled_inner_balanced_accuracy": row["ba"]}
                for row in record["arms"][arm]["inner_grid"][key]
            ]} for i, key in enumerate(run.candidates, 1)
        ]} for record in records]
        cuts = run.fusion.arms[arm].configuration["threshold_search"]
        _, choice, grid = select_deployment_pipeline(candidates, grouped, cuts)
        candidate_key = tuple(run.candidates)[choice["candidate_id"] - 1]
        grid["candidate_key"] = grid["candidate_id"].map(dict(enumerate(run.candidates, 1)))
        result[arm] = (candidate_key, run.candidates[candidate_key], choice, grid)
    return result


def _fit_standardised_stack(root, run, arm, candidate, choice, feature_manifest):
    source = run.fusion.arms[arm]
    frame, folds, setup = source.data.frame, source.data.folds, source.configuration
    representation = candidate["representation"]
    profile = setup["plan"]["modality_profiles"][candidate["profile"]]
    cutoff, seed = setup["plan"]["spearman_cutoff"], run.plan["random_seed"]
    people = frame[KEYS[0]].to_numpy()
    truth = DEFINITION.encode(frame[TARGET]).cat.codes.to_numpy()
    svm_base = profile["model"] == "rbf_svm"
    logistic = profile["model"] == "logistic"
    modalities, columns, score_blocks = {}, (), []
    for modality, matrix in run.fusion.modality_inputs[representation].items():
        names = feature_manifest.groups(representation)[modality]
        oof = np.full(len(truth), np.nan)
        coverage = np.zeros(len(truth), dtype=int)
        for fold in folds:
            train, held = (positional_rows(people, ids) for ids in (fold.outer.train, fold.outer.held_out))
            if np.intersect1d(people[train], people[held]).size:
                raise ValueError("A development producer saw the receiving participant.")
            keep = sensor_indices(matrix[train], profile["preparation"], cutoff)
            part = FoldData(matrix[train][:, keep], matrix[held][:, keep], truth[train], truth[held], held, DEFINITION.boundaries)
            scores, _ = _fit_scores(part, profile, seed, training_reference=True)
            oof[held] = standardised_score(scores.train, scores.held, logistic=logistic)
            coverage[held] += 1
        if not np.all(coverage == 1) or not np.isfinite(oof).all():
            raise ValueError("Development cross-fitting requires one finite Empathy score per scene.")
        indices = sensor_indices(matrix, profile["preparation"], cutoff)
        design = matrix[:, indices]
        base = _fit_classifier(design, truth, profile, seed)
        modalities[modality] = StandardisedModalityModel(tuple(names[i] for i in indices), base,
                                                         _score(base, design, svm_base), svm_base)
        score_blocks.append(oof)
    if candidate["architecture"] == "M03":
        matrix = source.data.features[representation]
        selected = sensor_indices(matrix, candidate["preparation"], cutoff)
        columns = tuple(feature_manifest.columns(representation)[i] for i in selected)
        score_blocks.insert(0, matrix[:, selected])
    valence_hash = None
    if arm == "E02":
        score_blocks.append(_outer_valence(run.fusion, frame, folds))
        valence_hash = file_sha256(root / FROZEN_VALENCE)
    design = np.column_stack(score_blocks)
    classifier = _fit_classifier(design, truth, candidate, seed)
    svm = candidate["model"] == "rbf_svm"
    reference = _score(classifier, design, svm)
    model = EmpathyModel(arm, feature_manifest, representation, columns, modalities, classifier, svm,
                         choice["threshold_candidate"], reference, valence_hash)
    _, cut, quantile = _rule(Scores(truth, classifier.predict(design), reference, reference), model.threshold_candidate, svm)
    trace = {"threshold_on_native_score": cut, "svm_training_margin_quantile": quantile,
             "training_design_sha256": sha256(np.ascontiguousarray(design, dtype="<f8").tobytes()).hexdigest(),
             "valence_inference_sha256": valence_hash}
    return model, trace


def _feature_schema(model, inventory):
    definitions = inventory.set_index("feature")
    raw = list(model.manifest.original)
    base_models = {modality: list(estimator.columns) for modality, estimator in model.modality_models.items()}
    direct = list(model.sensor_columns)
    used = set(direct).union(*base_models.values())
    sensor_features = [column for column in model.manifest.columns(model.representation) if column in used]
    required = set()
    for column in sensor_features:
        if column in raw:
            required.add(column)
        else:
            stem = column.rsplit("_", 1)[0]
            required.update((f"{stem}_min", f"{stem}_max"))
    raw_schema = [{"position": i, "feature": name, "dtype": "numeric, converted to float64",
                   "modality": definitions.at[name, "modality"], "units": definitions.at[name, "units"]}
                  for i, name in enumerate(raw, 1)]
    retained = definitions.loc[sensor_features].reset_index().to_dict(orient="records")
    classifier_inputs = direct + [f"{name}_empathy_score" for name in base_models]
    valence = None
    if model.arm == "E02":
        classifier_inputs.append(PREDICTED_VALENCE)
        valence = {"raw_schema": raw, "binary_codes": VALENCE_CLASSES, "semantic_labels": VALENCE_LABELS,
                   "integration": "Append one frozen binary output as the last Stage 3 classifier input",
                   "artifact": FROZEN_VALENCE.as_posix(), "artifact_sha256": model.frozen_valence_sha256}
    if len(classifier_inputs) != model.classifier.n_features_in_:
        raise ValueError("The manifest and final classifier have different input widths.")
    return {"raw_input_schema": raw_schema, "raw_feature_schema": raw,
            "raw_modalities": list(dict.fromkeys(row["modality"] for row in raw_schema)),
            "missing_values": "Training-median imputation accepts missing cells; all declared columns must be supplied",
            "downstream_raw_feature_dependencies": [feature for feature in raw if feature in required],
            "retained_sensor_features": retained,
            "retained_sensor_counts_by_modality": {
                name: sum(row["modality"] == name for row in retained) for name in model.manifest.modalities
            },
            "direct_sensor_features": direct, "modality_estimator_inputs": base_models,
            "intermediate_empathy_features": [f"{name}_empathy_score" for name in base_models],
            "final_classifier_inputs": classifier_inputs, "valence": valence}


def _fit_metadata(pipeline, strategy, target, seed):
    counts = np.bincount(target, minlength=2).tolist()
    sampling = {"observed_counts": counts, "fitted_counts": counts, "class_weights": None}
    if strategy != "none":
        sampling = training_sample(target, strategy, seed)[2]
    scaler = pipeline.named_steps["scale"]
    return {"imputation": "median; keep_empty_features=True",
            "imputer_statistics": pipeline.named_steps["impute"].statistics_.tolist(),
            "scaling": None if isinstance(scaler, str) else {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
            "estimator": type(pipeline.named_steps["model"]).__name__,
            "estimator_parameters": pipeline.named_steps["model"].get_params(deep=False),
            "balancing": strategy, "sampling": sampling}


def export_final_refits(root, directory, final, run, chosen, inventory, *, full_training=False):
    """Export or verify the versioned refits and exact schemas."""
    if (final["refit_selection"] != "mean_saved_grouped_inner_balanced_accuracy_per_candidate_and_cut"
        or final["refit_stacking_scores"] != "leave_one_participant_out"
        or final["inference_valence"] != FROZEN_VALENCE.as_posix()):
        raise ValueError("Unsupported deployment selection protocol.")
    directory.mkdir(parents=True, exist_ok=True)
    features = load_feature_manifest(root / "valence_model/feature_manifest.json")
    target = DEFINITION.encode(run.fusion.arms["E01"].data.frame[TARGET]).cat.codes.to_numpy()
    manifests = {}
    for arm, (key, candidate, choice, grid) in chosen.items():
        path = directory / f"{arm}.joblib"
        frame = run.fusion.arms[arm].data.frame
        raw_probe = frame.iloc[[0, len(frame) // 2, -1]][list(features.original)]
        training_provenance = run.fusion.sources[arm].configuration["data_provenance"]
        if path.exists() and not full_training:
            manifest = read_json(path.with_suffix(".json"))
            if (manifest["candidate"] != candidate or manifest["candidate_key"] != key
                or manifest["grouped_selection"] != choice or manifest["data_provenance"] != training_provenance
                or manifest["version"] != final["version"]):
                raise ValueError(f"The existing {arm} deployment differs from the final selection or inputs.")
            model = load_empathy_model(path)
            if fingerprint(_feature_schema(model, inventory)) != fingerprint(manifest["features"]):
                raise ValueError(f"The cached {arm} feature manifest differs from the fitted model.")
            manifests[arm] = manifest
            continue
        if candidate["architecture"] == "M01":
            model, trace = _fit_deployment(root, run.fusion, arm, candidate, choice)
        else:
            model, trace = _fit_standardised_stack(root, run, arm, candidate, choice, features)
        schema = _feature_schema(model, inventory)
        profile = run.fusion.arms[arm].configuration["plan"]["modality_profiles"].get(candidate.get("profile"))
        base_metadata = {}
        for modality, base in model.modality_models.items():
            raw = base.score_reference
            if profile["model"] == "logistic":
                raw = logit(np.clip(raw, 1e-8, 1 - 1e-8))
            base_metadata[modality] = {
                **_fit_metadata(base.model, profile["balancing"], target, run.plan["random_seed"]),
                "score_standardisation": {"mean": float(raw.mean()), "population_sd": float(raw.std()),
                                          "constant_scale_cutoff": 1e-10},
            }
        if arm == "E02":
            model.frozen_valence = load_pipeline(root / FROZEN_VALENCE)
        expected = model.predict(raw_probe)
        if arm == "E02":
            np.testing.assert_array_equal(expected["predicted_valence"], model.frozen_valence.predict(raw_probe))
        model.frozen_valence = None
        if path.exists():
            current = load_empathy_model(path)
            old = read_json(path.with_suffix(".json"))
            if (old["candidate"] != candidate or old["grouped_selection"] != choice
                or old["data_provenance"] != training_provenance
                or old["training_trace"]["training_design_sha256"] != trace["training_design_sha256"]
                or old["training_trace"]["threshold_on_native_score"] != trace["threshold_on_native_score"]
                or fingerprint(old["features"]) != fingerprint(schema)):
                raise ValueError(f"Fresh refit disagrees with the frozen {arm} deployment.")
            pd.testing.assert_frame_equal(expected, current.predict(raw_probe), check_exact=True)
            manifests[arm] = old
            continue
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            joblib.dump(model, temporary, compress=3)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        manifest = {
            "version": final["version"], "experiment": arm, "use": "Full-development refit for future inference",
            "target": {"id": DEFINITION.identifier, "midpoint": 2.0, "mapping": dict(enumerate(DEFINITION.classes))},
            "candidate": candidate, "candidate_key": key, "grouped_selection": choice,
            "selection_method": final["refit_selection"], "search_budget": len(run.candidates),
            "features": schema, "raw_feature_schema": schema["raw_feature_schema"], "base_preprocessing": base_metadata,
            "classifier_preprocessing": _fit_metadata(model.classifier, candidate["balancing"], target, run.plan["random_seed"]),
            "empathy_score_standardisation_active": bool(model.modality_models), "training_trace": trace,
            "training_participants": len(run.fusion.arms[arm].data.folds), "training_rows": len(frame),
            "development_meta_features": "Strict LOPO Empathy scores" if model.modality_models else None,
            "development_valence": "One original out-of-fold binary code for every development scene" if arm == "E02" else None,
            "training_keys_sha256": fingerprint(frame[KEYS].to_numpy().tolist()),
            "held_out_predictions_sha256": file_sha256(root / FINAL_OUTPUT / "predictions" / f"{arm}.csv"),
            "data_provenance": training_provenance, "software": software_versions(),
            "repository_commit": run.fusion.sources[arm].configuration["repository_base_commit"],
            "joblib_sha256": file_sha256(path),
        }
        write_json(path.with_suffix(".json"), manifest)
        write_csv(directory / f"{arm}_grouped_selection.csv", grid)
        loaded = load_empathy_model(path)
        pd.testing.assert_frame_equal(expected, loaded.predict(raw_probe), check_exact=True)
        pd.testing.assert_frame_equal(expected, loaded.predict(raw_probe.iloc[:, ::-1].assign(extra=1)), check_exact=True)
        single = pd.concat([loaded.predict(raw_probe.iloc[[i]]) for i in range(len(raw_probe))])
        pd.testing.assert_frame_equal(expected, single, atol=1e-12, rtol=0)
        manifest["reload_inference_verified"] = True
        manifest["probe_scene_count"] = len(raw_probe)
        write_json(path.with_suffix(".json"), manifest)
        manifests[arm] = manifest
    return manifests


def load_final_model(root, arm):
    """Load the frozen release from a trusted project checkout."""
    if arm not in ARMS:
        raise ValueError(f"Choose one of {', '.join(ARMS)}.")
    final = read_json(root / FINAL_OUTPUT / "freeze_manifest.json")
    directory = root / MAIN_OUTPUT / "models" / final["version"]
    path = directory / f"{arm}.joblib"
    for artifact in (path, path.with_suffix(".json")):
        if file_sha256(artifact) != final["release_files"][artifact.relative_to(root).as_posix()]:
            raise ValueError(f"Frozen release checksum mismatch for {artifact.name}.")
    return load_empathy_model(path, valence_path=root / FROZEN_VALENCE)
