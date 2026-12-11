"""Refit the Iteration 3 procedure for inference on previously unseen participants."""

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd

from valence_model import load_pipeline

from .data import KEYS, TARGET, by_scene_key, file_sha256
from .features import FeatureManifest, load_feature_manifest, sensor_features
from .io import fingerprint, read_json, software_versions, write_csv, write_json
from .joint_optimisation import DEFINITION, sensor_masks
from .models import model_family
from .multimodal_stacking import empirical_score, fit_modality_scores, positional_rows, sensor_indices
from .preprocessing import training_pipeline, validate_sensor_matrix
from .sampling import training_sample
from .threshold_optimisation import BASE_THRESHOLDS, Scores, _rule
from .training import FoldData
from .valence_aware_optimisation import select_pipeline

FROZEN_VALENCE = Path("valence_model/final/valence_pipeline.joblib")


def select_deployment_pipeline(candidates, records, threshold_search):
    """Average existing grouped inner balanced accuracies for every candidate and cut."""
    scenarios, trials = [], []
    for candidate in candidates:
        cid = candidate["candidate_id"]
        svm = candidate["model"] == "rbf_svm"
        native = BASE_THRESHOLDS[svm]
        cuts = threshold_search["svm_percentile_offset" if svm else "probability"]
        scores = []
        for fold in records:
            trial = fold["trials"][cid - 1]
            if trial["candidate_id"] != cid or [item["candidate"] for item in trial["threshold_scores"]] != cuts:
                raise ValueError("Deployment selection requires the complete grouped inner panel and cut grid.")
            scores.append([item["pooled_inner_balanced_accuracy"] for item in trial["threshold_scores"]])
        mean = dict(zip(cuts, np.mean(scores, axis=0).tolist(), strict=True))
        best = max(mean.values())
        cut = min((value for value in cuts if best - mean[value] <= 1e-12),
                  key=lambda value: (round(abs(value - native), 12), value))
        scenarios.extend({"candidate_id": cid, "architecture": candidate["architecture"], "threshold_candidate": value,
                          "mean_grouped_inner_balanced_accuracy": mean[value], "outer_training_partitions": len(records)}
                         for value in cuts)
        trials.append({"candidate_id": cid, "inner_balanced_accuracy": mean[cut], "threshold_candidate": cut,
                       "native_threshold": cut == native})
    selected = select_pipeline(trials)
    return candidates[selected["candidate_id"] - 1], selected, pd.DataFrame(scenarios)


def _fit_classifier(matrix, target, spec, seed):
    """Persist the same training transformations and weighting used by the research runner."""
    family = model_family("binary", spec["model"])
    classifier = family.factory(seed, **spec["parameters"])
    pipe = training_pipeline(classifier, scale=family.scale)
    if spec["balancing"] == "none":
        return pipe.fit(matrix, target)
    transformed = pipe[:-1].fit_transform(matrix)
    rows, weights, _ = training_sample(target, spec["balancing"], seed)
    classifier.fit(transformed[rows], target[rows], **({} if weights is None else {"sample_weight": weights}))
    return pipe


def _score(pipe, matrix, svm):
    return pipe.decision_function(matrix) if svm else pipe.predict_proba(matrix)[:, 1]


@dataclass
class ModalityModel:
    columns: tuple[str, ...]
    model: object
    score_reference: np.ndarray
    svm: bool

    def predict(self, sensors: pd.DataFrame):
        score = _score(self.model, sensors.loc[:, list(self.columns)].to_numpy(dtype=float), self.svm)
        return empirical_score(self.score_reference, score)


@dataclass
class EmpathyModel:
    arm: str
    manifest: FeatureManifest
    representation: str
    sensor_columns: tuple[str, ...]
    modality_models: dict[str, ModalityModel]
    classifier: object
    svm: bool
    threshold_candidate: float
    score_reference: np.ndarray
    frozen_valence_sha256: str | None
    frozen_valence: object | None = field(default=None, repr=False)

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Predict binary Empathy from one row of extracted scene sensor features per observation."""
        if frame.empty or frame.columns.has_duplicates:
            raise ValueError("Supply one or more scene rows with unique sensor column names.")
        missing = set(self.manifest.original).difference(frame.columns)
        if missing:
            raise ValueError(f"Missing raw scene features: {', '.join(sorted(missing))}")
        raw = frame.loc[:, list(self.manifest.original)].apply(pd.to_numeric, errors="raise")
        if np.isinf(raw.to_numpy(dtype=float)).any():
            raise ValueError("Sensor features cannot contain infinity.")
        sensors = sensor_features(raw, self.manifest, self.representation)
        validate_sensor_matrix(sensors, self.manifest.columns(self.representation), frame.index)
        blocks = self._sensor_blocks(sensors)
        if self.arm == "E02":
            if self.frozen_valence is None:
                raise ValueError("Reload the verified frozen Valence export for E02.")
            bit = self.frozen_valence.predict(raw)
            blocks.append(bit)
        matrix = np.column_stack(blocks)
        default = self.classifier.predict(matrix)
        score = _score(self.classifier, matrix, self.svm)
        labels, _, _ = _rule(Scores(default, default, score, self.score_reference), self.threshold_candidate, self.svm)
        percentile = np.searchsorted(np.sort(self.score_reference), score, side="right") / len(self.score_reference)
        result = pd.DataFrame({"prediction": labels, "empathy_class": np.asarray(DEFINITION.classes)[labels],
                               "native_score": score, "training_score_percentile": percentile}, index=frame.index)
        if self.arm == "E02":
            result["predicted_valence"] = bit
        return result

    def _sensor_blocks(self, sensors: pd.DataFrame) -> list[np.ndarray]:
        blocks = []
        if self.sensor_columns:
            blocks.append(sensors.loc[:, list(self.sensor_columns)].to_numpy(dtype=float))
        blocks.extend(model.predict(sensors) for model in self.modality_models.values())
        return blocks


def load_empathy_model(path: Path, *, valence_path: Path | None = None) -> EmpathyModel:
    """Load a locally trusted refit and verify the external frozen Valence dependency."""
    manifest = read_json(path.with_suffix(".json"))
    if file_sha256(path) != manifest["joblib_sha256"]:
        raise ValueError("The deployment file does not match the export manifest.")
    model = joblib.load(path)
    if not isinstance(model, EmpathyModel) or model.arm != manifest["experiment"]:
        raise ValueError("Invalid Empathy deployment artifact.")
    if model.arm == "E02":
        if valence_path is None:
            valence_path = Path(__file__).resolve().parents[2] / FROZEN_VALENCE
        if file_sha256(valence_path) != model.frozen_valence_sha256:
            raise ValueError("The frozen Valence refit differs from the validated dependency.")
        model.frozen_valence = load_pipeline(valence_path)
    return model


def _outer_valence(run, frame, folds):
    """Collect the held-out binary Valence predictions for final development fitting only."""
    aligned = run.arms["E02"].data.valence
    people = frame[KEYS[0]].to_numpy()
    covered = np.zeros(len(frame), dtype=int)
    codes = np.full(len(frame), np.nan)
    for fold in folds:
        split = fold.outer
        rows = positional_rows(people, split.held_out)
        codes[rows] = aligned[split.name][split.name][1].ravel()
        covered[rows] += 1
    if not np.all(covered == 1) or not np.isin(codes, [0, 1]).all():
        raise ValueError("Deployment training requires one frozen out-of-fold Valence code per observation.")
    return codes


def _fit_modality_stack(run, frame, folds, target, profile, features, configuration):
    """Build strictly LOPO modality training scores and persist full-data base fits."""
    seed = configuration["random_seed"]
    cutoff = configuration["plan"]["spearman_cutoff"]
    people = frame[KEYS[0]].to_numpy()
    prepared, models, trace = [], {}, {}
    for name, matrix in run.modality_inputs[profile["representation"]].items():
        columns = features.groups(profile["representation"])[name]
        covered = np.zeros(len(frame), dtype=int)
        scores = np.full(len(frame), np.nan)
        for fold in folds:
            train = positional_rows(people, fold.outer.train)
            held = positional_rows(people, fold.outer.held_out)
            if np.intersect1d(people[train], people[held]).size:
                raise ValueError("A modality producer saw its assigned held-out participant.")
            part = FoldData(matrix[train], matrix[held], target[train], target[held], held, DEFINITION.boundaries)
            scores[held], _, messages = fit_modality_scores(part, profile, DEFINITION, seed, cutoff)
            if messages:
                trace.setdefault("warnings", {})[fold.outer.name] = messages
            covered[held] += 1
        if not np.all(covered == 1) or not np.isfinite(scores).all():
            raise ValueError("Incomplete cross-fitted development modality scores.")
        indices = sensor_indices(matrix, profile["preparation"], cutoff)
        design = matrix[:, indices]
        model = _fit_classifier(design, target, profile, seed)
        svm = profile["model"] == "rbf_svm"
        models[name] = ModalityModel(tuple(columns[i] for i in indices), model, _score(model, design, svm), svm)
        prepared.append(scores)
    return prepared, models, trace


def _fit_deployment(root, run, arm, candidate, choice):
    source = run.arms[arm]
    features = load_feature_manifest(root / "valence_model/feature_manifest.json")
    frame, folds, config = source.data.frame, source.data.folds, source.configuration
    target = DEFINITION.encode(frame[TARGET]).cat.codes.to_numpy()
    rep = candidate["representation"]
    matrix = source.data.features[rep]
    seed = config["random_seed"]
    indices, modalities, trace = (), {}, {}
    if candidate["architecture"] == "M01":
        masks = sensor_masks(matrix, target, run.sources[arm].configuration["plan"])
        prep = candidate["feature_preparation"]
        indices = masks[prep["method"], prep.get("sensor_count")]
        blocks = [matrix[:, indices]]
    else:
        profile = config["plan"]["modality_profiles"][candidate["profile"]]
        blocks, modalities, trace = _fit_modality_stack(run, frame, folds, target, profile, features, config)
        if candidate["architecture"] == "M03":
            indices = sensor_indices(matrix, candidate["preparation"], config["plan"]["spearman_cutoff"])
            blocks.insert(0, matrix[:, indices])
    valence_digest = None
    if arm == "E02":
        blocks.append(_outer_valence(run, frame, folds))
        valence_digest = file_sha256(root / FROZEN_VALENCE)
    design = np.column_stack(blocks)
    classifier = _fit_classifier(design, target, candidate, seed)
    svm = candidate["model"] == "rbf_svm"
    reference = _score(classifier, design, svm)
    model = EmpathyModel(arm, features, rep, tuple(features.columns(rep)[i] for i in indices), modalities,
                         classifier, svm, choice["threshold_candidate"], reference, valence_digest)
    default = classifier.predict(design)
    _, applied, quantile = _rule(Scores(target, default, reference, reference), model.threshold_candidate, svm)
    trace.update({
        "training_keys_sha256": fingerprint(by_scene_key(frame).index.tolist()),
        "training_design_sha256": sha256(np.ascontiguousarray(design, dtype="<f8").tobytes()).hexdigest(),
        "sensor_columns": list(model.sensor_columns),
        "modality_columns": {name: list(item.columns) for name, item in modalities.items()},
        "training_rows": len(design), "training_participants": len(folds), "threshold_candidate": model.threshold_candidate,
        "threshold_on_native_score": applied, "svm_training_margin_quantile": quantile,
        "valence_training": "Frozen LOPO held-out code for each development observation" if arm == "E02" else None,
        "valence_inference_sha256": valence_digest,
    })
    return model, trace


def export_deployment(root, run, records, directory: Path):
    """Select the refits from grouped inner results and verify each exported model after reload."""
    directory.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for arm, source in run.arms.items():
        config = source.configuration
        candidate, choice, scores = select_deployment_pipeline(config["candidates"], records[arm],
                                                              config["threshold_search"])
        write_csv(directory / f"{arm}_grouped_selection.csv", scores)
        model, trace = _fit_deployment(root, run, arm, candidate, choice)
        path = directory / f"{arm}.joblib"
        valence_path = root / FROZEN_VALENCE
        if arm == "E02":
            model.frozen_valence = load_pipeline(valence_path)
        # Check deployment behaviour without reporting in-sample performance.
        probe = source.data.frame.iloc[[0, len(source.data.frame) // 2, -1]]
        expected = model.predict(probe)
        model.frozen_valence = None
        with NamedTemporaryFile(dir=directory, delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            joblib.dump(model, temp_path, compress=3)
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
        info = {
            "experiment": arm, "use": "Full development refit for future inference",
            "candidate": candidate, "grouped_selection": choice,
            "selection_rule": "Mean balanced accuracy across the 96 saved outer-training grouped inner score grids. "
                              "Ties use the Iteration 3 threshold and candidate rules. Outer-test scores were omitted.",
            "source_training_metadata_sha256": file_sha256(source.directory / "training_metadata/T02-A_multimodal_fusion_optimised.json"),
            "raw_feature_schema": list(model.manifest.original), "target": {"id": "T02-A", "boundary": 2.0, "classes": DEFINITION.classes},
            "data_provenance": config["data_provenance"], "phase_code_sha256": config["phase_code_sha256"],
            "deployment_code_sha256": file_sha256(Path(__file__)), "repository_commit": config["repository_base_commit"],
            "software": software_versions(), "joblib_sha256": file_sha256(path), **trace,
        }
        write_json(path.with_suffix(".json"), info)
        reloaded = load_empathy_model(path, valence_path=valence_path)
        pd.testing.assert_frame_equal(expected, reloaded.predict(probe), check_exact=True)
        separately = pd.concat([reloaded.predict(probe.iloc[[i]]) for i in range(len(probe))])
        pd.testing.assert_frame_equal(expected, separately, atol=1e-12, rtol=0)
        info["reload_inference_verified"] = True
        info["probe_scene_count"] = len(probe)
        write_json(path.with_suffix(".json"), info)
        manifests[arm] = info
    return manifests
