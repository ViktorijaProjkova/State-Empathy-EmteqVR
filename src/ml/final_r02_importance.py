"""Held-out sensitivity analysis for the archived R02 fold winners."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from valence_model import load_pipeline

from .data import KEYS, TARGET, by_scene_key, file_sha256
from .features import load_feature_manifest, sensor_features
from .final_r02_deployment import StandardisedModalityModel
from .final_r02_evaluation import ARMS, FINAL_OUTPUT, prepare_final_run
from .fusion_deployment import _fit_classifier, _score
from .io import fingerprint, read_json
from .joint_optimisation import DEFINITION
from .multimodal_fusion_refinement import _fit_candidate
from .refinement_scores import ScoreBank
from .threshold_optimisation import Scores, _rule
from .valence_integration import PREDICTED_VALENCE

REPEATS = 64
SEED = 42


@dataclass(frozen=True)
class PermutationPlan:
    columns: dict
    donors: dict
    valence_donors: np.ndarray


def _cycles(count, repeats, rng):
    orders = np.array([rng.permutation(count) for _ in range(repeats)])
    result = np.empty_like(orders)
    np.put_along_axis(result, orders, np.roll(orders, -1, axis=1), axis=1)
    return result


def _bounded_donors(raw, other, is_minimum, repeats, rng):
    """Match complete participant vectors without reversing finite min/max pairs."""
    donor = raw[None, :, :]
    fixed = other[:, None, :]
    finite_donor = np.isfinite(donor)
    admissible = (finite_donor == np.isfinite(raw[:, None, :])).all(axis=2)
    comparable = finite_donor & np.isfinite(fixed)
    ordered = donor <= fixed if is_minimum else donor >= fixed
    valid = admissible & (~comparable | ordered).all(axis=2)
    if not np.diag(valid).all():
        raise ValueError("An original sensor extrema pair fails its own constraints.")
    n = len(raw)
    fixed_penalty = np.eye(n) * (n + 1)
    matches = []
    for _ in range(repeats):
        costs = np.where(valid, rng.random((n, n)) + fixed_penalty, np.inf)
        rows, assigned = linear_sum_assignment(costs)
        if not np.array_equal(rows, np.arange(n)) or not valid[rows, assigned].all():
            raise ValueError("Incomplete or invalid participant-block assignment.")
        matches.append(assigned)
    return np.array(matches)


def participant_permutations(raw, features, repeats=REPEATS, seed=SEED):
    """Map receiver participants to donors without moving their scene positions."""
    if raw.ndim != 3 or raw.shape[1:] != (4, len(features.original)) or len(raw) < 2:
        raise ValueError("Permutation requires complete four-scene raw sensor blocks.")
    rng = np.random.default_rng(seed)
    columns, donors = {}, {}
    for i, name in enumerate(features.original):
        stem, stat = name.rsplit("_", 1)
        opposite = "max" if stat == "min" else "min"
        partner = features.original.index(f"{stem}_{opposite}")
        columns[name] = (i,)
        donors[name] = _bounded_donors(raw[:, :, i], raw[:, :, partner], stat == "min", repeats, rng)
    for name, names in features.groups("FS01").items():
        columns[name] = tuple(features.original.index(feature) for feature in names)
        donors[name] = _cycles(len(raw), repeats, rng)
    return PermutationPlan(columns, donors, _cycles(len(raw), repeats, rng))


@dataclass
class FoldEmpathy:
    representation: str
    direct: tuple
    modality_models: dict
    estimator: object
    svm: bool
    cut: float
    training_scores: np.ndarray

    def decision_design(self, sensors, bit):
        design = [sensors.loc[:, list(self.direct)].to_numpy(dtype=float)] if self.direct else []
        design.extend(model.predict(sensors) for model in self.modality_models.values())
        if bit is not None:
            design.append(bit)
        return np.column_stack(design)

    def predict(self, sensors, bit):
        matrix = self.decision_design(sensors, bit)
        scores = _score(self.estimator, matrix, self.svm)
        default = self.estimator.predict(matrix)
        labels, native_cut, _ = _rule(Scores(default, default, scores, self.training_scores), self.cut, self.svm)
        return labels, scores, default, native_cut


def reconstruct_selected(run, fold, arm, info, bank, caches, features):
    """Refit only the frozen winner on its archived outer training partition."""
    archived = info["metadata"]
    candidate = archived["selected_pipeline"]
    if run.candidates[archived["candidate_key"]] != candidate:
        raise ValueError("A saved winner is outside the frozen R02 panel.")
    if set(fold.outer.train) & set(fold.outer.held_out):
        raise ValueError("The outer training partition contains its held-out participant.")
    part, scores, _, selected, meta = _fit_candidate(run, candidate, bank, arm, fold.outer, caches)
    if selected != archived["selected_features"] or ((PREDICTED_VALENCE in selected) != (arm == "E02")):
        raise ValueError("Reconstructed Empathy inputs differ from the saved winner.")
    if meta is not None and fingerprint({"train": meta.train_scores.tolist(), "held": meta.held_scores.tolist()}) != \
            archived["shared_outer_modality_scores_sha256"]:
        raise ValueError("The strictly cross-fitted meta scores differ from the frozen fit.")
    source = run.fusion.arms[arm]
    representation = candidate["representation"]
    base_models = {}
    direct = tuple(name for name in selected if name in features.columns(representation))
    if meta is not None:
        profile = source.configuration["plan"]["modality_profiles"][candidate["profile"]]
        for modality, matrix in run.fusion.modality_inputs[representation].items():
            columns = tuple(info["sensor_components"][f"base_{modality}"]["retained"])
            ids = [features.groups(representation)[modality].index(name) for name in columns]
            raw = matrix[meta.train_rows][:, ids]
            base = _fit_classifier(raw, part.train_y, profile, bank.seed)
            svm = profile["model"] == "rbf_svm"
            base_models[modality] = StandardisedModalityModel(columns, base, _score(base, raw, svm), svm)
    svm = candidate["model"] == "rbf_svm"
    estimator = _fit_classifier(part.train_x, part.train_y, candidate, bank.seed)
    np.testing.assert_allclose(_score(estimator, part.train_x, svm), scores.train, rtol=0, atol=1e-12)
    reconstructed = FoldEmpathy(representation, direct, base_models, estimator, svm,
                                archived["threshold_candidate"], scores.train)
    raw = source.data.frame.iloc[part.held_rows].loc[:, list(features.original)]
    bit = source.data.valence[fold.outer.name][fold.outer.name][1].ravel() if arm == "E02" else None
    sensor = sensor_features(raw, features, representation)
    np.testing.assert_allclose(reconstructed.decision_design(sensor, bit), part.held_x, atol=1e-12, rtol=0)
    labels, native, default, cut = reconstructed.predict(sensor, bit)
    saved = pd.DataFrame(info["predictions"])
    np.testing.assert_array_equal(labels, saved["prediction"])
    np.testing.assert_array_equal(default, saved["native_prediction"])
    np.testing.assert_allclose(native, saved["native_score"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(np.searchsorted(np.sort(scores.train), scores.held, side="right") / len(scores.train),
                                  saved["roc_score"])
    if cut != archived["outer_applied_threshold"]:
        raise ValueError("Reconstructed operating point differs from the archived cut.")
    return reconstructed, part.held_rows, bit, float(np.max(np.abs(native - saved["native_score"])))


def _raw_batch(raw, receiver, plan, order):
    """Build raw perturbations once per fold, in the held-out rows' original order."""
    keys = tuple(plan.columns)
    repeats = len(plan.valence_donors)
    batch = np.tile(raw[receiver, order], (len(keys), repeats, 1, 1))
    for i, name in enumerate(keys):
        donor = raw[plan.donors[name][:, receiver]][:, order, :]
        for column in plan.columns[name]:
            batch[i, :, :, column] = donor[:, :, column]
    return keys, batch


def run_selected_fold(root, run, fold, features, raw, people, plan, records, valence_reference):
    frame = run.fusion.arms["E01"].data.frame
    participants = frame[KEYS[0]].to_numpy()
    bank = ScoreBank(participants, DEFINITION.encode(frame[TARGET]).cat.codes.to_numpy(), fold, run.plan["random_seed"],
                     run.fusion.arms["E01"].configuration["plan"]["spearman_cutoff"], run.plan["sigmoid_C"])
    saved = records[fold.outer.name]
    cache = ({}, {})
    fitted, validation = {}, {}
    for arm in ARMS:
        model, held, bit, difference = reconstruct_selected(run, fold, arm, saved["arms"][arm], bank, cache, features)
        fitted[arm] = (model, bit)
        validation[arm] = difference
    receiver = int(np.searchsorted(people, fold.outer.held_out[0]))
    scene_order = frame.iloc[held][KEYS[1]].to_numpy() - 1
    np.testing.assert_array_equal(np.sort(scene_order), np.arange(4))
    keys, variants = _raw_batch(raw, receiver, plan, scene_order)
    repeats = len(plan.valence_donors)
    as_frame = pd.DataFrame(variants.reshape(-1, variants.shape[-1]), columns=list(features.original))
    predictions = {}
    # Both treatment arms consume the same sensor variants in each held-out fold.
    for arm, (model, bit) in fitted.items():
        repeated_bit = None if bit is None else np.tile(bit, len(keys) * repeats)
        design = sensor_features(as_frame, features, model.representation)
        labels, _, _, _ = model.predict(design, repeated_bit)
        predictions[arm] = labels.reshape(len(keys), repeats, 4)
    model, bit = fitted["E02"]
    unperturbed = pd.DataFrame(raw[receiver, scene_order], columns=list(features.original))
    upstream_path = root / "valence_model/folds" / fold.outer.name / "valence_pipeline.joblib"
    upstream = load_pipeline(upstream_path)
    upstream_bit = upstream.predict(unperturbed)
    np.testing.assert_array_equal(upstream_bit, bit)
    np.testing.assert_array_equal(upstream_bit, valence_reference[receiver, scene_order])
    if list(upstream.classes_) != [0, 1] or tuple(upstream.raw_features) != features.original:
        raise ValueError("An outer Valence estimator has an inconsistent input or class contract.")
    changes = variants[-5:]
    end_raw = pd.DataFrame(changes.reshape(-1, variants.shape[-1]), columns=list(features.original))
    end_bits = upstream.predict(end_raw)
    end_design = sensor_features(end_raw, features, model.representation)
    end_labels, _, _, _ = model.predict(end_design, end_bits)
    repeated = pd.DataFrame(np.tile(unperturbed.to_numpy(), (repeats, 1)), columns=list(features.original))
    bit_variant = valence_reference[plan.valence_donors[:, receiver]][:, scene_order].ravel()
    bit_labels, _, _, _ = model.predict(sensor_features(repeated, features, model.representation), bit_variant)
    return (receiver, np.argsort(scene_order), predictions, end_labels.reshape(5, repeats, 4),
            bit_labels.reshape(repeats, 4), validation)


def _init(args):
    global _arguments
    _arguments = args


def _run(fold):
    with threadpool_limits(limits=1):
        return run_selected_fold(*_arguments[:2], fold, *_arguments[2:])


def _balanced_scores(truth, labels):
    correct = labels == truth
    return (correct[..., truth == 0].mean(axis=-1) + correct[..., truth == 1].mean(axis=-1)) / 2


def compute_importance(root, frozen, *, workers=1):
    with TemporaryDirectory() as directory:
        final, run, _, _ = prepare_final_run(root, Path(directory))
    frame = run.fusion.arms["E01"].data.frame
    features = load_feature_manifest(root / "valence_model/feature_manifest.json")
    cohort = by_scene_key(frame)
    people = cohort.index.get_level_values(KEYS[0]).unique().to_numpy()
    raw = cohort.loc[:, list(features.original)].to_numpy().reshape(-1, 4, len(features.original))
    plan = participant_permutations(raw, features)
    folds = run.fusion.arms["E01"].data.folds
    records, original_bits = {}, np.full(len(frame), -1, dtype=int)
    frozen_root = root / FINAL_OUTPUT
    for fold in folds:
        name = fold.outer.name
        path = frozen_root / f"folds/{name}.json"
        saved = read_json(path)
        independent = read_json(root / "valence_model/folds" / name / "metadata.json")
        held = np.isin(frame[KEYS[0]].to_numpy(), fold.outer.held_out)
        original_bits[held] = run.fusion.arms["E02"].data.valence[name][name][1].ravel()
        if (saved["payload"]["fold"] != name or fingerprint(saved["payload"]) != saved["content_sha256"]
            or tuple(independent["fit"]["participants"]) != fold.outer.train
            or tuple(independent["score"]["participants"]) != fold.outer.held_out):
            raise ValueError(f"The fold interpretation provenance does not match {name}.")
        fits = {arm: saved["payload"]["arms"][arm]["fit"] for arm in ARMS}
        for arm, fit in fits.items():
            original = by_scene_key(pd.DataFrame(fit["predictions"]))
            pd.testing.assert_frame_equal(original, frozen[arm].loc[original.index], check_exact=True)
        records[name] = {"arms": fits}
    bits = by_scene_key(frame[KEYS].assign(bit=original_bits))["bit"].to_numpy().reshape(-1, 4)
    if not np.isin(bits, [0, 1]).all():
        raise ValueError("Each original scene must have an audited outer-held-out binary Valence code.")
    labels = {arm: np.empty((len(plan.columns), REPEATS, len(people), 4), dtype=np.int8) for arm in ARMS}
    end = np.empty((5, REPEATS, len(people), 4), dtype=np.int8)
    bit = np.empty((REPEATS, len(people), 4), dtype=np.int8)
    errors = {}
    args = (root, run, features, raw, people, plan, records, bits)

    def collect(result):
        receiver, sort, direct, via_valence, shuffled_bit, check = result
        if receiver in errors:
            raise ValueError("Duplicate interpretation rows for a held-out participant.")
        for arm in ARMS:
            labels[arm][:, :, receiver, :] = direct[arm][:, :, sort]
        end[:, :, receiver, :] = via_valence[:, :, sort]
        bit[:, receiver, :] = shuffled_bit[:, sort]
        errors[receiver] = check
        if len(errors) == 1 or len(errors) % 16 == 0:
            print(f"Verified and interpreted {len(errors)}/96 held-out participant folds", flush=True)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(args,)) as pool:
            for future in as_completed([pool.submit(_run, fold) for fold in folds]):
                collect(future.result())
    else:
        _init(args)
        for fold in folds:
            collect(_run(fold))
    if sorted(errors) != list(range(len(people))):
        raise ValueError("Incomplete interpretation fold coverage.")
    truth = DEFINITION.encode(cohort[TARGET]).cat.codes.to_numpy()
    baseline = {arm: _balanced_scores(truth, frozen[arm]["prediction"].to_numpy()) for arm in ARMS}
    arm_metrics = []
    modalities = tuple(features.groups("FS01"))

    def add(arm, kind, name, values, affected=None):
        row = {"arm": arm, "perturbation": kind, "input": name, "repeats": REPEATS}
        if affected is not None:
            row.update(affected)
        flattened = values.reshape(REPEATS, -1)
        delta = 100 * (baseline[arm] - _balanced_scores(truth, flattened))
        for repeat, value in enumerate(delta):
            arm_metrics.append({**row, "repeat": repeat + 1, "ba_decrease_pp": float(value)})

    identities = np.arange(len(people))
    for i, (name, columns) in enumerate(plan.columns.items()):
        donor_ids = plan.donors[name]
        destination = raw[:, :, columns]
        donor = destination[donor_ids]
        equal = (donor == destination) | (np.isnan(donor) & np.isnan(destination))
        stats = {"moved_participant_fraction": (donor_ids != identities).mean(),
                 "changed_scene_fraction": (~equal.all(axis=-1)).mean()}
        kind = "Direct modality" if name in modalities else "Raw sensor feature"
        for arm in ARMS:
            add(arm, kind, name, labels[arm][i], stats)
        if name in modalities:
            add("E02", "End-to-end modality", name, end[modalities.index(name)], stats)
    add("E02", "Valence bit", PREDICTED_VALENCE, bit, {
        "moved_participant_fraction": (plan.valence_donors != identities).mean(),
        "changed_scene_fraction": (bits[plan.valence_donors] != bits).mean(),
    })
    check = {"version": final["version"], "folds": len(folds), "held_out_predictions_per_arm": len(truth),
             "frozen_models_reconstructed": len(folds) * len(ARMS), "selected_only": True,
             "exact_unperturbed_labels_and_native_predictions": True,
             "max_abs_unperturbed_native_score_difference": max(v for pair in errors.values() for v in pair.values()),
             "verified_outer_valence_models": len(folds), "exact_outer_valence_codes": True,
             "permutation_seed": SEED, "repeats": REPEATS, "partition_check": "Saved nested LOPO and archived fold winners",
             "donor_plan_sha256": fingerprint({name: arr.tolist() for name, arr in
                                             {**plan.donors, PREDICTED_VALENCE: plan.valence_donors}.items()}),
             "source_predictions_sha256": {arm: file_sha256(frozen_root / "predictions" / f"{arm}.csv") for arm in ARMS}}
    return pd.DataFrame(arm_metrics), check
