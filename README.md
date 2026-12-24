# State Empathy prediction from wearable sensors

This project studies participant-independent prediction of Low and High State Empathy in VR. The nominated exploratory workflow compares wearable sensor features with the same features plus binary predicted Valence.

## Main workflow

[Notebook 07](notebooks/07_ml_multimodal_fusion.ipynb) runs the frozen R02 Standardised Multimodal Fusion workflow on the original 384 scenes from 96 participants. The matched nested leave-one-participant-out evaluation uses T02-A at 2.0, FS01 and FS02, 42 candidates per arm, and the original binary Valence predictions for each fold and role. Balanced accuracy is the primary metric.

| Arm | Balanced accuracy | Low recall | High recall | Macro F1 | Accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| E01 · Sensors | 55.89% | 47.00% | 64.79% | 54.35% | 60.16% | 0.572 |
| E02 · Sensors and predicted Valence | 58.75% | 52.00% | 65.49% | 56.71% | 61.98% | 0.581 |

The matched difference was +2.85 percentage points (paired 95% participant-bootstrap CI −4.15 to +9.60). E02 improved by +0.88 points over Iteration 3 (95% CI −4.22 to +5.99). R02 was nominated retrospectively on the same development cohort. Its improvement remains unestablished, the 60% objective was unmet, and independent validation is required.

Run from the repository root with Python 3.12.0, NumPy 2.4.1, pandas 2.3.3, SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3 and PyYAML 6.0.3. The notebook uses the verified replay and deployment exports on routine runs. Set `EMPATHY_REFIT_EVALUATION=1` and optionally `EMPATHY_WORKERS=8` to refit the full R02 evaluation and compare it with the archive. The previous experimental notebooks can remain closed.

```bash
python -B -m src.ml.final_r02_workflow
python -B -m src.ml.final_r02_workflow --full-training --workers 8
```

The final specification is available as [Markdown](outputs/07_ml_multimodal_fusion/final_r02/final_model_specification.md) and [JSON](outputs/07_ml_multimodal_fusion/final_r02/final_model_specification.json). The [freeze manifest](outputs/07_ml_multimodal_fusion/final_r02/freeze_manifest.json) records version `r02_standardised_v1` and checksums for the inputs, implementation and release artifacts.

## Inference for a new participant

The versioned full-development refits are `outputs/07_ml_multimodal_fusion/models/r02_standardised_v1/E01.joblib` and `E02.joblib`. Both selected class-weighted RBF SVM early fusion with 23 correlation-filtered FS01 sensor features, C = 0.5 and gamma = 0.1. The chosen training margin percentile offset was −0.10. The applied margins were −0.280241 for E01 and −0.225875 for E02. E02 appends the binary frozen Valence output as classifier input 24. Neither early-fusion refit uses modality-score standardisation. Selection used the mean of the saved grouped inner balanced-accuracy grids at each candidate and cut. E02 trained on one verified outer-held-out Valence code per scene. Future E02 inference calls the original frozen Valence model.

Supply a CSV containing one previously extracted scene per row and the 36 named numeric raw sensor summaries documented in the model manifests. The loader aligns columns by name, ignores extra columns and uses the saved median imputer for missing values. It returns the binary Empathy prediction, class name, native classifier score and training-relative score percentile, plus the frozen binary Valence code for E02.

```bash
python -B -m src.ml.final_r02_workflow --arm E02 \
  --predict new_scene_features.csv --prediction-output new_scene_predictions.csv
```

Use local, trusted Joblib files. The loader verifies the model and manifest checksums and verifies the frozen Valence dependency before loading E02.

## Notebooks and output layout

| Notebook | Artifacts |
|---|---|
| [07 · Final R02 Standardised Multimodal Fusion](notebooks/07_ml_multimodal_fusion.ipynb) | `outputs/07_ml_multimodal_fusion/final_r02/` |
| [07 · Iteration 3 archive](notebooks/experiments/07_multimodal_fusion_iteration_3_archive.ipynb) | `outputs/07_ml_multimodal_fusion/evaluation/` and `models/iteration_3/` |
| [01 · Initial models and targets](notebooks/experiments/01_initial_models_and_targets.ipynb) | `outputs/experiments/01_initial_models_and_targets/` |
| [02 · Class balancing and thresholds](notebooks/experiments/02_class_balancing_and_thresholds.ipynb) | `outputs/experiments/02_class_balancing_and_thresholds/` |
| [03 · Feature selection](notebooks/experiments/03_feature_selection.ipynb) | `outputs/experiments/03_feature_selection/` |
| [04 · Actual-Valence reference](notebooks/experiments/04_actual_valence_reference.ipynb) | `outputs/experiments/04_actual_valence_reference/` |
| [05 · Joint and Valence-aware optimisation](notebooks/experiments/05_joint_and_valence_aware_optimisation.ipynb) | `outputs/experiments/05_joint_and_valence_aware_optimisation/` |
| [06 · Multimodal fusion and ensembles](notebooks/experiments/06_multimodal_fusion_and_ensembles.ipynb) | `outputs/experiments/06_multimodal_fusion_and_ensembles/` |
| [07 · Transformers and foundation models](notebooks/experiments/07_transformer_foundation_models.ipynb) | `outputs/experiments/07_transformer_foundation_models/` |
| [08 · Selective multimodal stacking](notebooks/experiments/08_selective_multimodal_stacking.ipynb) | `outputs/experiments/08_selective_multimodal_stacking/` |
| [09 · Additional sensor features](notebooks/experiments/09_additional_sensor_features.ipynb) | `outputs/experiments/09_additional_sensor_features/` |
| [10 · Multimodal fusion refinement](notebooks/experiments/10_multimodal_fusion_refinement.ipynb) | `outputs/experiments/10_multimodal_fusion_refinement/` |

Notebooks 01–06 outside the experiment folder retain their existing positions. The exact pre-consolidation versions of the three superseded notebooks are in local Git commit `e89493c`. Their result files moved into the canonical layout with byte-identical contents. Iteration 3’s canonical E01, E02 and comparison archives are under `outputs/07_ml_multimodal_fusion/evaluation/`, with a link from experiment 06. Iteration 3 deployment files remain at their original paths and can also be reached through relative links in `models/iteration_3/`. The split manifest is in `outputs/07_ml_multimodal_fusion/validation/splits/`.

The historic configuration paths are retained in the archived fingerprints. [The output layout map](configs/research_output_layout.json) defines relative compatibility links that preserve those paths without another copy of the artifacts. If restoring archived outputs from a backup, run `python -m src.ml.repository_layout` to recreate the links. Datasets, generated outputs, participant-level predictions and model files are local and Git-ignored.

## Additional recordings

The local recording audit found five derived sensor stream categories for all 96 participants in the catalogue, with all five locally materialised for 50. Only six cohort participants have explicitly named calibration files, four readable locally, and independently aligned neutral windows remain unverified. The audit and a bounded extension proposal are in the [experiment log](EXPERIMENT_LOG.md).
