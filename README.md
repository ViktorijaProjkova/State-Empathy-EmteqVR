# State Empathy prediction from wearable sensors

This project studies participant-independent prediction of Low and High State Empathy in VR. The nominated exploratory workflow compares wearable sensor features with the same features plus binary predicted Valence.

## Main workflow

[Notebook 07](notebooks/07_ml_multimodal_fusion.ipynb) runs the frozen R02 Standardised Multimodal Fusion workflow on the original 384 scenes from 96 participants. The matched nested leave-one-participant-out evaluation uses T02-A at 2.0, FS01 and FS02, 42 candidates per arm, and the original binary Valence predictions for each fold and role. Balanced accuracy is the primary metric.

| Arm | Balanced accuracy | Low recall | High recall | Macro F1 | Accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| E01 · Sensors | 55.89% | 47.00% | 64.79% | 54.35% | 60.16% | 0.572 |
| E02 · Sensors and predicted Valence | 58.75% | 52.00% | 65.49% | 56.71% | 61.98% | 0.581 |

The matched difference was +2.85 percentage points (paired 95% participant-bootstrap CI −4.15 to +9.60). E02 improved by +0.88 points over Iteration 3 (95% CI −4.22 to +5.99). R02 was nominated retrospectively on the same development cohort. Its improvement remains unestablished, the 60% objective was unmet, and independent validation is required.

Run from the repository root with Python 3.12.0, NumPy 2.4.1, pandas 2.3.3, SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3 and PyYAML 6.0.3. Routine notebook execution reads the verified replay and deployment exports from the local release. The command below replays the held-out evaluation against the archive. Full-development export provenance is pinned to the original freeze revision. The previous experimental notebooks can remain closed.

```bash
python -B -m src.ml.final_r02_evaluation --full-training --workers 8
```

The final specification is available as [Markdown](outputs/07_ml_multimodal_fusion/final_r02/final_model_specification.md) and [JSON](outputs/07_ml_multimodal_fusion/final_r02/final_model_specification.json). The local freeze manifest at `outputs/07_ml_multimodal_fusion/final_r02/freeze_manifest.json` records version `r02_standardised_v1` and checksums for the inputs, implementation and release artifacts.

## Inference for a new participant

The versioned full-development refits are `outputs/07_ml_multimodal_fusion/models/r02_standardised_v1/E01.joblib` and `E02.joblib`. Both selected class-weighted RBF SVM early fusion with 23 correlation-filtered FS01 sensor features, C = 0.5 and gamma = 0.1. The chosen training margin percentile offset was −0.10. The applied margins were −0.280241 for E01 and −0.225875 for E02. E02 appends the binary frozen Valence output as classifier input 24. Neither early-fusion refit uses modality-score standardisation. Selection used the mean of the saved grouped inner balanced-accuracy grids at each candidate and cut. E02 trained on one verified outer-held-out Valence code per scene. Future E02 inference calls the original frozen Valence model.

Supply a CSV containing one previously extracted scene per row and the 36 named numeric raw sensor summaries documented in the model manifests. The loader aligns columns by name, ignores extra columns and uses the saved median imputer for missing values. It returns the binary Empathy prediction, class name, native classifier score and training-relative score percentile, plus the frozen binary Valence code for E02.

```bash
python -B -m src.ml.final_r02_workflow --arm E02 \
  --predict new_scene_features.csv --prediction-output new_scene_predictions.csv
```

Use local, trusted Joblib files. The loader verifies the model and manifest checksums and verifies the frozen Valence dependency before loading E02.

## Interpretation and reproduction prerequisites

With the verified local release available, the final notebook loads the held-out evaluation and regenerates the interpretation tables and figures. The original dataset, archived predictions and fits, and the frozen Valence export including its Python inference package are required local inputs. The release archives may also require the pre-existing local historical notebooks for checksum verification. Obtain these inputs through the project’s private data and artifact storage.

```bash
python -B -m src.ml.final_r02_interpretation --workers 8
python -B -m src.ml.final_r02_interpretation --workers 8 --recompute-importance
```

The interpretation outputs are under `outputs/07_ml_multimodal_fusion/final_r02/interpretation/`. The directory contains a Markdown summary, figure and table inventories, a numerical performance table, paired bootstrap intervals, and the feature and modality sensitivity results. The explicit importance command reconstructs the archived outer-fold winners without selecting new candidates.

The historical results remain in local archive paths. The [archive layout map](configs/research_output_layout.json) defines the compatibility links. After restoring the local artifacts, run `python -B -m src.ml.repository_layout` to recreate them. Datasets, participant-level predictions, fitted model artifacts and generated outputs stay in Git-ignored project folders.
