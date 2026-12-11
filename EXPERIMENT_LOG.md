# State empathy experiment log

## Notebook 07 · Initial sensor-only baseline

Notebook 07 completed 94 E01 configurations and saved 36,096 outer held-out predictions. All configurations use the same 384 scenes from 96 participants and the same 96 outer and 480 inner participant partitions. The matrix covers seven target definitions and both sensor representations, with 80 sensor models and 14 dummy configurations. The 14 dummy files give seven distinct references because the FS01 and FS02 dummy predictions agree exactly within each target.

The initial E01 results are exploratory. Sensor regression reduced MAE relative to the median dummy, with predictions compressed towards the centre of the empathy scale. At the fixed midpoint, the leading baseline recovered four of the 100 Low scenes. The adaptive training-median majority dummy outperformed every E01 model on T02-B. It benchmarks a procedure with fold-dependent labels, so its pooled balanced accuracy does not represent chance performance for a fixed target.

## Notebook 08 · Initial matched Valence integration

E02 tests whether a single supervised binary representation learned from the existing sensor data adds predictive value for state empathy. The first two stages reuse the export's five modality-specific Extra Trees classifiers and logistic regression meta-classifier. Stage 3 appends one fold-specific class to the 36 original features (FS01-V, 37 columns) or the 72 extended features (FS02-V, 73 columns). The matched sensor feature ordering, algorithms, candidate grids, preprocessing, seed of 42, training partitions, evaluation metrics and target definitions all come from E01. Each E02 model selects its own hyperparameters from the same candidates using pooled inner validation predictions.

### Valence and validation audit

- All 96 outer and 480 inner partitions passed the audit. The 1,152 prediction tables had complete participant-scene coverage, zero duplicate or missing keys, zero missing class codes and zero declared participant overlaps. Every original Medium Valence scene received its required binary predictions.
- The outer training rows used cross-fitted scores from stacks that excluded the outer held-out participant and their respective scored blocks. Each inner split used its own Valence training and validation prediction files. Inner training producers excluded the outer held-out participant, the inner validation block and the block receiving predictions. The audit verified the producer mappings and their recorded modality fit sets across the remaining blocks. The original export retains the earlier reload evidence for all 576 outer and inner stack files. Notebook 08 also reloads and rescores one representative stack per level. The provenance for the deeper training producers relies on their fit and scoring records.
- The corrected *Participant-Independent Prediction of Self-Reported Valence and Arousal in Virtual Reality Empathy Scenes Using EmteqPRO Sensor Data*, §3.2, confirms that lower questionnaire values indicate more pleasant Valence. Exported code 0 is the lower band (≤1, more pleasant) and code 1 the higher band (≥3, more unpleasant). The fixed upstream rule includes one rating of 9 in the higher band and excludes the 82 Medium ratings from binary fitting. E02 includes all 384 observations. The export's balanced accuracy was 70.20% on the 302 labelled scenes, compared with 70.54% in the prior saved notebook.
- Direct matching verified 30,720 held-out E02 predictions, 384 per configuration and four per person. Every pair shares the exact scene keys, original empathy scores, encoded targets and inner and outer target boundaries. The equal-width rounding audit found 29 scenes whose exact mean of 4/3 becomes 1.3. E01 and E02 use 1.3 and assign those scenes to Low. Using the exact mean would assign them to Medium. The scale-based cut points are operational research definitions.
- E01 artifact checks matched the saved fingerprints. E02 records the dataset, split, feature manifest, executable protocol and Valence hashes, and the paired E01 configuration fingerprint. Stage 3 dependencies matched E01, including Python 3.12.0, scikit-learn 1.8.0, XGBoost 3.2.0 and CatBoost 1.2.10.

### Matched results

All 80 E02 configurations completed successfully. Positive changes favour E02. The dummy columns report the number of sensor configurations that strictly exceeded the matching reference for that target.

Every selected configuration matched the best recorded inner score under the original first-candidate tie rule. E02 selected a different candidate from its matched baseline in 1,948 of the 7,680 outer model fits.

| Target | Primary metric | Improved / tied / degraded | Median improvement | Above dummy, E01 / E02 |
|---|---|---:|---:|---:|
| T01 · Regression | MAE | 6 / 0 / 10 | −0.0012 score points | 16 / 16 |
| T02-A · Midpoint | Balanced accuracy | 3 / 7 / 4 | 0.00 pp | 5 / 4 |
| T02-B · Training median | Balanced accuracy | 11 / 0 / 3 | +0.53 pp | 0 / 0 |
| T03-A · Equal-width nominal | Balanced accuracy | 6 / 0 / 8 | −0.08 pp | 14 / 14 |
| T03-C · Training-tertile nominal | Balanced accuracy | 6 / 0 / 8 | −0.55 pp | 7 / 3 |
| T04-A · Equal-width ordinal | Mean absolute rank error | 0 / 1 / 3 | −0.0078 rank categories | 4 / 4 |
| T04-C · Training-tertile ordinal | Mean absolute rank error | 0 / 0 / 4 | −0.0052 rank categories | 0 / 0 |

In the 48 primary regression and fixed-boundary comparisons, 15 improved, 8 tied and 25 degraded. Regression differences ranged from a 0.0052-point reduction to a 0.0028-point increase in MAE. No ordinal model reduced mean rank error. The largest ordinal degradation was 0.0521 rank categories. Two-category ordinal errors varied across pairs. The median change in nominal binary T02-B favoured E02, and the best E02 value of 65.51% remained below the 67.18% adaptive dummy. T03-A and T03-C each improved for four of seven extended-sensor algorithms and two of seven original-sensor algorithms. The direction of change depended on the algorithm and target.

The midpoint target's best Low recall remained 4%. All 14 T03-A pairs had identical Low recall, all ordinal configurations recovered zero Low scenes, and the T03-C Low recall gains occurred in four of the 14 pairs. Across all targets, 41 E02 fits and 46 matched E01 fits exceeded the dummy by their primary metric. The same-participant matched evaluation showed no consistent added value from binary predicted Valence. These correlated comparisons describe the model grid and provide no formal participant-level uncertainty estimate.

### Reproduction and next phases

The E02 smoke pass exercised 48 model and representation combinations and estimated 938 seconds serial for 102,720 fits. The full run used six workers, completed 7,680 outer folds and logged about 1,201 seconds summed across concurrent configuration fits. No fit warnings or failed configurations were recorded. The runner saves held-out predictions, configuration hashes, training metadata and fold checkpoints. No fitted candidate estimator export is necessary.

From the repository root in the E01 Python environment, run the E02 configuration with:

    python -m src.ml.experiment_runner --config configs/three_stage_experiments.yaml --smoke
    python -m src.ml.experiment_runner --config configs/three_stage_experiments.yaml --workers 6

The initial audit, paired tables and 26 PNG/PDF figure pairs are archived under Notebook 08’s valence_integration and initial_experiments output groups. The runner verifies the archived fingerprints. Keep participant-level artifacts in the ignored output paths.

Subsequent sensor-only phases belong in Notebook 07 and their matched Valence phases in Notebook 08. Notebook 09 is reserved for formal paired uncertainty and final comparisons.

## Phase 0 · Target integrity and output consolidation

The original three 0–4 affective items per scene, stored as stateEmpathyNa, stateEmpathyNb and stateEmpathyNc, were reconstructed for all 384 scene observations from 96 participants. The verified exact mean is the integer item sum divided by three. Rounding it to one decimal reproduced both the stored questionnaire average and the master dataset. The master dataset was preserved.

The sum boundary of 6 reproduces the T02-A labels for every participant and scene, with 100 Low and 284 High. All 20 relevant unbalanced E01 and E02 configurations remain valid matched references. The exact version would require refitting T01, T03-A and T04-A. T01 changes 247 numerical scores. The equal-width targets use sum boundaries 4 and 8 and change 29 labels from Low to Medium. Historical equal-width counts were 61 Low, 132 Medium and 191 High. The exact counts are 32 Low, 161 Medium and 191 High. Exact means change the value of some adaptive boundaries but preserve the labels in every frozen training and held-out partition. The original computations and findings remain available under the rounded target version.

The initial result files, figures, audits and execution metadata were reorganised into phase folders. The archive inventory verified the SHA-256 of 912 original files. Historical notebook source cells are available in each notebook’s initial experiment metadata. Notebook 07 contains E01, Notebook 08 contains E02 and Notebook 09 remains reserved for final results analysis.

## Phase 1 · Training-only class balancing

The T02-A phase tests whether balancing improves Low-empathy recognition and whether predicted Valence adds value under the same strategy. E01 and E02 each combine two feature sets, five models and two balancing strategies for 20 new configurations per arm. Each arm reuses 10 unbalanced configurations. Configuration IDs append class_weight or random_oversampling to the initial ID. All other training settings and frozen folds are shared. Each fit learns imputation and scaling on the original training rows before applying balancing to the estimator. Weights equal the training row count divided by twice the class count. Oversampling duplicates Low training rows with seed 42 until both training classes are equally frequent. All validation and outer test rows retain their original weights and frequencies.

| Architecture and strategy | Balanced accuracy improved | Median balanced accuracy change | Median Macro F1 change | Median Low / High recall change | Beat the dummy |
|---|---:|---:|---:|---:|---:|
| E01 weighting | 9/10 | +2.00 pp | +8.31 pp | +38.5 / −31.34 pp | 8/10 |
| E01 oversampling | 10/10 | +2.45 pp | +8.73 pp | +34.0 / −29.40 pp | 9/10 |
| E02 weighting | 9/10 | +1.70 pp | +7.57 pp | +35.5 / −30.11 pp | 8/10 |
| E02 oversampling | 8/10 | +2.87 pp | +9.48 pp | +34.5 / −28.70 pp | 8/10 |

Changes are paired against the corresponding unbalanced configurations. Every balanced fit improved Low recall and Macro F1, and every fit reduced High recall and overall accuracy. Balanced accuracy improved in 36 of 40 comparisons. The fixed midpoint dummy has 50% balanced accuracy. E01 and E02 beat it in 17 and 16 balanced configurations, respectively.

Adding predicted Valence changed balanced accuracy by a median −0.34 points with weighting (3 of 10 improved) and +0.43 with oversampling (7 of 10 improved). Median added-Valence changes in Low recall were −1.0 and 0.0 points, respectively. Median ROC AUC for the four balanced groups ranged from 51.56% to 53.92%. The paired gains are modest and vary by algorithm and sensor representation. The configurations share the same 96 participants. These results support better Low-class recognition under balancing at a cost to the High class and provide limited evidence of incremental Valence value.

Both smoke tests passed. The complete phase used 49,920 stage-3 pipeline fits with six workers per arm. All 40 configurations completed, with 15,360 verified held-out predictions and zero fit warnings. Saved per-fold metadata reports the training class counts and applied weights or oversampled counts. The class balancing output directories contain the complete performance and per-class tables, matched comparisons, and FS01 logistic confusion matrices and ROC curves selected before inspecting results.

The next experiment should isolate the T02-A decision threshold under matched conditions and select it from inner validation predictions. Compare the resulting Low/High recall trade-off with the default threshold on identical outer folds, with model grids and balancing fixed. This phase stops after balancing. The exact-target refits apply if the study returns to the affected regression and fixed three-class tasks.

## Final ML consolidation · Iteration 1 · R02 selection and freeze

The research team retrospectively nominated R02 Standardised Multimodal Fusion as the exploratory procedure for independent validation. The release uses the original 384 scenes from 96 participants, T02-A at 2.0, FS01 and FS02, the five saved inner blocks per outer fold and the same 42 candidates per arm as R02. The replay used the original score transformation, balancing, classifier, selection and threshold rules. Every held-out prediction and score reproduced byte for byte in both arms, and all grouped inner candidate scores, selections and thresholds matched the archive. The explicit full-training mode repeated the matched 96-fold replay and reproduced the development designs, deployment thresholds and probe inference.

| Arm | Balanced accuracy | Low recall | High recall | Macro F1 | Accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| R02 E01 | 55.89% | 47.00% | 64.79% | 54.35% | 60.16% | 0.572 |
| R02 E02 | 58.75% | 52.00% | 65.49% | 56.71% | 61.98% | 0.581 |

The matched E02 minus E01 balanced-accuracy difference was +2.85 pp (paired 95% CI −4.15 to +9.60). Relative to Iteration 3, R02 improved E01 by +0.70 pp (95% CI −4.02 to +5.41) and E02 by +0.88 pp (95% CI −4.22 to +5.99). The intervals use 5,000 participant draws and condition on the fixed predictions. The 60% target remains unmet. Superiority remains unestablished on this repeatedly analysed cohort.

The full-development refits used the mean pooled grouped inner balanced accuracy at each candidate and candidate cut over the 96 saved outer-training contexts. This preserves the original E02 partition-specific Valence roles during selection. Both arms independently selected M01 early fusion, an RBF SVM with `C=0.5` and `gamma=0.1`, balanced class weights (1.92 Low and 0.676056338 High), median imputation, scaling and the same 23 correlation-filtered FS01 sensor inputs. The selected margin percentile offset was −0.10. The final raw margin cuts were −0.280240913 for E01 and −0.225875059 for E02. Neither deployment uses modality-score standardisation. E02 receives the frozen binary Valence bit as the final classifier input, trains with each development scene's original outer-held-out Valence code, and calls the original frozen Valence inference model for new scenes.

The release identifier is `r02_standardised_v1`. The [final specification](outputs/07_ml_multimodal_fusion/final_r02/final_model_specification.md), [freeze manifest](outputs/07_ml_multimodal_fusion/final_r02/freeze_manifest.json) and complete feature inventories are under `outputs/07_ml_multimodal_fusion/final_r02/`. The two Joblib models, their exact feature manifests, preprocessing metadata, grouped selection grids and checksums are in `outputs/07_ml_multimodal_fusion/models/r02_standardised_v1/`. The [main notebook](notebooks/07_ml_multimodal_fusion.ipynb) executed all 11 code cells in a clean kernel. The local Iteration 3 notebook archive is byte-identical to the previous main notebook. Its deployment files are accessible at their original paths and via the `models/iteration_3/` archive view.

The full test suite passed 99 tests and skipped one optional Transformer test. Schema validation, reloaded inference, input ordering and the frozen E02 Valence dependency were verified. All 4,522 protected SHA-256 checks matched, including 2,319 frozen Valence files. Independent validation is required. Model interpretation and publication materials are deferred to the later consolidation iterations.

## Final ML consolidation · Iteration 2 · R02 interpretation and visualisation

This reporting phase used the frozen `r02_standardised_v1` release. The verified held-out estimates were 55.89% E01 and 58.75% E02 balanced accuracy. Matched E02 minus E01 was +2.85 pp (5,000 paired participant-bootstrap draws, 95% CI −4.15 to +9.60). The intervals condition on the saved predictions and exclude uncertainty from retrospective procedure nomination. The held-out evaluation used nested-selected pipelines. The two full-development inference exports are the separately selected 23-feature early-fusion RBF SVMs.

Interpretation reconstructed the 192 archived outer-fold Empathy winners with their original participant partitions, preprocessing, score transformations and operating points. All unperturbed decisions matched the saved predictions. The maximum native score difference was 1.11e-14. Each frozen outer-fold Valence model reproduced its four original held-out codes, covering all 384 scenes. The end-to-end modality perturbations used those exact outer Valence fits. Two complete interpretation runs produced identical pooled balanced-accuracy changes across 64 seeded participant-block permutations per input.

Permuting peak facial activation decreased balanced accuracy by 1.91 pp in E01 and 6.19 pp in E02 on average. E02's mean decrease for grouped facial activation was 6.75 pp with Valence held fixed and 6.76 pp when the frozen upstream Valence output was recomputed. E02 breathing decreased balanced accuracy by 3.80 pp directly and 4.13 pp end to end. Permuting the E02 Valence bit alone decreased balanced accuracy by 0.14 pp on average (central permutation range −1.05 to +1.40). Donor blocks preserve matching scene positions. Single-extremum assignments also preserve missingness and finite extrema order. FS02 midranges and ranges are regenerated from the perturbed raw extrema. Negative importance values are retained. These descriptive sensitivities can depend on predictor correlation and the feasible donor assignments.

E02 corrected 49 E01 errors and introduced 42. Both arms correctly classified 189 scenes and missed 104. E02 improved 30 participants, worsened 21 and left 45 unchanged. Sadness had the largest balanced-accuracy gain (+7.03 pp), while Anger decreased by 2.08 pp. Happiness contained seven Low scenes. Near the 2.0 midpoint, E02's High-class error rate was 44.1%, versus 29.8% farther away. The 58.75% point estimate remains exploratory and requires independent validation.

The [interpretation summary](outputs/07_ml_multimodal_fusion/final_r02/interpretation/summary.md), [figure inventory](outputs/07_ml_multimodal_fusion/final_r02/interpretation/figure_inventory.csv) and [numerical table inventory](outputs/07_ml_multimodal_fusion/final_r02/interpretation/table_inventory.csv) list ten new 300 DPI PNG/vector PDF pairs and the archived historical comparison. The new reporting directory is exposed at `final_r02/interpretation/` through a relative link to `interpretation_r02/`, adjacent to the frozen release. This keeps the original release inventory intact.

All 18 code cells of the [main notebook](notebooks/07_ml_multimodal_fusion.ipynb) completed in a clean kernel. Its reporting-only SHA-256 changed from `0996f78ba92d45f82bbc2d583e50f13cf89386036c901f29d2539cad8a76a91e` to `55b986de1e3d579a005a6600d0aa0304cb75a4bebcdff719e302103f1e049b10`. The notebook receipt records both hashes and the unchanged model release fingerprint. All 133 release and 4,522 protected SHA-256 checks matched. The test suite passed 102 tests and skipped one optional Transformer test.
