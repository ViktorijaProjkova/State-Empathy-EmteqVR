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

## Phase 2 · Decision threshold optimisation

This phase evaluates T02-A’s binary midpoint at the existing 100 Low and 284 High labels. The 30 configurations per arm span five model families, FS01/FS02 and all three archived training strategies. The dataset, 96 outer and 480 inner partitions, hyperparameter grids, selected candidates, training procedures and fold-specific Valence inputs are unchanged. The matched phase plan is configs/threshold_optimisation_experiments.yaml. The new code runs against repository base 0675927 and its fingerprint is stored in each threshold configuration.

Only the selected inner estimator was replayed in each grouped split. Default inner balanced accuracy reproduced the archived selection before threshold scoring. The optimised probability threshold comes from 0.25 to 0.85 in steps of 0.05. For RBF SVM, a candidate in the −0.40 to +0.40 grid shifts the percentile of the zero margin on the estimator’s original training data in steps of 0.10. Each fit translates the same offset to its own cut. This keeps the default zero margin as an explicit candidate and avoids pooling raw margins with different scales. All candidates use pooled inner validation decisions. A tie favours the default, then the closest grid value, then the lower value. The outer test predictions play no role in candidate selection.

The widest-to-narrowest inner 10th–90th percentile margin span had a median ratio of 1.35–1.56 across the six SVM groups. The maximum ratio was 2.48. The SVM default cut and within-fit percentile policy retain a common interpretation across folds. For ROC AUC, held-out SVM margins are reported as percentiles relative to their own training margins. This scale supports a relative ranking, with ties possible in the empirical percentiles. It does not provide calibrated probabilities. Historical raw-margin AUC was reproduced separately. Probability models retain their existing score outputs. The saved threshold metadata records the selected candidate, applied raw cut, candidate metrics, inner score fingerprints and participant split provenance for every outer fold.

| Architecture and training | Balanced accuracy improved | Median balanced accuracy change | Median Macro F1 change | Median Low / High recall change |
|---|---:|---:|---:|---:|
| E01 unbalanced | 4/10 | −0.28 pp | +6.54 pp | +28.0 / −24.30 pp |
| E01 weighting | 5/10 | +0.22 pp | +0.74 pp | −4.0 / +2.82 pp |
| E01 oversampling | 5/10 | +0.25 pp | −0.07 pp | +4.5 / −1.58 pp |
| E02 unbalanced | 6/10 | +1.71 pp | +7.51 pp | +28.0 / −24.30 pp |
| E02 weighting | 7/10 | +0.82 pp | +0.94 pp | −3.0 / +2.64 pp |
| E02 oversampling | 3/10 | −0.99 pp | −1.37 pp | 0.0 / −0.70 pp |

All changes above are paired against the native threshold for the same model. Overall, 30 improved, 29 degraded and one tied on balanced accuracy. The optimised cut beat the 50% balanced-accuracy dummy in 48 of 60 runs, compared with 38 of 60 at the default. Threshold optimisation without balancing recovered Low recall at a cost in High recall and accuracy. Compared with balancing at the default cut, the median paired differences for this unbalanced approach were −1 to −5 pp in Low recall, +3.17 to +5.11 pp in High recall, and −0.42 to −2.28 pp in balanced accuracy across arms and balancing strategies. This recovers part of the balancing trade-off. Combining balancing and threshold optimisation improved balanced accuracy in 31 of 40 comparisons with tuning alone. Compared with balancing alone, 20 of the 40 combined configurations improved, 19 degraded and one tied.

After matched optimisation, the median E02 minus E01 balanced-accuracy differences were +0.51 pp unbalanced, +0.01 pp weighted and +0.13 pp oversampled. Improvements in median Low recall were confined to the unbalanced group (+1.5 pp). The balanced groups had changes of −1.5 pp (weighted) and −3.0 pp (oversampled). The three median ROC AUC changes from adding Valence were −0.23, +0.07 and −0.34 pp respectively. Incremental benefit remains small and inconsistent. The decision threshold itself leaves ROC AUC unchanged on identical scores. The correlated configurations and 96 participants limit generalisation of small paired gains.

Both smoke checks and all 48 tests passed. The phase used 28,800 selected inner fits and 1,152 SVM outer replays for margin references. All 23,040 outer scores and native decisions were reused. All 60 configurations completed without fit warnings. Outputs are grouped under threshold_optimisation for the two notebooks and include pooled metrics, per-class precision and recall, selected thresholds, matched strategy comparisons, and fixed representative confusion matrices and ROC curves. Further threshold searching on the same cohort is unwarranted. An additional operating-point study would need a concrete use-case recall requirement and independent validation.

## Phase 3 · Feature filtering and selection

This exploratory phase asks whether redundant or uninformative sensors constrain discrimination for the binary T02-A target. It retains the 384 scenes, 96 participants, two sensor sets, five model families, and the original nested LOPO splits. Random oversampling and native decision rules are fixed in both arms. All 20 matched F0 references come from the completed oversampling runs. The existing RBF SVM F0 AUC comes from the archived default predictions with training-relative margin ranks. No threshold search was rerun.

F1 fits median imputation on each original training partition, removes constant and exactly duplicate post-imputation columns, and retains the first eligible sensor in manifest order when absolute Spearman correlation reaches 0.95. F1 retained 23 of 36 FS01 sensors and 29 of 72 FS02 sensors in every outer fold. F2 ranks the F1 survivors by training mutual information and tests 10 and 20 sensors alongside the original candidates in the five grouped inner splits. Inner pooled balanced accuracy determines the choice. The smaller count and then original candidate order break ties. The median selected size was 10 sensors in each arm and sensor representation. Retained sensors preserve manifest order.

The sensor masks and information ranks use the unresampled training rows only. The estimator pipeline applies the same training median imputation to the selected columns, followed by its original scaling and oversampling. E02 uses the same candidate sensor masks and appends the fold-specific binary Valence input after the selection mask. The upstream Valence feature representation is unchanged. RBF SVM uses its native decision rule, and its AUC uses held-out margins ranked relative to the original training margins, as in the F0 reference. The score percentile is a relative rank and does not calibrate probabilities.

| Arm and comparison | Median balanced accuracy change | Balanced accuracy improved | Median ROC AUC change | ROC AUC improved |
|---|---:|---:|---:|---:|
| E01 F1 vs F0 | −0.07 pp | 5/10 | +1.26 pp | 8/10 |
| E01 F2 vs F0 | +0.40 pp | 5/10 | +1.83 pp | 9/10 |
| E01 F2 vs F1 | +0.50 pp | 5/10 | +0.37 pp | 5/10 |
| E02 F1 vs F0 | −0.18 pp | 4/10 | +0.28 pp | 6/10 |
| E02 F2 vs F0 | +0.64 pp | 6/10 | +2.08 pp | 10/10 |
| E02 F2 vs F1 | +0.49 pp | 5/10 | +1.66 pp | 8/10 |

Redundancy filtering reduced sensor counts and improved ROC AUC in 14 of 20 matched configurations, with balanced accuracy improving in nine. F2 improved AUC in 19 of 20 configurations versus F0, and in 13 of 20 versus F1. Only 10 of the 20 F2 configurations improved balanced accuracy relative to F1. Median F2 AUC was 54.26% for E01 and 55.35% for E02. The gain is therefore clearer for ranking than for the default classification decisions. Across the 20 F2 versus F0 comparisons, Macro F1 improved in 10. The participant cohort and validation folds are shared across configurations.

Matched E02 minus E01 median ROC AUC was −0.34 pp for F0, −0.62 for F1 and −0.07 for F2. Relative to the same pair's F0 Valence gap, F1 changed the median Valence gain by −1.05 points in AUC and −0.38 points in balanced accuracy. F2 changed it by +0.04 and −0.50 points respectively. The selection procedures give little evidence of increased incremental Valence value. E01 and E02 may select different sensor counts or hyperparameters under the same search.

Both smoke tests passed. The 40 new configurations each have 384 unique held-out predictions with identical pairing and labels, for 15,360 predictions in total. There were 23,040 inner fits for F1 and 46,080 for F2, plus 3,840 outer refits. This doubles the F2 inner search budget relative to F1 equally in the two arms. No fits failed or recorded model warnings. All 51 unit tests passed. New outputs use the feature_selection phase directories and include per-class metrics, thresholds inherited from each estimator, fold-level retained sensor lists and selection frequencies. Frequency is descriptive and depends on which correlated features are retained first.

The next step is a paired participant-level uncertainty analysis of the F0–F2 ROC AUC differences, resampling the four scenes from each participant together. The current ranking gains justify checking their stability before expanding the sensor-model search. No further experimental phase was run.

## Feature selection · Participant-level performance stability

Notebook 09 evaluates the 60 archived T02-A prediction sets from the fixed oversampling and default-decision panel. It compares F1 against F0, F2 against F0, and F2 against F1 within E01 and E02, and E02 against E01 under each feature strategy. Pairing preserves model family, sensor representation, outer participant and original scene label throughout. All 90 configuration pairs have separate 95% percentile intervals for balanced accuracy, ROC AUC and Macro F1.

The analysis used 5,000 paired bootstrap draws with seed 42. Each draw samples 96 participants with replacement and retains all four scenes per sampled participant. The same multiplicities apply to every configuration and metric. All 5,000 draws contained both empathy classes. Each summary interval recomputes the median of the ten matched configuration differences inside every draw. It does not resample configurations. The underlying metric values reproduced the archived performance tables.

The median F2 versus F0 AUC improvements were +1.83 pp for E01 [−0.65, +4.62] and +2.08 pp for E02 [−0.76, +4.82]. Every summary interval for balanced accuracy, ROC AUC and Macro F1 included zero. For E02 minus E01 under F2, the AUC difference was −0.07 pp [−1.47, +1.35], and the balanced accuracy difference was −0.04 pp [−1.20, +1.32]. The typical gains from feature selection and predicted Valence remain uncertain under participant resampling.

These exploratory, pointwise intervals condition on the fixed held-out predictions. They omit variation from retraining the nested pipeline and provide no independent external validation. RBF SVM AUC uses training-relative margin percentiles because raw margins vary by fitted model. The fold-specific empirical references can create ties and change cross-fold ordering, and the percentiles carry no probability calibration.

The results do not support a broader sensor hyperparameter search at this point. The next experiment should be a matched diagnostic comparison that adds actual self-reported Valence using the same frozen splits and a pre-specified sensor configuration, with an explicit rule for Medium ratings that retains the full cohort. This would test whether observed affect adds information where predicted Valence has shown little stable improvement. No training or further experiment was performed.

## Actual Valence Reference · E05

E05 is an internal diagnostic that appends the original self-reported Valence score to F0 sensors. The panel matches ten completed oversampled configurations each from E01 and E02, covering both sensor sets and all five model families at their native decision rules. The comparison retains all 384 scenes, all 96 participants, the T02-A target and the saved LOPO partitions. E05 fitted the same downstream candidate grids and selection metric. No earlier configuration was refitted.

Questionnaire values matched the original Valence dataset exactly by participant and scene, with matching video and scene identifiers. The documented ordinal scale runs from 0 to 4, with lower values indicating greater pleasantness. All 82 scores of 2 were retained. No missing study values or duplicate keys were found. The copies of the original questionnaire and the frozen Valence dataset agree on one score of 9. It was kept as recorded, with its meaning and model influence unresolved. The original files were preserved. [Documented scale, §3.2](https://doi.org/10.70314/is.2026.skui.74)

Ten E05 configurations completed successfully with no recorded fit warnings and 3,840 verified held-out predictions. Their budgets matched the selected reference grid, with 11,520 candidate inner fits and 960 outer refits. A further 192 native SVM fit replays recovered training-margin percentile references for existing E05 outer scores. Classification decisions remained unchanged by this scoring step. The other models use their native probability scores. E01 and E02 used the saved prediction scores and percentile references for the matching default configurations.

| Contrast | Median balanced accuracy change [95% CI] | Median ROC AUC change [95% CI] | Median Macro F1 change [95% CI] |
|---|---:|---:|---:|
| E02 − E01 | +0.43 [−0.74, +1.13] | −0.34 [−1.13, +0.77] | +0.42 [−0.72, +1.12] |
| E05 − E01 | +2.12 [−0.15, +4.44] | +4.77 [+2.38, +6.92] | +2.01 [−0.24, +4.09] |
| E05 − E02 | +1.99 [−0.09, +4.26] | +3.75 [+2.10, +6.72] | +1.81 [−0.23, +3.82] |

Changes are in percentage points across ten model-family and sensor-set matches. All 5,000 participant bootstrap draws with seed 42 contained both classes. The median paired difference was recalculated inside each draw. E05 improved AUC in all ten comparisons with each reference, and the two corresponding AUC intervals excluded zero. Balanced accuracy and Macro F1 improved in seven of ten comparisons against each reference, and their summary intervals included zero. The stronger evidence concerns ranking on the held-out predictions. The intervals are exploratory and conditional on those fixed predictions. They omit nested-pipeline retraining variation and independent validation.

The observed ordinal response and the sensor-predicted binary class differ in measurement source and information retained. AUC gains with the observed response cannot be attributed exclusively to Valence prediction errors and do not imply a causal effect. Self-reported Valence requires questionnaire input and may share reporting or scene variation with the empathy label. This comparison supplies an empirical diagnostic reference rather than a performance ceiling.

The next experiment should compare observed ordinal Valence with participant-cross-fitted predicted ordinal Valence on a common documented scale while holding the downstream pipeline fixed. Specify the treatment of the out-of-scale response in advance and retain the intermediate rating. This phase ends with the diagnostic E05 comparison. Matched tables and five representative diagnostics are saved with Notebook 08, and bootstrap results are saved with Notebook 09.

## Final Optimisation · Iteration 1 · Joint Pipeline Optimisation

E01 and E02 independently selected the downstream T02-A pipeline on the same five saved inner participant folds within each of the 96 LOPO training sets. The target remained Low below 2.0 and High at or above 2.0. Each arm retained all 384 scenes, with 100 Low and 284 High. E02 appended the verified split- and role-specific binary Valence prediction after sensor selection. The upstream Valence artifacts and prediction fingerprints matched the frozen archive.

The seeded plan provides six stratified random configurations per family for seven families, or 42 candidates per outer fold and arm. Both representations and all three balancing strategies occur in every family. Every family evaluates all features, constant and duplicate filtering, Spearman correlation filtering, mutual information after correlation filtering at 12 and 24 sensors, and Extra Trees importance at 16 sensors. Filtering and balancing use only the relevant training rows. Each trial scores 11 decision rules on pooled inner holdouts, including the native rule. SVM cuts are offsets from the native zero margin’s percentile in each model’s original training scores. The outer evaluation uses the pipeline and cut selected within that fold. Pooled ROC AUC for the optimised pipelines uses empirical training-score percentiles for all families. The initial ROC AUC uses the archived logistic probability.

| Pipeline | Balanced accuracy | Macro F1 | Accuracy | ROC AUC | Low precision | Low recall | High precision | High recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial E01 | 49.65% | 42.34% | 73.44% | 0.468 | 0.00% | 0.00% | 73.82% | 99.30% |
| Optimised E01 | 56.73% | 56.73% | 66.67% | 0.574 | 36.00% | 36.00% | 77.46% | 77.46% |
| Initial E02 | 49.65% | 42.34% | 73.44% | 0.472 | 0.00% | 0.00% | 73.82% | 99.30% |
| Optimised E02 | 55.68% | 55.55% | 65.10% | 0.595 | 33.96% | 36.00% | 76.98% | 75.35% |

The initial rows are the fixed, matched FS01 logistic references used in the earlier diagnostics. Joint optimisation improved balanced accuracy by 7.08 percentage points for E01 and 6.03 points for E02. Both fell below the 60% goal. E02 minus E01 was −1.06 points in balanced accuracy (paired participant bootstrap 95% CI −5.69 to +3.32 points), +2.11 points in ROC AUC (−4.37 to +8.46), and −1.18 points in Macro F1 (−5.63 to +3.17). Both optimised pipelines correctly identified 36 Low scenes. E02 correctly identified six fewer High scenes. The pooled results provide no clear evidence of incremental benefit from predicted Valence.

The most frequent family was RBF SVM in 56 E01 and 51 E02 folds. FS01 was selected in 57 and 51 folds, correlation filtering in 57 and 50, and class weighting in 63 folds in each arm. A non-native decision threshold was selected in 77 and 80 folds. The most frequent complete candidate in both arms combined RBF SVM, FS01, correlation filtering and class weighting. It was selected in 47 E01 and 42 E02 folds. The saved tables provide the complete frequencies, all inner scores and each outer fold’s selected parameters and sensors.

The first production fold took 4.34 seconds for E01 and 5.01 seconds for E02, giving a serial estimate of about 15 minutes across both arms. The full runs each completed 20,160 inner fits and 96 outer refits using four workers per arm. The sum of observed fold durations was 537 seconds for E01 and 552 seconds for E02, with no fit warnings. The budget is sparse relative to the number of strategy combinations and cannot isolate the effects of individual components. The 5,000 paired bootstrap draws condition on the saved predictions and omit variability due to retraining and pipeline selection. Repeated experimentation on the same cohort makes these estimates exploratory pending independent validation.

For the next iteration, prespecify a narrower matched search around the class-weighted, correlation-filtered FS01 RBF SVM. Test whether limiting the search improves selection stability and retain the native threshold as an inner candidate. Evaluate any final procedure on an independent cohort when available. Iteration 1 ends here.

Reproduce the arm results from the repository root using the same Python environment and saved split manifest.

    python -B -m src.ml.joint_optimisation --experiment E01 --workers 4
    python -B -m src.ml.joint_optimisation --experiment E02 --workers 4

The plan is `configs/joint_optimisation_experiments.yaml`. Notebooks 07 and 08 store the corresponding arm outputs in their `joint_optimisation/` directories. Notebook 09 writes the four PNG and PDF figures, final performance table and paired intervals to `outputs/09_results_analysis/joint_optimisation/`.

## Final Optimisation · Iteration 2 · Valence-Aware Empathy Classification

The primary comparison reused T02-A with Low below 2.0 and High at or above 2.0, all 384 scenes, and the 96 saved outer and 480 grouped inner partitions. E02 used the same verified binary Valence predictions for each training or held-out role. The audit matched the saved Valence prediction and artifact fingerprints to Iteration 1.

Each arm evaluated 42 unique candidates per outer fold, comprising 32 RBF SVMs and 10 L2-regularised logistic regressions. Thirty-two candidates used FS01 and ten used FS02 in each arm. The sensor preparation fitted median imputation, redundancy filtering with Spearman cutoffs of 0.90, 0.95 or 0.98, and standardisation within each training partition. Mean-one class weights covered Low-to-High ratios from 1:1 to 4:1 and fold-local inverse-frequency weighting. Native and alternative operating points competed on grouped inner holdouts. SVM cuts used offsets from the percentile of the zero margin in the original training rows. Both iterations compute pooled ROC AUC from training-relative score percentiles.

The E02 budget included 13 standard concatenation candidates (A01), 13 interaction candidates (A02), and 16 conditioned RBF candidates (A03). A02 multiplies selected and scaled sensors by −1 for exported code 0 and +1 for code 1. A03 uses an RBF sensor kernel multiplied by a convex mixture of the all-ones and same-class kernels. Both factors are positive semidefinite, so their product is positive semidefinite. Eight predeclared matched pairs compare ρ = 0 with a positive ρ of 0.25, 0.50 or 0.75. For the eight corresponding E01 slots, a second sensor-only C and gamma combination keeps the total budget equal. The ρ = 0 fits exactly matched their sensor-only counterparts across all 768 grouped inner comparisons. The ablation uses these inner scores and requires no extra outer fits.

| Pipeline | Balanced accuracy | Low recall | High recall | Macro F1 | Accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Iteration 1 E01 | 56.73% | 36.00% | 77.46% | 56.73% | 66.67% | 0.574 |
| Iteration 1 E02 | 55.68% | 36.00% | 75.35% | 55.55% | 65.10% | 0.595 |
| Iteration 2 E01 | 52.30% | 37.00% | 67.61% | 51.78% | 59.64% | 0.560 |
| Iteration 2 E02 | 54.36% | 39.00% | 69.72% | 53.80% | 61.72% | 0.553 |

E02 exceeded its Iteration 2 sensor-only comparator by 2.06 balanced-accuracy percentage points (paired participant bootstrap 95% CI −1.73 to +5.81 points, 5,000 valid draws). Its balanced accuracy fell 1.32 points relative to Iteration 1. E01 fell 4.43 points. Both arms fell below the 60% goal. Iteration 2 E02 identified two more Low and six more High scenes than E01. The comparison estimates the effect of making the Valence-aware representations available to the selection procedure. E02 used Valence in 79 of 96 outer fits.

E02 selected A01 in 72 folds, A02 in two and A03 in 22. The A03 selections comprised 17 at ρ = 0, one at 0.25, one at 0.50 and three at 0.75. Its most frequent pipeline was an A01 FS01 RBF SVM with Spearman cutoff 0.95, 2:1 Low-to-High weights, C = 0.35 and gamma = 0.22 (40 folds). Two E01 pipelines tied at 29 folds each. Both used RBF SVMs. One used FS02, cutoff 0.98, inverse-frequency weights, C = 0.20 and gamma = 0.10. The other used the same sensor settings as the leading A01 pipeline. Decision thresholds were selected separately inside each outer training partition and stored with the realised class weights and selected sensors.

Each arm completed 20,160 inner fits and 96 outer refits, with no fit warnings. The 42-candidate budget samples a limited subset of the available combinations. The paired interval conditions on fixed held-out predictions and omits variation from refitting and reselecting pipelines. Repeated optimisation on the same cohort makes both iterations exploratory. A confirmatory performance claim requires independent validation. Iteration 2 ends here.

Use the Python environment from Iteration 1 and run from the repository root.

    python -B -m src.ml.valence_aware_optimisation --experiment E01 --workers 4
    python -B -m src.ml.valence_aware_optimisation --experiment E02 --workers 4

The plan is `configs/valence_aware_optimisation_experiments.yaml`. Notebooks 07 and 08 retain the arm-specific fit records and predictions. Notebook 09 saves the performance table, paired interval, inner kernel ablation and four PNG and PDF figure pairs under `outputs/09_results_analysis/valence_aware_optimisation/`.

## Final Optimisation · Iteration 3 · Advanced Multimodal Fusion

Both arms retained T02-A at the 2.0 theoretical midpoint and all 384 scenes from 96 participants. The original outer and inner participant assignments and the sensor feature manifest were verified. E02 used the archived fold-specific binary Valence prediction in every final classifier. The Valence prediction and artifact fingerprints matched the earlier phases.

Each arm independently chose among 42 inner-validation candidates. M01 covered the 12 Iteration 1 RBF SVM and logistic regression candidates using their verified grouped inner threshold scores. The final selected fit was retrained within the corresponding outer training partition. M02 and M03 each used five prespecified modality profiles crossed with three fusion classifiers. The base profiles covered logistic regression, RBF SVM and Extra Trees. The fusion classifiers used regularised logistic regression or RBF SVM, with training-only class weighting or random oversampling and native or grouped-inner-selected decision thresholds. The five manifest groups were facial activation, EMG activation, facial expression, breathing and HRV. Their FS01 feature counts were 2, 8, 10, 4 and 12, respectively. FS02 doubled each count. A fully constant training modality retains one input so the original scenes still receive a finite score.

M02 uses five Empathy scores. M03 adds sensor features after redundancy or correlation filtering. The base scores are interpolated midrank percentiles relative to each producer's original training scores. For inner meta-training, the base producer excludes both the enclosing inner validation block and the block receiving scores. Each of the ten pair-omission producers scores both omitted groups for the respective inner roles. Single-block producers score inner validation and supply the outer meta-training columns. The selected outer fusion profiles score the outer holdout using base estimators fitted to all outer training participants. Base preprocessing, fitting and balancing respect the same exclusions. Both arms share the modality score matrices. The provenance file records each producer's participant assignments and the score hashes for every profile and role.

| Pipeline | Balanced accuracy | Low recall | High recall | Macro F1 | Accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Initial E01 | 49.65% | 0.00% | 99.30% | 42.34% | 73.44% | 0.468 |
| Initial E02 | 49.65% | 0.00% | 99.30% | 42.34% | 73.44% | 0.472 |
| Iteration 1 E01 | 56.73% | 36.00% | 77.46% | 56.73% | 66.67% | 0.574 |
| Iteration 1 E02 | 55.68% | 36.00% | 75.35% | 55.55% | 65.10% | 0.595 |
| Iteration 2 E01 | 52.30% | 37.00% | 67.61% | 51.78% | 59.64% | 0.560 |
| Iteration 2 E02 | 54.36% | 39.00% | 69.72% | 53.80% | 61.72% | 0.553 |
| Iteration 3 E01 | 55.19% | 47.00% | 63.38% | 53.54% | 59.11% | 0.585 |
| Iteration 3 E02 | 57.87% | 52.00% | 63.73% | 55.67% | 60.68% | 0.587 |

The primary E02 minus E01 difference was +2.68 balanced-accuracy percentage points (paired participant bootstrap 95% CI −3.71 to +8.73, 5,000 valid draws). E01 changed by −1.54 points from Iteration 1 and +2.89 from Iteration 2. E02 changed by +2.19 and +3.51 points. The strongest historical E01 was the Iteration 1 estimate of 56.73%. The new E02 was 1.13 points above that descriptive reference and 2.13 points below the 60% goal. E01 was 4.81 points below the goal. E02 correctly classified five more Low scenes and one more High scene than its matched E01 comparator. The count matrices, with rows and columns ordered Low then High, were [[47, 53], [104, 180]] for E01 and [[52, 48], [103, 181]] for E02.

M02 was selected in 63 E01 folds and 56 E02 folds. M01 accounted for 28 and 33 folds, and M03 for five and seven. The most frequent single configuration in both arms was the early-fusion FS01 RBF SVM with correlation filtering and class weighting (C = 0.5, gamma = 0.1). It was selected in 23 E01 folds and 27 E02 folds. These frequencies describe the selection procedure. The primary results pool all selected architectures.

The run shared 36,000 inner and 500 outer base estimator fits between arms. Each arm executed 14,400 new inner fusion-classifier fits, reused summaries from 5,760 earlier inner fits, and performed 96 outer refits. Summed matched-fold duration was 428 seconds using six workers, with no base or final-classifier fit warnings. The compact profiles limit the tested combinations. The paired interval resamples fixed held-out decisions and omits pipeline refitting and reselection. Repeated optimisation on this cohort remains exploratory and requires independent validation for confirmation. Iteration 3 ends the substantial optimisation work.

Use the existing experiment environment and run from the repository root.

    python -B -m src.ml.multimodal_fusion_optimisation --workers 6

The plan is `configs/multimodal_fusion_optimisation_experiments.yaml`. Each notebook saves its new outputs under `multimodal_fusion_optimisation/`, with shared stacking provenance in Notebook 07 and the four figure pairs, consolidated table and paired interval in Notebook 09.

## Final Optimisation · Iteration 4 · Score-Level Ensemble and Final Evaluation

The final matched procedure retained T02-A at 2.0, all 384 scenes from 96 participants, and the saved nested LOPO participant assignments. Every E02 final classifier received the same verified fold- and role-specific binary Valence feature. The global and modality-specific Empathy estimators used sensor inputs throughout. The Valence artifacts and prediction checksums matched the frozen archive.

Both arms independently evaluated 41 candidates per outer fold. The fallback panel reused the grouped inner threshold summaries for six early-fusion RBF SVMs (M01) and 15 modality-only stacks (M02). The 20 new M04 candidates crossed the five fixed Iteration 3 modality profiles with four regularised fusion models. M04 combined one global RBF SVM Empathy score and five modality-specific Empathy scores. The global SVM used training-only correlation filtering and class weighting, C = 0.5, and gamma of 0.10 for FS01 or 0.05 for FS02. Logistic regression and RBF SVM fusion candidates compared regularisation and weighting settings. The final scaling was fitted within each fusion training partition. The M04 input contained only the six Empathy scores and, for E02, the frozen binary Valence feature.

The six scores were generated by the same participant-disjoint base producers across arms. Each scored inner meta-training block excluded its own labels and the enclosing validation block from its base fit. Single-block producers supplied inner validation and outer meta-training scores. The outer test scores came from producers fitted on the full outer training partition. The original fit rows supplied each producer's score percentile reference. Reconstructed modality-score hashes matched the corresponding Iteration 3 records. Only grouped inner balanced accuracy selected the architecture, fusion classifier and decision threshold, with native thresholds included. The selected pipeline was then refitted in that outer fold.

| Pipeline | Balanced accuracy | Low recall | High recall | Macro F1 | Accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Initial E01 | 49.65% | 0.00% | 99.30% | 42.34% | 73.44% | 0.468 |
| Initial E02 | 49.65% | 0.00% | 99.30% | 42.34% | 73.44% | 0.472 |
| Iteration 1 E01 | 56.73% | 36.00% | 77.46% | 56.73% | 66.67% | 0.574 |
| Iteration 1 E02 | 55.68% | 36.00% | 75.35% | 55.55% | 65.10% | 0.595 |
| Iteration 2 E01 | 52.30% | 37.00% | 67.61% | 51.78% | 59.64% | 0.560 |
| Iteration 2 E02 | 54.36% | 39.00% | 69.72% | 53.80% | 61.72% | 0.553 |
| Iteration 3 E01 | 55.19% | 47.00% | 63.38% | 53.54% | 59.11% | 0.585 |
| Iteration 3 E02 | 57.87% | 52.00% | 63.73% | 55.67% | 60.68% | 0.587 |
| Iteration 4 E01 | 51.84% | 41.00% | 62.68% | 50.76% | 57.03% | 0.560 |
| Iteration 4 E02 | 55.84% | 49.00% | 62.68% | 53.91% | 59.11% | 0.586 |

The final matched E02 minus E01 difference was +4.00 balanced-accuracy percentage points (paired participant bootstrap 95% CI −2.35 to +10.39, 5,000 valid draws). E02 correctly classified eight more Low scenes. Both arms correctly classified 178 High scenes. In Low, High row and column order, the count matrices were [[41, 59], [106, 178]] for E01 and [[49, 51], [106, 178]] for E02. E01 and E02 fell by 3.35 and 2.03 points relative to Iteration 3 and finished 8.16 and 4.16 points below 60%. E02 was 0.89 points below the strongest historical E01 result of 56.73%. The older estimates describe procedures explored on this cohort. The Iteration 4 estimates describe the final nested-selected procedure, and the paired interval spans a loss and a gain from adding predicted Valence.

M04 was the most frequently selected architecture in both arms, in 49 E01 and 40 E02 folds. M02 was selected in 32 and 33 folds and M01 in 15 and 23. The most frequent single configuration was M01 with FS01, correlation filtering and class weighting (C = 0.5 and gamma = 0.10). It was selected in 13 E01 and 18 E02 folds. Aggregate estimates pool held-out predictions from all selected architectures.

The matched run shared 38,880 inner and 593 outer sensor-derived base estimator fits. Each arm executed 9,600 new inner fusion fits, reused summaries from 10,080 earlier inner fits, and completed 96 outer refits. Summed matched-fold duration was 386 seconds using six workers. There were no base or final-classifier fit warnings. The compact set of fixed base profiles and fusion settings bounds the search. The bootstrap resamples participants with their four scenes intact and conditions on fixed predictions. It omits refitting and reselection variability. Repeated optimisation on the same cohort makes the results exploratory and requires independent validation for a confirmatory claim. This completes optimisation and final evaluation.

From the repository root in the existing experiment environment, run the matched phase with:

    python -B -m src.ml.final_ensemble_optimisation --workers 6

The plan is `configs/final_ensemble_optimisation_experiments.yaml`. The `final_ensemble_optimisation/` phase directories contain the arm-specific held-out predictions, selected configurations and score provenance. Notebook 09 contains the consolidated performance table, selected-architecture frequencies and five PNG and PDF figure pairs.

## Transformer and Tabular Foundation Models

The comparison retains T02-A at 2.0, all 384 scenes from 96 participants, the saved nested LOPO folds, and both sensor representations. Every E02 model receives the verified fold- and role-specific binary Valence input. The labelled contexts and base estimators use only the permitted training participants. The primary estimator selects among the prespecified candidates by pooled grouped inner balanced accuracy. A separate exploratory estimate within each family uses the same inner selection rule and matched holdouts.

### Environment and sources

The evaluation ran locally on the Apple M5 CPU with 16 GB memory, Python 3.12.0, PyTorch 2.9.1 and scikit-learn 1.8.0. CUDA was unavailable and the installed MPS backend was built but unavailable in this session. TFM03 uses PyTorch multi-head attention, modality-specific projections, modality embeddings and mean pooling. TFM04 uses the authors’ `rtdl-revisiting-models==0.0.2` implementation under Apache 2.0. The modality attention candidates contain 1,002 and 3,602 parameters for E01 and 1,026 and 3,650 for E02. FT-Transformer contains 1,346 for E01 and 1,370 for E02. [PyTorch 2.9.1 licence](https://github.com/pytorch/pytorch/blob/v2.9.1/LICENSE) · [Official FT-Transformer package](https://github.com/yandex-research/rtdl-revisiting-models/tree/main/package) · [RTDL licence](https://github.com/yandex-research/rtdl-revisiting-models/blob/main/LICENSE)

Built with PriorLabs-TabPFN. The pinned local runner is `tabpfn==8.1.0`, using one `Prior-Labs/TabPFN-v2-clf` pretrained estimator. The checkpoint is `tabpfn-v2-classifier-v2_default.ckpt` at revision `a7e9a4696dd0efbd0e64a705645e0d137ca2de72`, SHA-256 `cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49`. The checkpoint follows the Prior Labs 1.1 licence, which adds attribution conditions to the Apache-based terms. Local fit and prediction ran with offline Hugging Face access and telemetry disabled. The paper describes synthetic tabular pretraining and states that the data generation code is unavailable. The pretraining corpus therefore cannot be independently audited from the released weight file. [Pinned model checkpoint](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/a7e9a4696dd0efbd0e64a705645e0d137ca2de72/tabpfn-v2-classifier-v2_default.ckpt) · [Prior Labs licence](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt) · [TabPFN v2 paper](https://doi.org/10.1038/s41586-024-08328-6) · [TabPFN package release](https://pypi.org/project/tabpfn/8.1.0/)

### Predefined candidate panel and validation

The bounded panel comprises two direct TabPFN candidates, two stacked TabPFN candidates, two modality attention candidates and one FT-Transformer candidate per arm. Direct TabPFN compares FS01 with all features against FS02 with training-only constant and duplicate filtering and random oversampling of the Low training class. Stacked TabPFN uses five strictly cross-fitted modality Empathy scores from the two fixed RBF profiles B03 and B04, with native context or training-only oversampling. The same score matrices are shared across arms. Each TabPFN model uses native preprocessing, a cached fit context and a fixed checkpoint with no fine-tuning. The fingerprint feature is disabled. The grouped smoke test compared singleton, reordered and batched queries for each TabPFN candidate and arm. The largest probability difference was 0.00000137, below the configured tolerance of 0.00002. The published v2 attention design lets each test row read the training context independently. The observed numerical agreement supports batched inference for the tested contexts. [TabPFN v2 methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)

The neural fit first selects an epoch using the first intact saved participant block within its current training partition. Imputation, scaling and weighting for epoch selection use the remaining training rows. The selected epoch count is then used to refit from scratch on the complete training partition before validation or test scoring. The budget is 12 epochs with patience four. The modality attention candidates compare FS01 with weighted cross-entropy against an unweighted FS02 variant. FT-Transformer is a secondary FS01 candidate using weighted loss. Both arms use identical optimisers, epoch budgets and probability threshold grids. Pooled ROC scores within this phase are native High-class probabilities. Historical ROC values retain their archived score definitions.

The grouped smoke test passed for all four families. Single-worker measurements projected about 23 minutes of fit time across six workers before accounting for contention, with the direct TabPFN contexts dominating CPU cost.

### Results and decision

| Comparison | E01 balanced accuracy | E02 balanced accuracy | E02 minus E01 |
|---|---:|---:|---:|
| Initial FS01 logistic reference | 49.65% | 49.65% | 0.00 pp |
| Iteration 1 · Joint pipeline | 56.73% | 55.68% | −1.06 pp |
| Iteration 2 · Valence-aware | 52.30% | 54.36% | +2.06 pp |
| Iteration 3 · Multimodal fusion | 55.19% | 57.87% | +2.68 pp |
| Iteration 4 · Score ensemble | 51.84% | 55.84% | +4.00 pp |
| Transformer phase · Primary nested-selected | 53.58% | 52.03% | −1.55 pp |
| TFM01 · Direct TabPFN, secondary | 49.25% | 47.93% | −1.32 pp |
| TFM02 · Stacked TabPFN, secondary | 55.00% | 50.77% | −4.23 pp |
| TFM03 · Modality attention, secondary | 50.91% | 54.83% | +3.92 pp |
| TFM04 · FT-Transformer, secondary | 52.34% | 49.18% | −3.15 pp |

Primary E02 minus E01 was −1.55 balanced-accuracy percentage points (paired participant bootstrap 95% CI −8.06 to +4.91, 5,000 valid draws). The E01 and E02 estimates were 6.42 and 7.97 points short of 60%. Relative to the strongest historical E01 result of 56.73%, the two primary estimates changed by −3.15 and −4.70 points, respectively. Relative to the strongest historical E02 result of 57.87%, they changed by −4.29 and −5.84 points. All eight family-specific estimates also fell below 60%.

The primary results for E01 and E02 had Low recall of 48.00% and 53.00%, High recall of 59.15% and 51.06%, Macro F1 of 51.52% and 48.61%, accuracy of 56.25% and 51.56%, and ROC AUC of 0.472 and 0.496. The count matrices, with both axes ordered Low then High, were [[48, 52], [116, 168]] for E01 and [[53, 47], [139, 145]] for E02. Adding predicted Valence recovered five additional Low scenes and lost 23 correctly classified High scenes under the primary selection procedure.

The primary selections were TFM01 in 7 E01 and 8 E02 folds, TFM02 in 32 and 30, TFM03 in 56 and 57, and TFM04 in one each. The most frequent individual pipeline in both arms was the small FS01 modality attention Transformer with class-weighted cross-entropy. It was selected in 43 E01 folds and 57 E02 folds. Among secondary comparisons, only TFM03 showed a positive matched change. With Valence it recovered 66.00% of Low scenes and 43.66% of High scenes, yielding 54.83% balanced accuracy. These exploratory results provide insufficient evidence to justify another search on this cohort. The strongest historical procedures remain useful references for independent validation.

All ten evaluations covered the same 384 unique held-out scenes. Per arm, the run performed 3,360 inner candidate evaluations and 384 family-specific outer fits. The primary pool reuses the corresponding family fit chosen by inner scores. With six workers, the run took approximately 36 minutes wall time. Direct TabPFN dominated compute, and the library issued its expected CPU warning for contexts above 200 rows. The candidate panel and epoch budgets were intentionally compact. The interval resamples participants with their four scenes intact and conditions on fixed predictions. Repeated model development on this cohort leaves the estimates exploratory and requires independent validation for a confirmatory claim.

The package and checkpoint pins are in `configs/transformer_foundation_optimisation_experiments.yaml`. The runner checks the checkpoint in `outputs/07_baseline_models/transformer_foundation_optimisation/models/`. With the pinned environment and checkpoint in place, a fresh output tree can run the grouped smoke check followed by the full nested evaluation.

    python -B -m src.ml.transformer_foundation_optimisation --smoke --workers 6
    python -B -m src.ml.transformer_foundation_optimisation --workers 6

The completed phase uses its saved smoke record for cached notebook execution. Notebook 09 contains the consolidated results, family comparison, two confusion matrices and ROC curves. The arm directories retain all family-specific and primary predictions, per-fold decisions and epoch histories. The phase directories contain the figure CSVs, bootstrap interval, model frequencies and parameter counts.

## Focused Optimisation · Selective Multimodal Stacking

The matched comparison retained all 384 scenes from 96 participants, the 96 outer and 480 inner partitions, and the T02-A midpoint label (100 Low, 284 High). E02 appended the verified role-specific binary Valence prediction to every fusion fit. Both arms shared the sensor score matrices. The Valence artifact and prediction fingerprints matched Iteration 3.

Each of the five modalities selected its own base estimator from six weighted or unweighted logistic, RBF SVM and shallow Extra Trees configurations using the frozen FS01 and FS02 feature definitions. Each producer selected by pooled native balanced accuracy on the saved participant blocks inside its training set. A producer supplying inner meta-training scores excluded both the receiving block and the enclosing validation block before preprocessing, estimator selection and refitting. Classification meta-features were empirical midranks relative to the producer's training scores. The fixed FS01 Ridge estimators used the exact questionnaire item means after all 384 reconstructions and midpoint labels matched the earlier integrity audit. They supplied cross-fitted continuous Empathy predictions from sensors. Ridge-only and combined score sets competed on downstream binary balanced accuracy.

The fixed panel gave each arm 26 fusion pipelines per fold. These covered all five modalities, five leave-one-modality-out subsets, two reduced subsets, stronger L2 or elastic-net logistic regularisation, two all-modality RBF SVMs and four Ridge-informed pipelines. Grouped inner balanced accuracy selected the fusion setting and threshold independently for each arm. The threshold grid was evaluated on scores from the same inner fits. This entailed 12,480 inner fusion fits and 96 outer refits per arm, with 154 threshold options across the 26 pipelines per fold. The two arms shared 72,220 classification and 7,335 Ridge base fits, including producer-local base selection. Of these, 60,000 classification and 7,200 Ridge fits supplied the inner score banks. The remainder supported selected outer pipelines. The maximum shared budget was 755 classification and 80 Ridge fits per fold. The run performed 104,707 total estimator fits with no fit warnings. Pooled ROC AUC uses each held-out score's percentile relative to the corresponding outer training scores.

| Metric | E01 | E02 | E02 − E01 (pp) | Paired 95% CI (pp) |
|---|---:|---:|---:|---:|
| Balanced accuracy | 49.80% | 47.51% | −2.29 | [−6.97, +2.08] |
| Low recall | 51.00% | 51.00% | 0.00 | [−8.33, +8.04] |
| High recall | 48.59% | 44.01% | −4.58 | [−11.84, +2.15] |
| Macro F1 | 46.47% | 43.74% | −2.73 | [−7.17, +1.48] |
| Accuracy | 49.22% | 45.83% | −3.39 | [−8.59, +1.56] |
| ROC AUC | 0.550 | 0.540 | −1.06 | [−3.99, +1.84] |

The confusion matrices were `[[51, 49], [146, 138]]` for E01 and `[[51, 49], [159, 125]]` for E02, with rows and columns ordered Low then High. Neither arm met 60%. E01 fell 6.94 points below the strongest historical E01 result. E02 fell 10.36 points below the 57.87% Iteration 3 result. The 5,000 paired participant-bootstrap draws condition on the saved predictions and omit refitting and reselection variability.

| Historical procedure | E01 balanced accuracy | E02 balanced accuracy | E02 − E01 (pp) |
|---|---:|---:|---:|
| Initial FS01 logistic | 49.65% | 49.65% | 0.00 |
| Iteration 1 · Joint pipeline | 56.73% | 55.68% | −1.06 |
| Iteration 2 · Valence-aware | 52.30% | 54.36% | +2.06 |
| Iteration 3 · Multimodal fusion | 55.19% | 57.87% | +2.68 |
| Iteration 4 · Score ensemble | 51.84% | 55.84% | +4.00 |
| Transformer phase · Primary nested-selected | 53.58% | 52.03% | −1.55 |
| Selective multimodal stacking | 49.80% | 47.51% | −2.29 |

Among classification-score subsets, all five modalities accounted for 22 E01 and 21 E02 selections. Omitting HRV accounted for 18 and 15, and the facial subset for 15 and 16. The remaining classification subsets accounted for 20 and 22. The all-modality combined Ridge and classification stack was selected in 17 and 20 folds, with Ridge alone selected in four and two. Class-weighted logistic fusion with C = 0.08 dominated the subset selections and was the most frequent combined-score pipeline. Logistic fusion was selected in 85 E01 and 84 E02 folds, and RBF SVM in 11 and 12. Among outer classifiers that used each modality, the most frequent binary base configuration in both arms was class-weighted FS01 RBF SVM for facial activation, FS02 Extra Trees for breathing and FS01 Extra Trees for facial expression. EMG favoured FS02 Extra Trees in E01 and FS01 RBF SVM in E02. HRV favoured FS02 Extra Trees in E01 and FS01 Extra Trees in E02. Notebook 09 retains the disaggregated counts, complete historical comparison including secondary Transformer estimates, and the paired intervals.

End optimisation on this cohort and carry forward the existing Iteration 3 matched evaluation procedure. It provides a direct test of Valence under equivalent search opportunities and retains the verified participant-disjoint architecture. The new procedure did not establish a gain from selective stacking or justify expanding the Ridge search. All performance estimates remain exploratory and require independent validation.

Run the matched experiment from the repository root using the same environment as the historical phases.

    python -B -m src.ml.selective_multimodal_optimisation --workers 6

The plan is `configs/selective_multimodal_optimisation_experiments.yaml`. Notebooks 07 and 08 retain arm-level prediction and fitting records under `selective_multimodal_optimisation/`. Notebook 09 saves the cross-phase comparison, confusion counts, paired intervals and selection summaries in its phase directory.

Verification used Python 3.12.0, scikit-learn 1.8.0 and seed 42. All 80 tests passed in the replay workspace, and all three notebooks executed from clean CPU kernels. The replay used the byte-identical questionnaire copy under the filename recorded by the historical E05 audit. The 2,319 files in the Valence export and 1,933 pre-existing output files matched their pre-run SHA-256 checksums.

## Repository consolidation and nomination

The nominated procedure is the complete Iteration 3 search. The main notebook covers the T02-A target, the frozen two-stage Valence input, the three Stage 3 candidate families and the original 42-candidate matched panel. Eight historical notebooks group E01 and E02 by research question. The pre-consolidation 07, 08 and 09 notebook files are recoverable byte for byte at Git commit `e89493c`. Notebooks 01–06 were preserved.

The byte-identical Iteration 3 arms and comparison are in `outputs/07_ml_multimodal_fusion/evaluation/`. Other ML artifacts moved by phase into `outputs/experiments/`. The recorded split manifest is in the main validation directory. The canonical layout is also reachable through relative compatibility links, so existing artifact fingerprints and early-fusion cache references retain their original paths. The pre-migration inventory in the main validation directory records the Git state, artifact checksums and the sizes and availability flags of large recordings. Large raw recordings were inventoried through file metadata; the prepared input tables, frozen Valence export and historical output files were checked byte for byte.

A fresh Iteration 3 fit pass recomputed the authorised fold fits using the fingerprint-verified Iteration 1 M01 inner-score cache. It reproduced all 384 predictions and scores per arm, the 96 selected pipelines and thresholds per arm, and the inner trial scores. The balanced accuracies were 55.19% for E01 and 57.87% for E02. E02 minus E01 was +2.68 percentage points (paired participant 95% CI −3.71 to +8.73). The confusion matrices were `[[47, 53], [104, 180]]` and `[[52, 48], [103, 181]]`, with Low and High in that order on both axes. The main evaluation tables include per-class precision, recall and F1, and paired intervals for the displayed metrics. These repeated-cohort results remain exploratory.

The deployment rule averaged each candidate–cut pair's balanced accuracy across the 96 archived outer-training inner-validation grids. It applied the Iteration 3 threshold and candidate tie-breaks. The held-out results remained separate from that decision. Both E01 and E02 selected M01, class-weighted RBF SVM, FS01, Spearman correlation filtering, C = 0.5, gamma = 0.1 and an SVM training-percentile offset of −0.10. The refits used 23 sensor columns in each arm. E02 used frozen leave-one-participant-out binary Valence values during its Empathy refit and loads the original frozen full-data Valence model at inference. The classifiers, training transformations, schemas, thresholds and provenance are in `outputs/07_ml_multimodal_fusion/models/`. Reloading reproduced the inference probe in batch and one scene at a time. These probes validate model serialization and do not estimate performance.

### Additional recording availability

The published protocol planned three distinct elements before the emotional scenes. Participants would rest quietly for two minutes during baseline calibration, perform voluntary facial expressions for subject-specific EMG normalisation, then watch a separate two-minute forest video intended to elicit a relaxed state. Hardware fit and device calibration are technical procedures. The voluntary-expression segment is a normalisation reference, and quiet rest or the forest segment could provide a physiological baseline if a reliable recording interval can be identified. [Published study protocol](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0307385)

| Local evidence | Coverage and interpretation |
|---|---|
| Study recording catalogue | 1,007 recording CSVs in 106 directories. All five derived sensor stream categories have matching folder entries for all 96 cohort participants. All five are currently readable locally for 50 participants. File presence alone leaves scene and baseline synchronization to verify. |
| Explicit calibration files | Six cohort participants have named files, four with local contents and two represented by cloud placeholders. The four inspected files span 166.49–178.74 seconds with timestamped facial EMG, PPG and heart-rate fields, as well as fit, contact, proximity, IMU and pressure fields. |
| Explicit paired experience files | Six entries, five local. The four readable calibration/experience pairs have overlapping timestamp ranges. The experience exports start 1.90–2.71 seconds before the corresponding calibration exports on their recorded time axes. The calendar date in all four calibration filenames is one day ahead of the first raw UTC timestamp date. Establish the clock and event mapping before assigning a neutral interval. |
| Timeline notes | Minute-level calibration and first-video starts are present for all 96 participants. The difference is three to six recorded minutes. The accessible calibration exports do not expose identifiable neutral-rest, forest or voluntary-expression boundaries in the inspected recording metadata. The notes alone cannot isolate those intervals. |
| Other raw and derived streams | Raw-session candidate filenames exist for 67 participants, 54 local. Inspected examples identify the Emteq raw CSV export format. The derived catalogue also includes head motion for 68 participants and PPG quality and motion fields in breathing and HRV exports. The repository audit did not identify separate wristband EDA or temperature recordings or validated participant baseline feature files. |
| Existing calibration-related features | Scene inputs already include weighted facial EMG activation. The published protocol describes subject-specific calibration normalisation. The existing scene features do not provide separate confirmed physiological baseline summaries. |

The aggregate file and timestamp evidence is reproducible with `python -m src.ml.recording_audit --output outputs/07_ml_multimodal_fusion/validation/recording_availability.json`. The probe accesses file headers and timestamp boundaries, and checks calibration comments for event terms. It does not extract candidate model features. Placeholder entries were counted by name and excluded from content claims.

### Bounded follow-up proposal

First recover recording and stimulus markers, confirm the time basis against the session logs, and align one documented quiet-rest or forest interval per participant. Treat technical calibration and voluntary-expression normalisation as separate streams. Confirm that an equivalent pre-scene recording could be collected for unseen participants. The six named files alone are too sparse and ambiguous to support a cohort-wide personalisation claim.

If validated physiological baseline coverage improves, compare the same sensor-only and Valence-enhanced pipeline with original inputs, baseline-relative inputs, and original inputs plus a small set of relative features or baseline descriptors. Keep the frozen Valence bit and group assignments. Use only calibration acquired before the target scene from a held-out participant. Fit imputation, population scaling and candidate selection inside the participant training partitions. Keep all 384 scenes in the primary matched design with a prespecified sensor-only fallback when baseline information is missing. Report available-baseline coverage and a paired covered-subset sensitivity analysis from those same held-out folds. Carry out confirmatory evaluation on independent participants.

Scene-time variability is the more promising focused next source of information. Start by checking recording access and scene synchronization for the five derived modalities. Temporal variability, robust IQR or MAD, and slopes or time above a training-defined threshold can differ between traces with identical extrema. PPG quality and head motion may help quantify measurement reliability where coverage permits. A second midrange or range transformation would only re-express existing extrema. Prioritise one small, matched temporal-feature ablation once access and alignment are verified. No calibration experiments or new feature-extraction run were initiated during consolidation.

Verification covered clean-kernel execution of the main and all eight historical notebooks, 84 passing tests, and the command-line inference path. All 1,951 pre-existing output files and 2,319 Valence files matched their pre-consolidation SHA-256 checksums.

## Experiment 09 · Additional sensor features

### Source and analysis-ready dataset

The frozen Valence export identifies the retained `video_level_valence_arousal_minmax.csv` by SHA-256. The original EmteqPRO-VR checkout contains a byte-identical copy, its corrected Split-6 extraction notebook and the original stream-window log. The earlier local `2_feature_extraction.ipynb` uses a different workflow and writes to a different location. The archived physiologic features are extrema. The two QC means summarise PPG quality, and the frozen Valence fields named `mean` are extrema midranges. [Corrected extraction implementation](https://github.com/ViktorijaProjkova/EmteqPRO-VR/blob/251d4893cfeae0dd068c762c47aa13a11052e96c/feature_extraction.ipynb)

The frozen cohort contains 96 participants, 384 scenes and neither participant 12 recording. The historical checkout provided all 480 required derived recordings. The workspace mirror had 422 readable streams and 58 cloud placeholders, with all five streams available locally for 50 participants. Six explicitly named calibration recordings were readable in the original checkout and four in the mirror. Calibration was excluded from the Empathy feature windows.

The smoke test matched 432 extrema exactly across 12 scenes. The full audit independently reconstructed all 384 saved window boundaries exactly and matched the filename, row count and start and end sample timestamps in all 1,920 archived stream-window records. The windows range from 80 to 170 seconds with a mean of 101.35 and median of 100 seconds. All 13,822 numeric extrema matched exactly, and two archived missing extrema reproduced as missing. The numerical comparison allowed two binary64 units in the last place. The extracted features use the saved half-open windows and five frozen signal modalities.

FS03 contains the 36 original extrema and 124 additional summaries. The true arithmetic means describe export rows, and the temporal features use actual timestamps. The feature dictionary specifies native units, minimum samples, missingness and category handling. One Anger scene had no finite breathing-rate values. It contributes the only 11 missing FS03 cells, including the two original extrema. The extraction diagnostics identifies the affected row. No infinite values were observed. The nine constant columns form the single exact duplicate group. The extended CSV preserves all 58 original CSV fields and adds the 124 features and the frozen T02-A label, with 100 Low and 284 High scenes.

### Matched nested LOPO evaluation

Both extended arms use the same 42 Iteration 3 candidates and replace the corresponding FS01 or FS02 sensor input with FS03. They retain the three architectures, estimator settings, training-fold selectors and class balancing, threshold grids, and independent selection on the saved inner groups. The full early-fusion inner panel was refitted for FS03. E02-EXT uses the frozen split-specific Valence bit. The original Iteration 3 predictions are the references.

| Arm | Balanced accuracy | Low recall | High recall | Macro F1 | Accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| E01 | 55.19% | 47.00% | 63.38% | 53.54% | 59.11% | 0.5852 |
| E02 | 57.87% | 52.00% | 63.73% | 55.67% | 60.68% | 0.5874 |
| E01-EXT | 55.37% | 53.00% | 57.75% | 52.55% | 56.51% | 0.5591 |
| E02-EXT | 53.43% | 47.00% | 59.86% | 51.54% | 56.51% | 0.5710 |

| Paired contrast | Balanced accuracy difference | 95% participant-bootstrap CI |
|---|---:|---:|
| E01-EXT minus E01 | +0.18 pp | −7.32 to +7.87 pp |
| E02-EXT minus E02 | −4.44 pp | −11.65 to +2.65 pp |
| E02-EXT minus E01-EXT | −1.94 pp | −7.98 to +4.14 pp |

E01-EXT gained 6.00 points of Low recall and lost 5.63 points of High recall. E02-EXT was 6.57 points below the 60% goal. Its AUC was 1.20 points higher than E01-EXT (95% CI −3.09 to +5.58), alongside a lower point estimate for balanced accuracy. The 5,000 paired participant draws condition on the 384 saved predictions per arm and omit refitting and reselection. The repeated-cohort comparisons do not establish gains from FS03 or incremental Valence on the primary metric. Keep the nominated Iteration 3 representation for the final ML workflow. Retain the extended CSV for descriptive, physiological and statistical analyses that account for participant-level dependence and the device-derived signal definitions.

Run extraction and matched fitting from the repository root. The extraction command uses the historical checkout as a read-only source. Use the default notebook settings to read the completed experiment.

```sh
python -B -m src.ml.extended_sensor_features --historical-project /path/to/EmteqPRO-VR --workers 6
python -B -m src.ml.extended_sensor_fusion --workers 8
```

The two datasets are `data/sensor_features_extended.csv` and `data/state_empathy_extended_dataset.csv`. The extraction manifest, comparison tables, feature dictionary, fit records, held-out predictions and PNG/PDF figures are in `outputs/experiments/09_additional_sensor_features/`. The executed notebook is `notebooks/experiments/09_additional_sensor_features.ipynb`.

A second fit pass reproduced both sets of held-out predictions byte for byte and all nested fitting and selection decisions. All nine notebook code cells executed in a clean kernel. The suite passed 88 tests and skipped one optional Transformer test because its dependency was absent. SHA-256 verification covered the two original dataset files, 11 pre-existing notebooks, 1,974 historical output files and 2,319 frozen Valence files without a mismatch.

## Experiment 10 · Multimodal fusion refinement

This exploratory phase used the original 96 participants and 384 scenes, T02-A at 2.0, FS01 and FS02, and the saved nested LOPO partitions. The same binary fold- and role-specific Valence predictions were used throughout. The original 42-candidate pooled procedure was replayed to recover block-level validation scores. All pooled inner threshold grids, selected candidates and cuts reproduced the reference, along with all 768 held-out labels and the archived scores within 1e-12.

The secondary comparisons were the stability penalties and near-optimal simplicity rule (R01), standardised or participant-disjoint sigmoid-calibrated Empathy scores (R02), global-score late Valence corrections (R03), and near-optimal and regularised threshold selection (R04). The prespecified combined procedure used 58 candidates per arm, with the near-optimal cut and a 0.25 penalty on the inner-block balanced accuracy SD. The original outer scores served as retrospective diagnostics and comparison estimates.

| Procedure | E01 balanced accuracy | E02 balanced accuracy |
|---|---:|---:|
| Iteration 3 | 55.19% | 57.87% |
| R01 penalty 0.25 | 53.89% | 56.54% |
| R01 penalty 0.50 | 55.54% | 55.37% |
| R01 simplicity | 53.51% | 55.69% |
| R02 standardised | 55.89% | 58.75% |
| R02 sigmoid | 55.89% | 54.83% |
| R03 additive | 54.40% | 55.05% |
| R03 interaction | 54.40% | 55.69% |
| R04 near-optimal | 56.01% | 57.54% |
| R04 regularised | 55.37% | 57.54% |
| Combined | 54.87% | 56.01% |

R02 standardisation produced the only E02 point gain over Iteration 3 (+0.88 pp, pointwise paired 95% CI −4.22 to +5.99). Its matched Valence difference was +2.85 pp (95% CI −4.15 to +9.60). The combined procedure fell by 0.32 pp in E01 (95% CI −3.48 to +2.82) and 1.85 pp in E02 (95% CI −5.38 to +1.57). Combined E02 exceeded its matched E01 by 1.15 pp (95% CI −5.16 to +6.88). Its Low and High recalls were 49.00% and 63.03%. Combined E02 reduced mean inner-block balanced accuracy SD from 6.11% to 5.23% and increased native cut use from 31.25% to 36.46%. It selected 25 distinct winners from the expanded panel, compared with 18 in Iteration 3. The 60% objective was unmet. Retain Iteration 3. The repeated-cohort comparisons remain exploratory and independent validation is required.

The clean-kernel notebook is `notebooks/experiments/10_multimodal_fusion_refinement.ipynb`. The fit plan is `configs/multimodal_fusion_refinement.yaml`. Run `python -B -m src.ml.multimodal_fusion_refinement --workers 8` from the repository root to compute verified fold checkpoints, then run the notebook to produce the analysis and figures. Each completed arm has 384 unique held-out predictions. The checksum receipt covers 4,353 protected files, including 2,319 frozen Valence files and 2,017 historical output files. The test suite passed 96 tests and skipped one optional Transformer test.

## Final ML consolidation · Iteration 1 · R02 selection and freeze

The research team retrospectively nominated R02 Standardised Multimodal Fusion as the exploratory procedure for independent validation. The release uses the original 384 scenes from 96 participants, T02-A at 2.0, FS01 and FS02, the five saved inner blocks per outer fold and the same 42 candidates per arm as R02. The replay used the original score transformation, balancing, classifier, selection and threshold rules. Every held-out prediction and score reproduced byte for byte in both arms, and all grouped inner candidate scores, selections and thresholds matched the archive. The explicit full-training mode repeated the matched 96-fold replay and reproduced the development designs, deployment thresholds and probe inference.

| Arm | Balanced accuracy | Low recall | High recall | Macro F1 | Accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| R02 E01 | 55.89% | 47.00% | 64.79% | 54.35% | 60.16% | 0.572 |
| R02 E02 | 58.75% | 52.00% | 65.49% | 56.71% | 61.98% | 0.581 |

The matched E02 minus E01 balanced-accuracy difference was +2.85 pp (paired 95% CI −4.15 to +9.60). Relative to Iteration 3, R02 improved E01 by +0.70 pp (95% CI −4.02 to +5.41) and E02 by +0.88 pp (95% CI −4.22 to +5.99). The intervals use 5,000 participant draws and condition on the fixed predictions. The 60% target remains unmet. Superiority remains unestablished on this repeatedly analysed cohort.

The full-development refits used the mean pooled grouped inner balanced accuracy at each candidate and candidate cut over the 96 saved outer-training contexts. This preserves the original E02 partition-specific Valence roles during selection. Both arms independently selected M01 early fusion, an RBF SVM with `C=0.5` and `gamma=0.1`, balanced class weights (1.92 Low and 0.676056338 High), median imputation, scaling and the same 23 correlation-filtered FS01 sensor inputs. The selected margin percentile offset was −0.10. The final raw margin cuts were −0.280240913 for E01 and −0.225875059 for E02. Neither deployment uses modality-score standardisation. E02 receives the frozen binary Valence bit as the final classifier input, trains with each development scene's original outer-held-out Valence code, and calls the original frozen Valence inference model for new scenes.

The release identifier is `r02_standardised_v1`. The [final specification](outputs/07_ml_multimodal_fusion/final_r02/final_model_specification.md), [freeze manifest](outputs/07_ml_multimodal_fusion/final_r02/freeze_manifest.json) and complete feature inventories are under `outputs/07_ml_multimodal_fusion/final_r02/`. The two Joblib models, their exact feature manifests, preprocessing metadata, grouped selection grids and checksums are in `outputs/07_ml_multimodal_fusion/models/r02_standardised_v1/`. The [main notebook](notebooks/07_ml_multimodal_fusion.ipynb) executed all 11 code cells in a clean kernel. The [Iteration 3 notebook archive](notebooks/experiments/07_multimodal_fusion_iteration_3_archive.ipynb) is byte-identical to the previous main notebook. Its deployment files are accessible at their original paths and via the `models/iteration_3/` archive view.

The full test suite passed 99 tests and skipped one optional Transformer test. Schema validation, reloaded inference, input ordering and the frozen E02 Valence dependency were verified. All 4,522 protected SHA-256 checks matched, including 2,319 frozen Valence files. Independent validation is required. Model interpretation and publication materials are deferred to the later consolidation iterations.

## Final ML consolidation · Iteration 2 · R02 interpretation and visualisation

This reporting phase used the frozen `r02_standardised_v1` release. The verified held-out estimates were 55.89% E01 and 58.75% E02 balanced accuracy. Matched E02 minus E01 was +2.85 pp (5,000 paired participant-bootstrap draws, 95% CI −4.15 to +9.60). The intervals condition on the saved predictions and exclude uncertainty from retrospective procedure nomination. The held-out evaluation used nested-selected pipelines. The two full-development inference exports are the separately selected 23-feature early-fusion RBF SVMs.

Interpretation reconstructed the 192 archived outer-fold Empathy winners with their original participant partitions, preprocessing, score transformations and operating points. All unperturbed decisions matched the saved predictions. The maximum native score difference was 1.11e-14. Each frozen outer-fold Valence model reproduced its four original held-out codes, covering all 384 scenes. The end-to-end modality perturbations used those exact outer Valence fits. Two complete interpretation runs produced identical pooled balanced-accuracy changes across 64 seeded participant-block permutations per input.

Permuting peak facial activation decreased balanced accuracy by 1.91 pp in E01 and 6.19 pp in E02 on average. E02's mean decrease for grouped facial activation was 6.75 pp with Valence held fixed and 6.76 pp when the frozen upstream Valence output was recomputed. E02 breathing decreased balanced accuracy by 3.80 pp directly and 4.13 pp end to end. Permuting the E02 Valence bit alone decreased balanced accuracy by 0.14 pp on average (central permutation range −1.05 to +1.40). Donor blocks preserve matching scene positions. Single-extremum assignments also preserve missingness and finite extrema order. FS02 midranges and ranges are regenerated from the perturbed raw extrema. Negative importance values are retained. These descriptive sensitivities can depend on predictor correlation and the feasible donor assignments.

E02 corrected 49 E01 errors and introduced 42. Both arms correctly classified 189 scenes and missed 104. E02 improved 30 participants, worsened 21 and left 45 unchanged. Sadness had the largest balanced-accuracy gain (+7.03 pp), while Anger decreased by 2.08 pp. Happiness contained seven Low scenes. Near the 2.0 midpoint, E02's High-class error rate was 44.1%, versus 29.8% farther away. The 58.75% point estimate remains exploratory and requires independent validation.

The [interpretation summary](outputs/07_ml_multimodal_fusion/final_r02/interpretation/summary.md), [figure inventory](outputs/07_ml_multimodal_fusion/final_r02/interpretation/figure_inventory.csv) and [numerical table inventory](outputs/07_ml_multimodal_fusion/final_r02/interpretation/table_inventory.csv) list ten new 300 DPI PNG/vector PDF pairs and the archived historical comparison. The new reporting directory is exposed at `final_r02/interpretation/` through a relative link to `interpretation_r02/`, adjacent to the frozen release. This keeps the original release inventory intact.

All 18 code cells of the [main notebook](notebooks/07_ml_multimodal_fusion.ipynb) completed in a clean kernel. Its reporting-only SHA-256 changed from `0996f78ba92d45f82bbc2d583e50f13cf89386036c901f29d2539cad8a76a91e` to `55b986de1e3d579a005a6600d0aa0304cb75a4bebcdff719e302103f1e049b10`. The notebook receipt records both hashes and the unchanged model release fingerprint. All 133 release and 4,522 protected SHA-256 checks matched. The test suite passed 102 tests and skipped one optional Transformer test.

## R02 extension · Self-reported Arousal

The [arousal extension notebook](notebooks/08_ml_arousal_extension.ipynb) evaluates self-reported Arousal with and without the frozen predicted Valence feature. All 384 scenes from 96 participants were retained, with 100 Low and 284 High Empathy observations under the original T02-A cutoff of 2.0. Arousal matched the original questionnaire at every participant-scene key. Rating counts at 0–4 were 33, 88, 131, 113 and 19. The Valence audit verified 1,152 outer and inner train/held-out prediction tables.

E01 and E02 reuse the verified frozen R02 held-out predictions. E03 and E04 use the same 96 outer LOPO folds, five grouped inner partitions, 42-candidate search, FS01/FS02 representations, early/stacked/hybrid fusion candidates, and R02 training and threshold rules. Arousal enters once at final Empathy fusion after sensor selection. E04 also receives one partition-specific binary Valence feature.

| Arm | Balanced accuracy | Accuracy | Macro F1 | ROC AUC | Low recall | High recall |
|---|---:|---:|---:|---:|---:|---:|
| E01 · Sensors | 55.89% | 60.16% | 54.35% | 0.572 | 47.00% | 64.79% |
| E02 · Sensors + predicted Valence | 58.75% | 61.98% | 56.71% | 0.581 | 52.00% | 65.49% |
| E03 · Sensors + Arousal | 56.20% | 56.77% | 53.06% | 0.569 | 55.00% | 57.39% |
| E04 · Sensors + predicted Valence + Arousal | 57.75% | 58.59% | 54.67% | 0.590 | 56.00% | 59.51% |

| Matched comparison | Balanced accuracy difference | Paired 95% CI |
|---|---:|---:|
| E03 − E01 · Arousal without predicted Valence | +0.30 pp | −6.25 to +6.78 pp |
| E04 − E02 · Arousal with predicted Valence | −0.99 pp | −8.68 to +6.99 pp |
| E04 − E03 · Predicted Valence with Arousal | +1.56 pp | −3.97 to +7.43 pp |
| E02 − E01 · Original predicted Valence comparison | +2.85 pp | −4.15 to +9.60 pp |

All intervals include zero. The 5,000 paired participant-block draws (seed 42) keep each participant's four scenes together and condition on the fixed held-out predictions. Both Arousal-assisted arms picked up more Low Empathy scenes and missed more High Empathy scenes than their respective frozen references. Notebook 06 found a positive within-participant association (+0.299 empathy points per Arousal step, 95% CI +0.210 to +0.388) and an exploratory predicted Valence × Arousal interaction (+0.221 points per Arousal step, 95% CI +0.082 to +0.359). The present evaluation leaves the incremental predictive value of both inputs inconclusive. It addresses binary held-out classification while Notebook 06 modelled the original numerical empathy score. E03 and E04 are questionnaire-assisted references using self-reported Arousal. Retain the frozen sensor-based R02 evaluation as the deployment reference. Confirmation requires an independent cohort.

Fit or resume with `python -B -m src.ml.arousal_extension --workers 8`, then run the notebook with the completed checkpoints. The [configuration](configs/arousal_extension.yaml), [performance table](outputs/08_ml_arousal_extension/tables/performance.csv), [paired comparisons](outputs/08_ml_arousal_extension/tables/paired_comparisons.csv) and [interpretation](outputs/08_ml_arousal_extension/interpretation.md) document the run. The output directory also holds E03/E04 predictions, fold selections and full candidate grids, nested split definitions, and four PNG/PDF figure pairs.

All seven code cells ran in a fresh kernel. An initial fold-selection CSV export omitted handling of stacking candidates with no direct sensor preparation. After correcting the export, a repeat of the same fit protocol reproduced all 96 matched checkpoint payloads exactly. No sensor producer or final fit warnings were recorded. All 4,742 protected SHA-256 checks matched, including the dataset, 2,319 Valence files and 2,413 historical output files. The full test suite passed 108 tests and skipped one optional test using the archived dependency versions.
