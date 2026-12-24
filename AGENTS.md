
# AGENTS.md — State Empathy Research Project

## 1. Project Overview

This project investigates participant-independent state empathy prediction using multimodal wearable sensor data and a three-stage machine learning architecture.

The project extends the previous Valence and Arousal Prediction study by incorporating predicted emotional valence as an additional feature for state empathy prediction.

The main objective is to investigate whether predicted valence improves state empathy prediction compared to sensor-only approaches.

Multiple researchers contribute to this repository. All contributions must follow the same conventions to ensure consistency, reproducibility, methodological correctness and publication-quality results.

## 2. General Working Principles

- All code, documentation, comments, notebook explanations, figure labels and file names must be in English.
- Follow the existing repository structure and naming conventions.
- Reuse existing functionality whenever possible.
- Do not introduce unnecessary complexity.
- Do not duplicate code across notebooks.
- Do not modify unrelated files or experiments.
- Do not overwrite previous experimental results without explicit approval.
- Do not introduce additional experiments without a clearly defined objective.
- Clearly document assumptions, methodological decisions and limitations.
- Never fabricate, simulate or manually adjust experimental results.
- Report unexpected or negative results transparently.
- Prioritise scientific correctness and reproducibility over predictive performance.
- Work sequentially from the research question through results, interpretation and an explicit decision about the next phase.

## 3. Repository Structure

Maintain the following general structure:

```text
State-Empathy-EmteqVR/
├── AGENTS.md
├── README.md
├── data/
├── valence_model/
├── notebooks/
│   ├── 07_ml_multimodal_fusion.ipynb
│   └── experiments/
├── src/
│   ├── ml/
│   ├── plotting.py
│   ├── data_utils.py
│   ├── statistics.py
│   ├── modelling.py
│   └── evaluation.py
├── outputs/
│   ├── 07_ml_multimodal_fusion/
│   └── experiments/
├── configs/
├── tests/
└── manuscript/
```

Additional modules and directories should only be introduced when necessary.

### Directory responsibilities

| Directory | Purpose |
|---|---|
| `data/` | Original and prepared datasets |
| `valence_model/` | Existing trained valence architecture and associated artifacts |
| `notebooks/` | Research analyses and experiments |
| `src/` | Shared, reusable Python functionality |
| `outputs/` | Generated figures, tables, predictions and experimental results |
| `configs/` | Experimental configurations |
| `tests/` | Validation and implementation tests |
| `manuscript/` | Scientific publication materials |

### Shared machine learning package

Keep reusable machine learning functionality under `src/ml/`. Subsequent
notebooks must reuse this package and focus on experiment orchestration,
figures, numerical results and interpretation. The target and feature audit
uses `data.py`, `targets.py`, `features.py` and `splits.py` for data integrity,
target definitions, sensor representations and participant-grouped validation.
Add preprocessing, model, training, fusion, evaluation and persistence modules
only as their functionality is needed.

Use a human-readable phase configuration and the shared ML package for new work.
The baseline and three-stage configurations remain historical protocols. The
final R02 procedure uses `configs/final_r02.yaml` with the archived R02 panel
in `configs/multimodal_fusion_refinement.yaml`.
Canonical archive locations and compatibility links are recorded in
`configs/research_output_layout.json`.

## 4. Dataset Rules

The primary research dataset is:

`data/state_empathy_dataset.csv`

The dataset contains previously extracted sensor features, participant and scene identifiers, original arousal scores, predicted valence classes and state empathy scores.

### Experimental Protocol and Scene Mapping

All analyses must follow the experimental design described in the original published study protocol:

Kizhevska, E., Šparemblek, K., & Luštrek, M. (2024). *Protocol of the study for predicting empathy during VR sessions using sensor data and machine learning*. PLOS ONE, 19(7), e0307385.

https://doi.org/10.1371/journal.pone.0307385

Use the published protocol for the experimental design and the project's previous paper, *Participant-Independent Prediction of Self-Reported Valence and Arousal in Virtual Reality Empathy Scenes Using EmteqPRO Sensor Data*, for the confirmed scene labels in this dataset.

| Scene index | Emotion |
|---|---|
| 1 | Anger |
| 2 | Sadness |
| 3 | Happiness |
| 4 | Anxiousness |

- Import `SCENE_MAPPING` from `src/scene_mapping.py` in every notebook that uses emotion labels.
- Use Anger, Sadness, Happiness, Anxiousness as the default figure order.
- Use the corresponding experimental metadata when analysing video versions, narrative conditions, actors or actor gender.
- Document any discrepancies between the published protocol and the collected dataset.

### Requirements

- Preserve the existing sensor features.
- Do not repeat raw signal preprocessing or feature extraction.
- Do not modify the original datasets.
- Do not introduce unnecessary columns into the prepared dataset.
- Retain all available participant-scene observations.
- Do not remove samples solely because their original valence category was Medium.
- Do not silently remove observations with missing values.
- Document all exclusions and their reasons.
- Verify participant and scene alignment when merging datasets.
- Use explicit feature lists rather than automatically selecting all numerical columns.

### Variable roles

| Variable | Role |
|---|---|
| Participant ID | Identification and validation grouping |
| Scene ID | Identification and contextual analysis |
| Sensor features | Primary model inputs |
| Predicted valence | Additional binary model input |
| Self-reported arousal | Optional model input |
| State empathy | Prediction target |
| Ground-truth valence | Reference and statistical analysis only |

The expected dataset contains 96 participants, four scenes per participant and 384 participant-scene observations. Actual counts must always be verified.

Participant identifiers, scene identifiers and questionnaire-derived metadata must not accidentally enter the model feature matrix.

## 5. Valence Model Integration

The existing two-stage valence prediction architecture is stored in:

`valence_model/`

The architecture must be reused without unnecessary retraining or modification.

### Valence representation

Use the existing predicted binary classes:

- `0` — Low Valence
- `1` — High Valence

Verify the class mapping against the exported model configuration.

Do not use valence probabilities as state empathy model inputs unless explicitly requested in a separate experiment.

The original Medium Valence observations must receive their corresponding predicted Low or High class.

### Model artifacts

- The final valence model is intended for inference on previously unseen participants.
- Outer-fold held-out predictions are used for exploratory analysis.
- Fold-specific cross-fitted training predictions must be used during state empathy model training.
- Corresponding inner-fold artifacts must be used during model selection and hyperparameter optimisation.

Never use the final valence model trained on the complete dataset to generate features for participant-independent evaluation on the same participants.

The globally assembled predicted valence column in `state_empathy_dataset.csv` is suitable for exploratory analysis. It must not be treated as a fixed feature across all downstream validation folds.

### Reference performance

The exported valence architecture reproduced the original results CSV:

| Metric | Value |
|---|---:|
| Accuracy | 71.52% |
| Balanced Accuracy | 70.20% |
| Macro F1 | 68.17% |
| ROC-AUC | 70.84% |

The previously reported notebook balanced accuracy was 70.54%. This discrepancy must remain documented.

## 6. Notebook Conventions

Each notebook must address a clearly defined research objective.

The retrospectively nominated R02 Standardised Multimodal Fusion procedure is the main ML workflow in
`notebooks/07_ml_multimodal_fusion.ipynb`. Keep notebooks 01–06 unchanged.
The byte-identical Iteration 3 notebook is archived as
`notebooks/experiments/07_multimodal_fusion_iteration_3_archive.ipynb`.
Group historical E01 and E02 investigations by research question under
`notebooks/experiments/`.

```text
01_dataset_preparation.ipynb
02_exploratory_analysis.ipynb
03_contextual_analysis.ipynb
04_affective_analysis.ipynb
05_sensor_analysis.ipynb
06_statistical_analysis.ipynb
07_ml_multimodal_fusion.ipynb
experiments/
├── 01_initial_models_and_targets.ipynb
├── 02_class_balancing_and_thresholds.ipynb
├── 03_feature_selection.ipynb
├── 04_actual_valence_reference.ipynb
├── 05_joint_and_valence_aware_optimisation.ipynb
├── 06_multimodal_fusion_and_ensembles.ipynb
├── 07_transformer_foundation_models.ipynb
├── 07_multimodal_fusion_iteration_3_archive.ipynb
├── 08_selective_multimodal_stacking.ipynb
├── 09_additional_sensor_features.ipynb
└── 10_multimodal_fusion_refinement.ipynb
```

Use verified cached results for routine runs of completed analyses. Run primary
reproductions in a separate directory. Identify deployment refits separately
from held-out evaluations and record their grouped selection and feature
provenance. A final all-development refit may use each development participant's
single verified held-out Valence prediction for its training matrix. This
exception applies only after model selection and does not define a new
participant-independent evaluation.

### Standard notebook structure

1. Title
2. Objective
3. Research questions
4. Imports and configuration
5. Data loading
6. Data validation
7. Methodology
8. Analysis or experiments
9. Results and visualisations
10. Interpretation
11. Conclusions
12. Saved outputs

### Implementation requirements

- Notebooks must be executable from top to bottom.
- Do not rely on hidden execution state.
- Use repository-relative paths.
- Store reusable functionality in `src/`.
- Keep notebooks readable and focused on research.
- Include Markdown explanations before major analytical steps.
- Display relevant numerical results and figures directly in the notebook.
- Avoid excessive intermediate debugging output.
- Include interpretations based on actual generated results.
- Do not generate HTML reports.
- Do not implement subsequent notebooks unless explicitly requested.

## 7. Visualisation Standards

All figures must follow a consistent visual identity across the entire project.

A central plotting module must be maintained at:

`src/plotting.py`

Every notebook must import and use the shared plotting configuration.

Do not independently redefine figure styles, colour palettes or typography within individual notebooks.

## 7. Visualisation Standards

All figures must follow a consistent visual identity throughout the project, regardless of the contributor or notebook.

The primary visualisation principle is:

**One analysis = one figure = one clear message.**

### 7.1 General Figure Style

- Use standalone figures for individual analyses.
- Do not combine multiple independent analyses into a single figure.
- Avoid multi-panel figures, subplot grids and composite layouts unless explicitly requested.
- Keep figures simple, informative and publication-ready.
- Use white figure and axes backgrounds.
- Remove unnecessary top and right axis spines.
- Use subtle gridlines only where useful.
- Avoid excessive annotations, decorative elements and unnecessary legends.
- Use concise and informative titles.
- Use clear axis labels and appropriate units.
- Maintain consistent axis limits for directly comparable analyses.
- Avoid unnecessary empty space.
- Prioritise readability over the amount of information displayed.

Multi-panel figures may be considered during final manuscript preparation, but they should not be the default format for research notebooks.

### 7.2 Shared Plotting Configuration

Maintain a central plotting module:

`src/plotting.py`

All notebooks must import and reuse the shared plotting configuration.

The module should define:

- Global Matplotlib styling
- Colour palettes
- Category ordering
- Typography
- Default figure dimensions
- Marker and line styles
- Heatmap configuration
- Figure export functionality

Do not independently redefine plotting styles within individual notebooks.

Any changes to the shared visualisation configuration must be coordinated across contributors.

### 7.3 Colour Palettes

#### Emotional scenes

| Scene | HEX |
|---|---|
| Anger | `#B96D64` |
| Sadness | `#527DA8` |
| Happiness | `#CA9B43` |
| Anxiousness | `#8C79AA` |

Default visualisation order:

`Anger, Sadness, Happiness, Anxiousness`

This display order follows the confirmed scene indices in Section 4. Use the order from `src/plotting.py` when producing figures.

#### Predicted valence

| Category | HEX |
|---|---|
| Low Valence | `#4878A8` |
| High Valence | `#D2A044` |

#### Model comparisons

| Method | HEX |
|---|---|
| Sensor-only baseline | `#7A8594` |
| Sensors + predicted valence | `#287B80` |
| Sensors + arousal | `#8C79AA` |
| Sensors + predicted valence + arousal | `#CA9B43` |

#### Contextual variables

| Category | HEX |
|---|---|
| Male | `#527DA8` |
| Female | `#B87991` |
| With narrative | `#287B80` |
| Without narrative | `#9CA3AF` |
| Missing or unavailable | `#D1D5DB` |

#### General visualisations

| Element | HEX |
|---|---|
| Primary neutral colour | `#527DA8` |
| Secondary neutral colour | `#287B80` |
| Individual observations | `#94A3B8` |
| Text and reference lines | `#374151` |
| Gridlines | `#E5E7EB` |

Use consistent colours for the same variables throughout the project.

### 7.4 Typography

Use `DejaVu Sans` as the default font family.

| Element | Font size |
|---|---:|
| Figure title | 14 pt |
| Axis labels | 12 pt |
| Tick labels | 11 pt |
| Legend | 10–11 pt |
| Annotations | 10 pt |

Titles should be concise and use sentence case.

Avoid excessively small fonts and lengthy text inside figures.

All figures must remain readable when included in a scientific manuscript.

### 7.5 Figure Dimensions

Use the following default dimensions as starting points:

| Figure type | Size in inches |
|---|---|
| Standard figure | 7 × 4.5 |
| Distribution plot | 7 × 4.5 |
| Boxplot | 7 × 5 |
| Scatter plot | 6 × 5 |
| Correlation heatmap | 6 × 5 |
| Participant-level heatmap | 7 × 8 |
| Horizontal comparison plot | 8 × 5 |
| Model performance comparison | 8 × 5 |

Adapt dimensions only when necessary for readability.

Do not increase figure dimensions simply to accommodate multiple independent plots.

### 7.6 Recommended Plot Types

| Analysis | Recommended figure |
|---|---|
| Score distribution | Histogram or frequency plot |
| Distribution across categories | Boxplot with individual observations |
| Group-level estimates | Point plot with confidence intervals |
| Participant-level responses | Heatmap |
| Within-participant variability | Histogram or boxplot |
| Paired observations | Paired dot plot |
| Variable relationships | Scatter plot |
| Correlations | Annotated correlation heatmap |
| Statistical effects | Forest plot |
| Factor interactions | Interaction plot |
| Model performance | Point plot or grouped bar chart |
| Classification errors | Confusion matrix |
| Regression performance | Observed versus predicted scatter plot |
| Feature importance | Horizontal bar chart |
| Ablation study | Performance comparison plot |

Choose the simplest visualisation that communicates the result effectively.

For discrete questionnaire scores, prefer frequency plots, boxplots and jittered observations over potentially misleading smoothed density estimates.

### 7.7 Statistical Information

Include statistical information only where relevant:

- Sample sizes
- Mean or median
- Standard deviation or interquartile range
- Confidence intervals
- Effect sizes
- Statistical significance

Clearly identify the displayed statistics and uncertainty measures.

Do not overcrowd figures with numerical annotations.

Detailed numerical results should be available in the corresponding CSV tables.

Do not treat repeated observations from the same participant as statistically independent.

### 7.8 Heatmaps

For correlation heatmaps:

- Use `RdBu_r`.
- Centre the colour scale at zero.
- Use a consistent range from −1 to +1.
- Display correlation coefficients to two decimal places.
- Include a clearly labelled colour bar.
- Distinguish missing values from zero correlations.

For score-based heatmaps:

- Use an appropriate sequential colour palette, such as `cividis`.
- Use consistent limits based on the actual questionnaire scale.
- Avoid unnecessary participant identifiers or excessive tick labels.

### 7.9 Accessibility

- Use colourblind-accessible visualisations where possible.
- Do not rely exclusively on colour to communicate important differences.
- Use markers, line styles or direct labels when necessary.
- Ensure sufficient contrast.
- Verify readability at publication size.

### 7.10 Figure Export

Every figure must be displayed individually within the notebook, directly after the corresponding analysis.

Save every figure in both formats:

- PNG — minimum 300 DPI
- PDF — vector format where applicable

All figures must be saved in the corresponding notebook output directory:

`outputs/<notebook_name>/figures/`

Use descriptive and sequential file names.

Example:

```text
figure_01_empathy_distribution.png
figure_01_empathy_distribution.pdf
figure_02_empathy_by_scene.png
figure_02_empathy_by_scene.pdf
figure_03_scene_mean_empathy.png
figure_03_scene_mean_empathy.pdf
```

Save the numerical data underlying each important figure in the corresponding `tables/` directory.

Verify that figure labels, legends and annotations are not clipped.

Never use screenshots of notebook figures as publication figures.

### 7.11 Final Visualisation Principle

Figures should communicate scientific findings clearly and independently.

Do not combine analyses merely to reduce the number of figures.

A notebook with several clean, focused figures is preferred over a notebook with a few overcrowded composite figures.

## 8. Output Management

All generated outputs must be saved under the repository-level `outputs/` directory.

Use `outputs/07_ml_multimodal_fusion/` for the main ML workflow and
`outputs/experiments/<notebook_name>/` for historical experiments. Keep phase,
experiment arm and artifact roles explicit. The final R02 replay, specification
and checksums live under `outputs/07_ml_multimodal_fusion/final_r02/`. Its
versioned deployment exports live under `models/r02_standardised_v1/`.
The canonical Iteration 3 evaluation remains archived under `evaluation/`,
and its deployment files have an archive view in `models/iteration_3/`. Preserve the legacy relative-path
links needed for archived fingerprints and avoid copying the files behind them.

Example:

```text
outputs/
└── 02_exploratory_analysis/
    ├── figures/
    ├── tables/
    ├── results/
    └── summary.json
```

Only create subdirectories that are relevant to the notebook.

### Output formats

| Output | Format |
|---|---|
| Figures | PNG, PDF |
| Numerical tables | CSV |
| Intermediate datasets | CSV, Parquet |
| Performance metrics | JSON, CSV |
| Experimental configurations | YAML, JSON |
| Trained models | Joblib |
| Research summaries | Markdown, JSON |

### Requirements

- Save the numerical data underlying each important figure.
- Save complete results, not only selected successful results.
- Do not manually edit generated results.
- Do not overwrite outputs belonging to unrelated notebooks.
- Use descriptive file names and consistent numbering.
- Save intermediate artifacts when they prevent unnecessary recomputation.
- Do not generate HTML reports.
- Organise files by phase in each notebook’s output directory. Preserve completed results,
  manifests and fingerprints, and avoid duplicate artifacts. Show only the figures
  and tables needed to interpret the current research question.

## 9. Statistical Analysis

The dataset contains repeated measurements from the same participants.

The 384 participant-scene observations must not be treated as 384 statistically independent observations in inferential analyses.

### Requirements

- Account for repeated measurements.
- Distinguish within-participant and between-participant variability.
- Report effect sizes alongside p-values.
- Report confidence intervals where appropriate.
- Apply multiple-comparison correction where required.
- Report actual sample sizes and missing observations.
- Clearly document statistical assumptions.
- Distinguish exploratory analyses from confirmatory analyses.
- Do not interpret correlation as causation.

### Recommended methods

Depending on the research question:

- Spearman correlation
- Repeated-measures correlation
- Friedman test
- Wilcoxon signed-rank test
- Linear mixed-effects models
- Participant-level bootstrap
- Intraclass correlation coefficient (ICC)
- Holm or Benjamini–Hochberg correction

Select statistical methods based on the experimental design, data properties and research question.

### Contextual analyses

Additional information such as actor gender, participant gender, narrative condition, narrative version, trait empathy, personal distress and VR presence may be used for exploratory and statistical analyses when available.

Verify metadata definitions and experimental mappings before analysis.

Do not automatically add these variables as machine learning inputs.

Check whether experimental factors are confounded with scene, actor identity or narrative version before interpreting their associations.

## 10. Machine Learning Methodology

### 10.1 Primary experiments

| ID | Input features |
|---|---|
| E01 | Sensor features only |
| E02 | Sensor features + predicted valence class |
| E03 | Sensor features + self-reported arousal |
| E04 | Sensor features + predicted valence class + self-reported arousal |

All experiments predict state empathy.

Experiments using self-reported arousal must be clearly distinguished from fully sensor-based prediction approaches.

Additional experiments require an explicit research objective.

### 10.2 Validation

Maintain participant-independent validation throughout the study.

- Use Leave-One-Participant-Out validation as the primary outer evaluation protocol.
- Keep all observations from a participant within the same partition.
- Use participant-wise inner validation for model selection.
- Use identical eligible samples and validation splits across directly comparable experiments.
- Save validation split definitions.
- Do not optimise models using outer test predictions.
- Give E01 and E02 equivalent preprocessing, balancing, feature strategies, search
  budgets and evaluation rules. Allow independent candidate selection on the same inner folds.

### 10.3 Data leakage prevention

The following operations must be performed exclusively within the appropriate training partitions:

- Missing value imputation
- Scaling and normalisation
- Feature selection
- Class balancing
- Hyperparameter optimisation
- Threshold optimisation
- Probability calibration

Apply any resampling only to training observations. Keep every original observation
in the held-out evaluation. Preserve saved results when changing a target definition,
and version corrected targets separately with the reason and scope of the change.

For the proposed three-stage architecture, participant separation must be preserved throughout the existing valence architecture and the new state empathy model.

Never use ground-truth valence as an input to the primary proposed architecture.

Never include state empathy questionnaire items as model inputs when those items contribute to the prediction target.

### 10.4 Target formulation

State empathy must initially be preserved in its original numerical form.

Do not introduce binary or multiclass labels before the target analysis has been completed and the research team has agreed on the formulation.

Any classification threshold must have a documented scientific or methodological justification.

## 11. Evaluation Standards

### Classification

Report the following metrics where applicable:

- Accuracy
- Balanced Accuracy
- Macro F1-score
- Weighted F1-score
- Precision
- Recall
- Per-class performance
- ROC-AUC
- Confusion matrix

Always report class distributions.

### Regression

Report:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)
- Pearson correlation
- Spearman correlation

### Comparative evaluation

Compare models using identical eligible observations and participant-independent splits.

Report both absolute performance and performance differences relative to the baseline.

Use participant-level resampling or appropriate paired statistical comparisons when estimating uncertainty.

Save out-of-fold predictions for subsequent comparative evaluation and error analysis.

## 12. Reproducibility

Use a default random seed of `42` unless reproducing an existing experiment that specifies another seed.

Document:

- Dataset version
- Model configuration
- Selected features
- Validation splits
- Random seeds
- Dependency versions
- Repository commit
- Experimental assumptions

Avoid hardcoded absolute paths.

Do not use machine-specific configurations without documenting them.

Verify notebooks using a clean kernel and sequential execution before considering them complete.

## 13. Collaboration and Git Workflow

Multiple researchers work on this repository.

### Collaboration rules

- Work on a dedicated branch for each analysis or experimental task.
- Use descriptive branch names.
- Avoid simultaneous modifications to the same notebook.
- Keep commits focused on a single task.
- Use descriptive commit messages.
- Do not commit unrelated changes.
- Review existing code before introducing new functionality.
- Coordinate changes to shared modules, especially `src/plotting.py`.
- Document methodological changes before merging.
- Do not force-push shared branches.
- Do not delete or modify another contributor's work without approval.

Example branch names:

```text
analysis/02-exploratory-analysis
analysis/03-contextual-analysis
analysis/04-affective-analysis
experiment/empathy-baseline
experiment/three-stage-model
```

Example commit messages:

```text
Add exploratory state empathy analysis
Add shared publication plotting configuration
Analyse state empathy across emotional scenes
Implement participant-independent empathy baseline
Integrate fold-specific valence predictions
```

### Data privacy

Do not commit sensitive datasets, participant-level predictions, questionnaire responses or trained model artifacts to version control.

Maintain appropriate `.gitignore` rules for sensitive and generated files.

Do not upload participant-level data to external services without explicit authorisation.

## 14. Definition of Done

A notebook or experiment is considered complete only when:

- [ ] Its objective is clearly documented.
- [ ] The implementation follows the repository conventions.
- [ ] Data loading and validation are verified.
- [ ] The methodology is scientifically appropriate.
- [ ] The notebook executes successfully from top to bottom.
- [ ] All figures follow the shared plotting style.
- [ ] Figures are saved as PNG and PDF.
- [ ] Numerical results are saved.
- [ ] Results are interpreted using actual evidence.
- [ ] Limitations and unresolved issues are documented.
- [ ] No unrelated files have been modified.
- [ ] No sensitive data have been committed.
- [ ] The work is reproducible by other contributors.

## 15. Final Research Principle

The goal of this project is not solely to maximise predictive performance.

The goal is to understand state empathy, investigate its relationship with affective and physiological responses, and determine whether predicted valence provides a useful intermediate representation for participant-independent state empathy prediction.

All analyses, experiments, figures and conclusions must support this objective.
