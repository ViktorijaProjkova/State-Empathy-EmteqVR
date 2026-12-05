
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

## 3. Repository Structure

Maintain the following general structure:

```text
State-Empathy-EmteqVR/
├── AGENTS.md
├── README.md
├── data/
├── valence_model/
├── notebooks/
├── src/
│   ├── plotting.py
│   ├── data_utils.py
│   ├── statistics.py
│   ├── modelling.py
│   └── evaluation.py
├── outputs/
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

## 4. Dataset Rules

The primary research dataset is:

`data/state_empathy_dataset.csv`

The dataset contains previously extracted sensor features, participant and scene identifiers, original arousal scores, predicted valence classes and state empathy scores.

### Experimental Protocol and Scene Mapping

All analyses must follow the experimental design described in the original published study protocol:

Kizhevska, E., Šparemblek, K., & Luštrek, M. (2024). *Protocol of the study for predicting empathy during VR sessions using sensor data and machine learning*. PLOS ONE, 19(7), e0307385.

https://doi.org/10.1371/journal.pone.0307385

- Use the published protocol as the primary reference for interpreting the experimental design.
- Verify scene-to-emotion mappings against the protocol and the original dataset documentation.
- Account for different experimental versions, narrative conditions, actors and actor gender.
- Do not assume that scene indices correspond to the same emotion across all experimental versions.
- Do not confuse scene presentation order with the default visualisation order.
- Define and maintain a single shared scene-mapping implementation in `src/scene_mapping.py`.
- All notebooks must reuse the same verified mapping.
- Document any discrepancies between the published protocol and the collected dataset.
- Never infer missing experimental mappings without supporting evidence.

For visualisation purposes, use the following consistent display order: Happiness, Sadness, Anger, Anxiety. This order does not represent the actual experimental presentation sequence.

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

Use sequential notebook numbering:

```text
01_dataset_preparation.ipynb
02_exploratory_analysis.ipynb
03_contextual_analysis.ipynb
04_affective_analysis.ipynb
05_sensor_analysis.ipynb
06_statistical_analysis.ipynb
07_baseline_models.ipynb
08_three_stage_model.ipynb
09_results_analysis.ipynb
```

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

### 7.1 Visual style

All figures should be clean, professional and suitable for scientific publications.

- White figure and axes backgrounds.
- Minimal visual clutter.
- Subtle horizontal gridlines where useful.
- Remove unnecessary top and right axis spines.
- Avoid decorative elements, shadows and gradients.
- Use consistent colours, markers and line styles.
- Use consistent axis formatting across related figures.
- Include units whenever applicable.
- Avoid misleading axis truncation.
- Use comparable axis limits for directly comparable panels.
- Avoid unnecessary titles inside individual panels.
- Use informative figure captions.

### 7.2 Colour palettes

The following colour definitions must be used consistently throughout the project.

#### Emotional scenes

| Scene | HEX |
|---|---|
| Happiness | `#CA9B43` |
| Sadness | `#527DA8` |
| Anger | `#B96D64` |
| Anxiety | `#8C79AA` |

Default scene ordering:

`Happiness, Sadness, Anger, Anxiety`

This ordering is for presentation and does not imply chronological presentation order.

#### Predicted valence

| Class | HEX |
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

Additional categories must be represented explicitly when present in the source data.

#### Correlation heatmaps

- Use a diverging colour palette.
- Centre the colour scale at zero.
- Use limits of −1 and +1 for correlation coefficients.
- Use consistent colour limits across comparable heatmaps.
- Annotate correlation coefficients where readable.
- Clearly distinguish missing values from zero correlations.

Suggested diverging palette: `RdBu_r`.

### 7.3 Typography

Use `DejaVu Sans` as the default font family for cross-platform compatibility.

| Element | Default size |
|---|---:|
| Figure title | 14 pt |
| Subplot title | 12 pt |
| Axis labels | 11 pt |
| Tick labels | 10 pt |
| Legend | 10 pt |
| Panel labels | 13 pt, bold |
| Annotations | 9–10 pt |

Figure text must remain readable when inserted into a scientific manuscript at its intended publication size.

Do not use excessively small fonts to fit more information into a figure.

### 7.4 Figure dimensions

Use consistent figure dimensions as starting points:

| Figure type | Size in inches |
|---|---|
| Single compact figure | 3.5 × 3 |
| Standard single-panel figure | 6 × 4 |
| Two-panel figure | 7.2 × 3.5 |
| Four-panel figure | 7.2 × 6 |
| Wide heatmap | 10 × 6 |
| Exploratory diagnostic figure | 10 × 5 |

Adapt dimensions when necessary to maintain readability.

Final publication figures should be adjusted to the target journal's column dimensions.

### 7.5 Multi-panel figures

Prefer informative multi-panel figures over large numbers of disconnected plots.

Use uppercase panel labels:

**A, B, C, D, ...**

Panel labels must be bold and consistently positioned in the upper-left corner.

Related panels should share:

- Axis limits where appropriate.
- Colour palettes.
- Category ordering.
- Font sizes.
- Legend conventions.

Avoid repeating identical legends across panels.

Each multi-panel figure should communicate a coherent scientific finding.

### 7.6 Recommended plot types

| Analysis | Preferred visualisation |
|---|---|
| Score distributions | Histogram, violin plot, raincloud plot |
| Discrete score distributions | Count plot, jittered observations |
| Group comparisons | Boxplot with individual observations |
| Paired scene comparisons | Paired dot plots, participant profiles |
| Participant-level responses | Heatmap |
| Correlations | Annotated heatmap, scatter plot |
| Statistical effects | Forest plot with confidence intervals |
| Factor interactions | Interaction plot |
| Model comparisons | Point estimates with confidence intervals |
| Classification errors | Confusion matrix |
| Regression performance | Observed versus predicted scatter plot |
| Feature contributions | Horizontal importance plots |
| Ablation studies | Performance difference plots |

Avoid using bar charts when distributions, individual observations or uncertainty intervals provide more meaningful information.

Avoid using violin plots or density estimates that misleadingly imply continuous values for highly discrete scores.

### 7.7 Statistical information in figures

Where relevant, figures should include:

- Sample sizes.
- Individual observations.
- Median and interquartile range.
- Mean and standard deviation.
- Confidence intervals.
- Effect sizes.
- Statistical significance annotations.

Clearly specify which summary statistics and uncertainty measures are displayed.

Do not add significance annotations without a corresponding statistical test.

Do not treat repeated participant observations as independent samples when calculating confidence intervals.

### 7.8 Accessibility

- Do not rely exclusively on colour to distinguish categories.
- Use markers, line styles or direct labels when appropriate.
- Ensure sufficient contrast between categories.
- Avoid red-green-only comparisons.
- Verify readability in grayscale where practical.

### 7.9 Shared plotting module

The shared `src/plotting.py` module should provide reusable functions such as:

```python
set_plot_style()
get_scene_palette()
get_valence_palette()
get_model_palette()
add_panel_labels()
save_figure()
```

All plotting defaults should be defined centrally.

Any intentional change to the shared style must be documented and applied consistently to existing publication figures.

### 7.10 Figure export

Save every research figure in both formats:

- PNG — minimum 300 DPI.
- PDF — vector format for publication.

Use 600 DPI for raster figures requiring additional detail.

Display all figures within the notebook before saving.

Ensure that labels, legends and annotations are not clipped.

Use descriptive file names, for example:

```text
figure_01_empathy_distributions.png
figure_01_empathy_distributions.pdf
figure_02_participant_profiles.png
figure_02_participant_profiles.pdf
figure_03_cross_scene_correlations.png
figure_03_cross_scene_correlations.pdf
```

Never use screenshots of notebook figures as publication figures.

## 8. Output Management

All generated outputs must be saved under the repository-level `outputs/` directory.

Each notebook must have its own output directory matching its name.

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

### 10.3 Data leakage prevention

The following operations must be performed exclusively within the appropriate training partitions:

- Missing value imputation
- Scaling and normalisation
- Feature selection
- Class balancing
- Hyperparameter optimisation
- Threshold optimisation
- Probability calibration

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