# State-Empathy-EmteqVR

This project studies participant-independent prediction of state empathy from wearable sensor features and evaluates the added value of predicted binary Valence.

## Machine learning notebooks

- **07 · Baseline models** contains all sensor-only phases.
- **08 · Three-stage model** contains the equivalent predicted-Valence phases and matched comparisons.
- **09 · Results analysis** is reserved for final analysis of completed results.

Use Python 3.12 with the local dataset, Valence export and archived experiment artifacts. The fitted configurations record the full environment. The common dependencies include scikit-learn 1.8.0, XGBoost 3.2.0, CatBoost 1.2.10 and PyYAML 6.0.3. XGBoost on macOS uses the OpenMP runtime.

From the repository root:

    python -m src.ml.experiment_runner --config configs/class_balancing_experiments.yaml --experiment E01 --smoke
    python -m src.ml.experiment_runner --config configs/class_balancing_experiments.yaml --experiment E01 --workers 6
    python -m src.ml.experiment_runner --config configs/class_balancing_experiments.yaml --experiment E02 --smoke
    python -m src.ml.experiment_runner --config configs/class_balancing_experiments.yaml --experiment E02 --workers 6
    python -m pytest -q

E02 checks the completed E01 phase before running its matched configurations. Both notebooks can also execute their own phase and read verified checkpoints. Set EMPATHY_WORKERS for local parallel fitting in the notebooks.

## Output paths

Each notebook writes under outputs/<notebook_name>. Figures, tables and metadata use descriptive phase subdirectories. Raw experiment files use experiments/initial_experiments/E01 or E02 for archived fits and experiments/class_balancing/E01 or E02 for the new phase. Each group contains configurations, metrics, predictions and training_metadata. The original split manifest remains in outputs/07_baseline_models/splits. The exact target and its audit are under tables/target_integrity and metadata/target_integrity in Notebook 07’s outputs.

The initial experiment plans are configs/baseline_experiments.yaml and configs/three_stage_experiments.yaml. The runner verifies and reuses the completed archives. The archive_inventory.json files record the old and new relative paths and SHA-256 fingerprints. Historical notebook source cells are retained alongside the initial phase metadata. Participant-level data and artifacts remain in ignored local paths.
