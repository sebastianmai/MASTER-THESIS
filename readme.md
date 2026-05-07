# MASTER THESIS PROJECT SEBASTIAN MAI

This repository contains the code used for the thesis project. The code is designed to run inside a Docker container on a server, with the environment created from `environment.yml`. The project is only lightly refactored, so some functionality appears in more than one place.

### Docker Setup

```bash
docker-compose up --build
```

This builds the image and starts the container. During startup the entrypoint script updates and activates the conda environment defined in `environment.yml`. The first build can take a while because packages such as `torch` are large.

### File Overview

#### `main.py`

Main orchestration file for the classification pipeline. It connects the preprocessing code, data loading utilities, CNN models, sequence models, random forest baselines, and predictive experiments.

#### `CLASSIFICATION/single_point_classification.py`

Utilities for single-point behavioral classification with a 1D CNN. It contains the single-point dataset creation helpers, the Lightning data module, and the CNN model used for training and evaluation.

#### `CLASSIFICATION/sequence_data.py`

Sequence-based data preparation and modeling helpers. This module builds fixed windows from the signal data, assigns majority behavior labels, and provides both classical machine learning helpers and sequence-model training utilities.

#### `CLASSIFICATION/sequence_full_class.py`

Sequence classification module for fixed-length feature vectors. It contains the sequence data module, evaluation helpers, plotting helpers, and the feedforward network used for sequence classification.

#### `CLASSIFICATION/predictive_task.py`

Code for predictive classification experiments. It builds future-behavior datasets, converts signals into raw windows or engineered features, and provides train/test splitting for predictive models.

#### `CLASSIFICATION/feature_processing.py`

Shared feature-engineering and preprocessing functions used across the classification tasks. Mostly for the sequence-based full class and the predictive task. 

#### `UTILS/`

General helper utilities for loading data, CNN support functions, plotting, and feature calculation.

#### `PREPROCESSING/`

Signal preprocessing code, including step removal, signal quality checks, and alternative preprocessing methods.

#### `LOGS/`

Stored training logs and experiment outputs for the different model families.

#### `PLOTS/`

Saved figures created during preprocessing, model evaluation, and result analysis.

#### `DATA/`

Processed datasets used by the classification and predictive pipelines.

#### `STUDY/`

Saved Optuna studies and hyperparameter search results.

## HOW TO USE
We are not able to provide the full datasets as this is why we only provide exemplary ones. We disregard the single point classification as the data set is too large. We focus on the others. One for each

The general run command:

```bash
conda run -n pre python main.py
```

This runs the three scenarios:
- Random Forest for full class sequence based
- CNN for sequence-based fixed length
- CNN for predictive multiclass