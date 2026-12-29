# ECG Multi-label Classification Platform

Research project for multi-label classification of 12-lead electrocardiogram (ECG) recordings using the **PTB-XL** dataset. This repository contains a Streamlit research interface, signal-processing utilities, CNN 1D and Random Forest pipelines, explainability modules, experiment artifacts, validation scripts, and tests.

> **Project status:** Streamlit (`app.py`) is the current research/demo interface. The intended long-term product is a desktop application; this repository is not yet a completed standalone desktop release.

> **Research-use disclaimer:** This software is an academic/research prototype. It is not a medical device and must not be used to diagnose, treat, or make clinical decisions about patients.

---

## Contents

- [Project overview](#project-overview)
- [Classification tasks](#classification-tasks)
- [Methods and processing](#methods-and-processing)
- [Repository structure](#repository-structure)
- [Dataset setup](#dataset-setup)
- [Installation](#installation)
- [Run the application](#run-the-application)
- [Training and evaluation](#training-and-evaluation)
- [Existing experiment artifacts](#existing-experiment-artifacts)
- [Testing and validation utilities](#testing-and-validation-utilities)
- [Reproducibility and data leakage](#reproducibility-and-data-leakage)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)

## Project overview

The project explores multi-label ECG classification through two complementary approaches:

1. **1D Convolutional Neural Network (CNN 1D):** learns representations directly from preprocessed ECG signals.
2. **Random Forest (RF):** uses handcrafted signal and rhythm-related features for label-wise classification.

The application provides modules for dataset analysis, ECG signal viewing, model training, evaluation, prediction, and methodology review.

## Classification tasks

The application provides two task modes.

### Diagnostic classification

The diagnostic task uses five high-level diagnostic groups:

| Label | Meaning |
|---|---|
| `NORM` | Normal ECG |
| `MI` | Myocardial infarction |
| `STTC` | ST/T change |
| `CD` | Conduction disturbance |
| `HYP` | Hypertrophy |

### Rhythm classification

The rhythm task uses these 12 labels:

`SR`, `AFIB`, `STACH`, `SARRH`, `SBRAD`, `PACE`, `SVARR`, `BIGU`, `AFLT`, `SVTAC`, `PSVT`, `TRIGU`.

Label definitions and mappings are implemented in `src/data.py`. Refer to that file and the PTB-XL metadata when interpreting individual labels.

## Methods and processing

### ECG signal processing

The experiment metadata included in this repository records the following preprocessing configuration:

- Sampling rate used by the saved experiments: **100 Hz**.
- Butterworth band-pass filtering: **0.5–45 Hz**.
- Zero-phase filtering is enabled.
- A 50 Hz notch filter is configured for 500 Hz recordings; the saved 100 Hz experiment metadata does not configure a notch filter.
- CNN normalization uses per-lead mean and standard deviation fitted on filtered training records only.

The signal-processing implementation is in `src/signal.py`.

### CNN 1D

CNN model and training components are implemented in `src/models.py` and related training utilities. The saved diagnostic CNN experiment uses:

- Multi-label binary classification with `BCEWithLogitsLoss`.
- Adam optimizer.
- Validation-loss-based learning-rate scheduling and early stopping.
- Per-label thresholds selected using the validation set.

### Random Forest

The Random Forest pipeline uses extracted ECG features. The saved rhythm RF experiment metadata describes 111 features, including statistical and frequency-band features from the 12 leads and rhythm-related features from lead II.

Feature extraction is implemented in `src/features.py`; model and training utilities are in `src/models.py` and `src/train_rhythm.py`.

### Explainability

Explainability utilities are provided in:

- `src/xai.py`
- `src/xai_rf.py`
- `src/xai_rf_permutation.py`

The repository also contains dedicated scripts and tests for CNN and Random Forest explainability. Check each script before running it because some require trained artifacts and the local PTB-XL dataset.

## Repository structure

```text
ECG-MultiLabel-Classification/
├── app.py                         # Streamlit research/demo application
├── start_ecg.bat                  # Windows launch helper
├── requirements.txt               # Python dependencies
├── .gitignore
├── README.md
│
├── src/                           # Core project modules
│   ├── data.py                    # Metadata, labels, data loading and splitting
│   ├── signal.py                  # ECG signal preprocessing
│   ├── features.py                # Handcrafted feature extraction
│   ├── models.py                  # CNN and Random Forest model utilities
│   ├── predict.py                 # Model loading and prediction
│   ├── metrics.py                 # Evaluation metrics
│   ├── xai.py                     # CNN explainability
│   ├── xai_rf.py                  # Random Forest explainability
│   ├── xai_rf_permutation.py      # Permutation-based explainability
│   └── train_rhythm.py            # Rhythm training utilities
│
├── scripts/                       # Dataset building, checks and visualization
├── artifacts/                     # Saved experiment outputs and model files
│   ├── cnn1d_.../
│   └── random_forest_.../
│
├── reports/                       # Selected validation outputs and figures
│
├── test_*.py                      # Tests and integration checks
├── check_*.py                     # Data/model integrity checks
├── inspect_*.py                   # Inspection and debugging utilities
├── analyze_*.py                   # Experiment analysis utilities
└── run_*.py                       # Experiment launch scripts
```

Some root-level scripts are research, debugging, inspection, or experiment-specific utilities rather than part of the normal application startup flow.

## Dataset setup

### 1. Obtain PTB-XL

Download PTB-XL from its official PhysioNet project page:

- [PTB-XL on PhysioNet](https://physionet.org/content/ptb-xl/)

Follow the dataset's license, citation requirements, and access conditions.

### 2. Arrange the local dataset

The application expects a PTB-XL directory containing at least:

```text
data/
├── ptbxl_database.csv
├── scp_statements.csv
├── records100/
└── records500/
```

The waveform folders should retain the directory hierarchy supplied with PTB-XL. Do not flatten or rename waveform files unless you also update the data-loading code.

### 3. Configure the data path

By default, `app.py` looks for a folder named `data` in the project root. You can also enter another PTB-XL folder path in the application's sidebar.

Raw ECG records and the full PTB-XL dataset are **not included** in this repository.

## Installation

### Requirements

- Windows, Linux, or macOS.
- Python environment compatible with the package versions in `requirements.txt`.
- Git, if cloning the repository.
- PTB-XL dataset downloaded separately for data-dependent functions.

The dependency file currently specifies minimum versions for Streamlit, NumPy, pandas, SciPy, scikit-learn, Plotly, WFDB, and PyTorch. Compatibility can vary by operating system, Python version, and available PyTorch wheels.

### 1. Clone the repository

```bash
git clone https://github.com/dogthutrang123-lang/ECG-MultiLabel-Classification-.git
cd ECG-MultiLabel-Classification-
```

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If installation fails, check that your Python version and operating system are supported by the installed PyTorch and scientific Python packages. Not every package version is available for every Python release.

## Run the application

From the repository root, with the virtual environment activated:

```bash
streamlit run app.py
```

Then open the local URL printed in the terminal by Streamlit.

On Windows, `start_ecg.bat` is also provided as a launch helper. Review the batch file and confirm its Python environment and paths before using it.

### Application modules

The sidebar in `app.py` provides these modules:

- **Dashboard**
- **Dataset analysis**
- **ECG signal viewer**
- **Model training**
- **Evaluation**
- **ECG prediction**
- **Methodology**

Choose the PTB-XL directory and the required task mode in the sidebar. Data-dependent pages require the dataset to be installed and correctly structured.

## Training and evaluation

The repository contains experiment entry points such as:

- `run_rf_diagnostic_v1.py`
- `run_rf_diagnostic_v2.py`
- `run_rf_rhythm_v1.py`
- `calibrate_cnn_rhythm.py`

There are also analysis and validation scripts at the repository root and under `scripts/`.

These scripts may use different task modes, sample limits, model artifacts, or assumptions about local data paths. **Read the relevant script before running it** and confirm its arguments and configuration. Do not run every script as if it were a single sequential pipeline.

The application also includes model-training controls. For repeatable experiments, record the dataset version, split policy, random seed, model configuration, and dependency versions alongside each result.

## Existing experiment artifacts

Selected historical experiment outputs are stored in `artifacts/`.

Each experiment directory may contain:

| File | Purpose |
|---|---|
| `experiment_metadata.json` | Task, labels, preprocessing, split policy and training configuration |
| `metrics.json` | Overall evaluation metrics |
| `per_label_metrics.csv` | Metrics for individual labels |
| `training_history.json` | CNN training history, when available |
| `feature_importance.csv` | Random Forest feature importance, when available |
| `model.pt` | Saved PyTorch model, when available |
| `model.pkl` | Saved Random Forest model, when available |
| `test_predictions.npz` | Saved prediction arrays, when available |

The included metadata shows that the saved example CNN diagnostic experiment and RF rhythm experiment each used a training limit of 100 records. These artifacts are useful for inspecting the pipeline and output format; they should not be presented as evidence of final, fully trained model performance.

Before using an artifact, inspect its `experiment_metadata.json` and verify that it matches the intended task, label order, preprocessing configuration, and feature version.

## Testing and validation utilities

The repository includes test and diagnostic scripts covering:

- Data split integrity and patient leakage checks.
- ECG signal and feature extraction.
- CNN components and training.
- Random Forest inputs, features, and integration.
- Metrics and prediction outputs.
- CNN and Random Forest explainability.

Examples:

```bash
python test_metrics.py
python test_features.py
python test_split_integrity.py
```

These are examples only. Some tests require PTB-XL data, cached features, or saved model artifacts. Run tests individually and inspect their source for prerequisites.

## Reproducibility and data leakage

The saved experiment metadata documents this patient-level split policy using PTB-XL `strat_fold`:

| Partition | PTB-XL folds |
|---|---|
| Training | 1–8 |
| Validation | 9 |
| Test | 10 |

Threshold selection is documented as validation-set-only in the included experiment metadata. The test set should remain reserved for final evaluation and must not be used to tune thresholds, select features, or make model decisions.

Always verify the split implementation and patient identifiers before reporting results. The metadata describes the included saved experiments; it does not automatically prove that every external or newly run script follows the same protocol.

## Limitations

- The full PTB-XL waveform dataset is not bundled with this repository.
- Some scripts are experiment-specific or intended for debugging and may need local configuration.
- Saved artifacts represent particular historical runs and training limits, not guaranteed performance.
- Dependency compatibility depends on the local Python version, operating system, and package availability.
- Streamlit is a temporary research/demo interface; a standalone desktop application is a future development target.
- Outputs are not clinically validated and must not be used for patient-care decisions.

## Contributing

For changes to the research pipeline:

1. Keep preprocessing and label definitions consistent across training, validation, and inference.
2. Preserve patient-level separation between training, validation, and test sets.
3. Record experiment configuration and random seeds.
4. Add or update tests when changing data processing, features, models, or metrics.
5. Do not upload private patient data, credentials, local environment folders, or large raw datasets.

## License

No license file is currently included in this repository. Unless a license is added, the repository's code should not be assumed to be open source or freely reusable. Add an appropriate `LICENSE` file before granting reuse permissions.

## Acknowledgements

This project uses the PTB-XL ECG dataset. Please cite the dataset's original publication and follow the citation guidance on its [PhysioNet page](https://physionet.org/content/ptb-xl/).
