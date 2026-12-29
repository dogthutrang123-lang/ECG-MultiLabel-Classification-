# ECG Multi-label Classification Platform

A research platform for multi-label classification of 12-lead electrocardiograms (ECG) using the PTB-XL dataset. This project explores ECG signal processing, deep learning, machine learning, model evaluation, and explainable AI.

> **Project status:** The current application is a Streamlit research and demonstration interface (`app.py`). A standalone desktop application is the intended long-term product. This repository is not yet a completed desktop software release.

> **Research disclaimer:** This project is an academic research prototype. It is not a medical device and must not be used for clinical diagnosis, treatment, or patient-care decisions.

---

## Table of Contents

1. Project Overview
2. Classification Tasks
3. Methods and Technical Approach
4. Repository Structure
5. Dataset Setup
6. Installation
7. Run the Application
8. Training and Evaluation
9. Existing Experiment Artifacts
10. Testing and Validation
11. Reproducibility and Data Leakage Prevention
12. Limitations and Future Development
13. Contributing
14. License and Dataset Citation

---

## 1. Project Overview

This project investigates multi-label ECG classification through two complementary approaches.

### 1.1. CNN 1D

A one-dimensional Convolutional Neural Network learns temporal representations directly from preprocessed ECG signals.

Main objectives:

- Learn patterns from 12-lead ECG signals.
- Perform multi-label classification.
- Evaluate model performance using multiple metrics.
- Support explainability analysis.

### 1.2. Random Forest

Random Forest uses handcrafted ECG features extracted from signal and rhythm information.

Main objectives:

- Extract statistical and frequency-domain features.
- Analyze rhythm-related characteristics.
- Perform multi-label classification.
- Evaluate feature importance and model predictions.

### 1.3. General Workflow

```text
PTB-XL Dataset
      |
      v
Data Loading and Metadata Processing
      |
      v
ECG Signal Preprocessing
      |
      +-------------------------+
      |                         |
      v                         v
   CNN 1D                 Feature Extraction
      |                         |
      v                         v
 Prediction                Random Forest
      |                         |
      +------------+------------+
                   |
                   v
           Model Evaluation
                   |
                   v
          Explainable AI (XAI)
                   |
                   v
          Results and Visualization
```

---

## 2. Classification Tasks

The project supports two classification modes.

### 2.1. Diagnostic Classification

The diagnostic task uses five high-level diagnostic groups:

| Label | Description |
|---|---|
| `NORM` | Normal ECG |
| `MI` | Myocardial infarction |
| `STTC` | ST/T change |
| `CD` | Conduction disturbance |
| `HYP` | Hypertrophy |

One ECG recording may be associated with more than one diagnostic group.

### 2.2. Rhythm Classification

The rhythm task uses 12 labels:

`SR`, `AFIB`, `STACH`, `SARRH`, `SBRAD`, `PACE`, `SVARR`, `BIGU`, `AFLT`, `SVTAC`, `PSVT`, `TRIGU`.

Label mappings are implemented in `src/data.py`. Refer to the PTB-XL metadata and implementation when interpreting individual labels.

---

## 3. Methods and Technical Approach

### 3.1. ECG Signal Preprocessing

The saved experiment metadata documents the following configuration:

| Parameter | Configuration |
|---|---|
| Sampling frequency | 100 Hz |
| Filter | Butterworth band-pass |
| Lower cutoff | 0.5 Hz |
| Upper cutoff | 45 Hz |
| Filtering | Zero-phase filtering |
| Notch filter | 50 Hz configuration for 500 Hz recordings |

The saved 100 Hz experiment metadata does not configure a 50 Hz notch filter.

CNN normalization uses per-lead mean and standard deviation fitted on filtered training records only.

Implementation: `src/signal.py`.

### 3.2. CNN 1D

The saved diagnostic CNN experiment documents:

- Multi-label classification using `BCEWithLogitsLoss`.
- Adam optimizer.
- Validation-loss-based learning-rate scheduling.
- Early stopping.
- Per-label thresholds selected using validation data.

Relevant modules include:

- `src/models.py`
- `src/predict.py`
- `src/metrics.py`

### 3.3. Random Forest

The saved rhythm Random Forest experiment documents 111 extracted features, including statistical and frequency-domain features from the 12 leads and rhythm-related features from lead II.

Relevant modules:

- `src/features.py`
- `src/models.py`
- `src/train_rhythm.py`

### 3.4. Explainable AI

Explainability utilities are provided in:

- `src/xai.py`
- `src/xai_rf.py`
- `src/xai_rf_permutation.py`

Additional scripts and tests support CNN and Random Forest explainability.

---

## 4. Repository Structure

The repository contains the following main components:

```text
ECG-MultiLabel-Classification/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── metrics.py
│   ├── models.py
│   ├── predict.py
│   ├── signal.py
│   ├── train_rhythm.py
│   ├── xai.py
│   ├── xai_rf.py
│   ├── xai_rf_permutation.py
│   ├── check_all_rf_features.py
│   ├── test_metrics.py
│   └── test_rpeak.py
│
├── scripts/
│   ├── build_label_matrices.py
│   ├── check_build_labels.py
│   ├── check_confidence.py
│   ├── check_ecg_500.py
│   ├── check_ecg_signals.py
│   ├── validate_ecg_batch.py
│   └── visualize_ecg_filter.py
│
├── artifacts/
│   ├── cnn1d_20261214_133924_418e73/
│   └── random_forest_20261214_141503_72b6d2/
│
├── reports/
│   ├── ECG_1_comparison_100Hz.png
│   └── ecg_batch_validation.csv
│
├── test_*.py
├── analyze_*.py
├── audit_*.py
├── check_*.py
├── inspect_*.py
├── compare_*.py
└── Other research and validation scripts
```

The repository contains 23 root-level test files.

The tree focuses on the main application, core modules, selected experiment outputs, and research utilities rather than listing every individual analysis script.

---

## 5. Dataset Setup

### 5.1. PTB-XL Dataset

This project uses the PTB-XL ECG dataset.

Official dataset page:

https://physionet.org/content/ptb-xl/

Download the dataset from PhysioNet and follow its license, access conditions, and citation requirements.

### 5.2. Expected Dataset Structure

The application expects a PTB-XL directory containing at least:

```text
data/
├── ptbxl_database.csv
├── scp_statements.csv
├── records100/
└── records500/
```

Keep the original waveform directory hierarchy supplied with PTB-XL. Do not flatten or rename waveform files unless the data-loading code is updated accordingly.

### 5.3. Dataset Path

By default, `app.py` looks for a folder named `data` in the project root. The application also allows another PTB-XL directory path to be specified through its interface.

**Important:** The original PTB-XL waveform dataset is not included in this repository. Users must download it separately.

---

## 6. Installation

### 6.1. Requirements

- Python 3.11 is the documented baseline.
- Git.
- A compatible operating system.
- PTB-XL dataset for data-dependent operations.

Dependencies are declared in `requirements.txt`.

| Package | Purpose |
|---|---|
| Streamlit | Research application interface |
| NumPy | Numerical computation |
| pandas | Data processing |
| SciPy | Signal processing |
| WFDB | ECG waveform and database access |
| NeuroKit2 | Physiological signal processing |
| scikit-learn | Machine learning |
| PyTorch | CNN 1D |
| Plotly | Interactive visualization |
| Matplotlib | Plotting |
| Statsmodels | Statistical analysis |

### 6.2. Clone the Repository

```bash
git clone https://github.com/dogthutrang123-lang/ECG-MultiLabel-Classification-.git
cd ECG-MultiLabel-Classification-
```

### 6.3. Create a Virtual Environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 6.4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If installation fails, check Python compatibility and the availability of compatible PyTorch and scientific Python package versions for your operating system.

---

## 7. Run the Application

The current research interface is implemented in `app.py` using Streamlit.

From the project root, activate the virtual environment and run:

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in a web browser.

If the PTB-XL dataset is missing or its path is incorrect, the application may display a dataset-loading error. This is expected when the dataset has not been downloaded and configured.

### Application Status

The current Streamlit interface is used for research workflow testing and demonstration. A standalone desktop application is the intended long-term development direction.

---

## 8. Training and Evaluation

The repository contains training, analysis, calibration, and validation utilities.

Core modules:

| Module | Responsibility |
|---|---|
| `src/data.py` | Metadata, labels, data loading and splitting |
| `src/signal.py` | ECG signal preprocessing |
| `src/features.py` | Feature extraction |
| `src/models.py` | Model utilities |
| `src/train_rhythm.py` | Rhythm training utilities |
| `src/predict.py` | Prediction utilities |
| `src/metrics.py` | Evaluation metrics |

Root-level scripts include experiment-specific analysis, auditing, calibration, and validation utilities.

Before executing a script:

1. Read its source code.
2. Check its dataset path and configuration.
3. Confirm expected input files and model artifacts.
4. Verify task mode and label definitions.
5. Check whether it uses training, validation, or test data.

Do not assume that all root-level scripts form one automatic training pipeline. Some are standalone research and debugging utilities.

---

## 9. Existing Experiment Artifacts

Selected experiment outputs are included in `artifacts/`.

### 9.1. CNN 1D Diagnostic Experiment

Directory:

`artifacts/cnn1d_20261214_133924_418e73/`

The experiment metadata documents:

- Task: Diagnostic classification.
- Number of labels: 5.
- Labels: `NORM`, `MI`, `STTC`, `CD`, `HYP`.
- Sampling frequency: 100 Hz.
- Training records used: 100.
- Training records available: 17,084.
- Validation records: 2,146.
- Test records: 2,158.

### 9.2. Random Forest Rhythm Experiment

Directory:

`artifacts/random_forest_20261214_141503_72b6d2/`

The experiment metadata documents:

- Task: Rhythm classification.
- Number of labels: 12.
- Training records used: 100.
- Training records available: 16,832.
- Validation records: 2,100.
- Test records: 2,098.
- Extracted feature count: 111.

### 9.3. Artifact File Descriptions

| File | Description |
|---|---|
| `experiment_metadata.json` | Experiment configuration and split information |
| `metrics.json` | Overall evaluation metrics |
| `per_label_metrics.csv` | Metrics for individual labels |
| `training_history.json` | CNN training history, when available |
| `feature_importance.csv` | Random Forest feature importance, when available |
| `model.pt` | Saved PyTorch model |
| `model.pkl` | Saved Random Forest model |
| `test_predictions.npz` | Saved prediction arrays |

These artifacts represent specific historical experiments. The saved examples used a training limit of 100 records. They should not be presented as final performance results from fully trained models.

Always inspect `experiment_metadata.json` before using a saved model or interpreting its predictions.

---

## 10. Testing and Validation

The repository includes 23 root-level test files and additional validation utilities.

Test coverage includes:

- Data split integrity.
- Patient-level leakage checks.
- CNN components and training.
- Feature extraction.
- Random Forest inputs and integration.
- Metrics and prediction outputs.
- CNN explainability.
- Random Forest explainability.
- Rhythm classification utilities.

Examples of individual test scripts:

```bash
python test_metrics.py
python test_features.py
python test_split_integrity.py
```

These are examples only. Some tests require PTB-XL data, cached features, or saved model artifacts. Check each test source for prerequisites before execution.

---

## 11. Reproducibility and Data Leakage Prevention

Patient-level data separation is important in ECG machine learning because multiple recordings from the same patient must not be distributed across training and evaluation partitions.

The saved experiment metadata documents this PTB-XL `strat_fold` policy:

| Dataset partition | PTB-XL folds |
|---|---|
| Training | 1–8 |
| Validation | 9 |
| Test | 10 |

Threshold selection is documented as validation-set-only in the included experiment metadata. The test set should remain reserved for final evaluation.

For each new experiment, record:

- Dataset version.
- Sampling frequency.
- Patient-level split policy.
- Training, validation, and test folds.
- Random seed.
- Preprocessing configuration.
- Feature configuration.
- Model architecture and parameters.
- Dependency versions.
- Evaluation metrics.

The included metadata documents the saved experiments. Each new or external script should still be checked independently to verify that it follows the same split policy.

---

## 12. Limitations and Future Development

### Current Limitations

- The full PTB-XL waveform dataset is not bundled with the repository.
- Some scripts require local configuration and additional files.
- Saved artifacts represent specific historical experiments and training limits.
- Some rhythm labels have very few positive training examples in the saved experiment.
- Dependency compatibility depends on Python, operating system, and package versions.
- The current application is a Streamlit research interface rather than a standalone desktop application.
- Models and outputs have not been clinically validated.

### Future Development

Planned directions include:

- Improving data-loading and preprocessing reliability.
- Expanding model training and evaluation.
- Improving multi-label classification performance.
- Extending explainability and visualization.
- Strengthening automated testing.
- Developing a standalone desktop application.

---

## 13. Contributing

When modifying the project:

1. Keep label definitions consistent across data loading, training, and prediction.
2. Preserve patient-level separation.
3. Avoid data leakage during preprocessing and model selection.
4. Record experiment configurations and random seeds.
5. Add or update tests when changing core modules.
6. Keep dependencies documented in `requirements.txt`.
7. Do not upload private patient data, credentials, local virtual environments, or raw datasets.

---

## 14. License and Dataset Citation

### Code License

No `LICENSE` file is currently included in this repository. Do not assume that the project code is freely reusable or redistribute it under an unverified license.

An appropriate license should be added if reuse permissions are intended.

### PTB-XL Dataset Citation

This project uses the PTB-XL ECG dataset.

Please consult the official PhysioNet page for the original publication, citation format, dataset license, and access conditions:

https://physionet.org/content/ptb-xl/

---

**Project:** ECG Multi-label Classification Platform  
**Dataset:** PTB-XL  
**Current interface:** Streamlit  
**Models:** CNN 1D and Random Forest  
**Research focus:** Multi-label ECG classification and explainable AI