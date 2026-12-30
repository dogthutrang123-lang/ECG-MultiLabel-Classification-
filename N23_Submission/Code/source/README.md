# ECG Multi-label Classification (CNN 1D + Random Forest)

This repository contains the source code, scripts, tests, selected experiment outputs, and application entry point for the ECG multi-label classification project based on PTB-XL.

## Main components
- 1D CNN model training and inference.
- Random Forest feature-based classification.
- Signal processing, feature extraction, metrics, and explainability utilities.
- Streamlit-based interface (`app.py`) used as the current research/demo interface.

## Data not included
Raw PTB-XL waveform records and local datasets are not included. Download the dataset from its official source and configure the paths required by the project. Do not commit patient-level or identifiable data.

## Run
1. Create and activate a Python virtual environment (Python 3.11 is the project baseline).
2. Install dependencies from `requirements.txt`.
3. Configure local dataset paths and verify the patient-level data split before training.
4. Run `streamlit run app.py` after installing Streamlit and configuring the local data paths.

## Notes
Included model artifacts and metrics are historical experiment outputs, not a guarantee of performance in a new environment. Review experiment metadata and the split protocol before reporting results. The long-term target is a desktop application; Streamlit is currently a temporary research interface.
