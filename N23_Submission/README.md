# Group 23 – N23 ECG Multi-label Classification Submission

This package contains the presentation, research report, examination materials, and project source archive for Group 23's project, **Multi-label Classification of Cardiac Abnormalities from 12-lead ECG**.

## Package structure

- `Slides/`: presentation source (`.pptx`) and its PDF export.
- `Report/`: research report (`.docx`) and matching PDF export. Appendices R, S and T address FAIR, TRIPOD+AI and PROBAST+AI-inspired appraisal.
- `Test/`: Exam 1, Exam 2 and Exam 3 documents, with PDF versions.
- `Code/source/`: extracted project source, scripts, selected experiment artifacts, reports and application files.

## Research scope

The project separates Diagnostic 1D-CNN classification (five labels) from Rhythm Random Forest classification (twelve labels). The documented full-fold experiments use PTB-XL folds 1–8 for training, fold 9 for validation and fold 10 for testing. The Streamlit interface is a research prototype; a standalone desktop application and external clinical validation are not claimed as completed.

## Reproducibility and data

Raw PTB-XL waveform data are not included. Obtain the dataset from its official distribution and configure the local dataset path as described in the source README. Do not commit patient-level or identifiable data. Review each experiment's metadata and saved outputs before reusing metrics.

## Integrity

`PACKAGE_MANIFEST_SHA256.csv` records SHA-256 hashes for package files, excluding the manifest itself. These file hashes are not a Git commit SHA.
