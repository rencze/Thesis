# Barangay complaint classification

Reproduce the controlled synthetic text-classification experiment. The input is 24,000 synthetic complaint narratives with predefined train, validation and test assignments. Labels describe textual reporting intent. Incident truth and complainant identity were not independently verified.

## Installation and minimal example (Windows PowerShell)

Use Python 3.13.5. From a writable directory:

    git clone https://github.com/rencze/Thesis
    cd Thesis
    python -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt
    .\.venv\Scripts\python example.py

The example fits 90 training rows to check the installation. It does not report benchmark performance.

## Reproduce the experiment

    .\.venv\Scripts\python train_models.py
    .\.venv\Scripts\python training_grid.py

The first command fits the two fixed models, saves model bundles, predictions, class metrics, paired McNemar comparison, charts and an environment summary under models/, results/, figures/ and reports/. The second command runs a separate training-only grouped sensitivity analysis. Run in a fresh checkout to preserve prior outputs. No GPU or website account is required.

## Data and interpretation

The input is dataset/Barangay_Complaint_Dataset.csv, SHA-256 432eec75a32df2d5db4c20efd7c9d703360b7fcc19cf9a610d123370ed581c58. Use complaint_text as input and label as the target. Both models use the same word unigram/bigram vocabulary fitted only on training text. The 19,200/2,400/2,400 split is disjoint by scenario group and family ID. Class and language balance is designed; authentic resident performance and improvements from human-feedback retraining remain unevaluated.
