# Thesis Manuscript

**Title:** An NLP-Based Complaint Classification System for Barangay Reporting with Human-in-the-Loop Learning  
**Authors:** Lawrence B. Gonzaga and Warren Dominic S. Badong  
**Institution:** Ateneo de Davao University, School of Arts and Sciences

## Active corpus

The active modeling release is the curated Davao City multi-platform corpus, `n = 600`, with `200 Valid`, `200 Suspicious`, and `200 Spam` records. The aligned cross-validation map contains 478 canonical groups. Labels are curated matrix reference labels, not independently verified annotations from barangay officials. Use only `Data Preparatory/Davao_Complaints_Matrix_Clean_Release_600.csv` and `Data Preparatory/Davao_CV_Group_Map_Clean_600.csv` for the documented experiments; the restricted master file is not part of this workflow.

## Reproducible environment

The pinned reference environment is Python `3.13.5`, scikit-learn `1.8.0`, pandas `3.0.2`, NumPy `2.4.4`, SciPy `1.17.1`, and joblib `1.5.3`. Install the project dependencies from the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -3.13 -m pip install -r Prototype\requirements.txt
```

The experiment uses `random_state=42`; the methodology chapter records the SHA-256 dataset digests and split protocol.

## Minimal experiment

From the repository root, run the end-to-end offline pipeline:

```powershell
py -3.13 experiments\run_pipeline.py
```

The script reads the clean release and aligned group map, runs the documented group-aware model comparisons and offline replay simulation, and writes its living report and production bundle under `experiments/`.

## Prototype API

The FastAPI application is `Prototype/main.py`. After installing requirements, start the local API in PowerShell:

```powershell
Set-Location Prototype
py -3.13 -m uvicorn main:app --reload
```

From the repository root, run the API workflow suite with:

```powershell
py -3.13 -m pytest -p no:cacheprovider Prototype
```

The recorded verification is **4 passed**. It covers API workflow behavior; it is not browser usability or field-deployment evidence. The prototype keeps `auto_discard=False` and retains the model prediction separately from reviewer labels and case status.

## Manuscript build

`main.tex` is the LaTeX root, `chapters/` contains Chapters 1--5, and `references.bib` contains the cited references. With MiKTeX or another LaTeX distribution providing `pdflatex` and `bibtex`, build from `Manuscript/` using the standard sequence `pdflatex main.tex`, `bibtex main`, then `pdflatex main.tex` twice.

## Repository

Project repository: [https://github.com/rencze/Thesis](https://github.com/rencze/Thesis)
