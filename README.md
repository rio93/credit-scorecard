# Credit Scorecard Development Platform

A professional Dash application for developing, auditing, and exporting credit scorecards.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed by Dash, usually `http://127.0.0.1:8050`.

## Main Workflow

1. Upload CSV or Excel data.
2. Select the binary target and variable candidates.
3. Choose Train/Test/Validation split percentages. Stratified sampling preserves target bad-rate across all datasets.
4. Auto-bin or manually edit each parent variable. Train boundaries are applied synchronously to Test and Validation.
5. Create optional nested child-variable interactions inside a selected parent bin.
6. Fit the statsmodels Logistic Regression on WoE-transformed features.
7. Review VIF, coefficient signs, Train/Test/Validation AUC, Gini, and KS.
8. Export the scorecard to Excel or generate an HTML/PDF audit report.

Missing values are retained as an explicit `Missing` category for every variable.
