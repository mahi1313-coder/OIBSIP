# Level 1 - Task 3: Cleaning Data

**Oasis Infobyte SIP — Data Analytics Track**

## Objective
Take a deliberately messy HR dataset (nulls, duplicates, inconsistent categories, mixed date formats, outliers) and systematically clean it, documenting every decision.

## Tech Stack
Python, pandas, numpy, scikit-learn, matplotlib, seaborn (see `task3_cleaning.py` for the full list of imports).

## How to Run
```bash
pip install -r ../requirements.txt
python task3_cleaning.py
```
Outputs (charts, cleaned/raw CSVs, and a text log of all printed results) are written next to the script.

## Data Note
This task was completed in a sandboxed environment with no internet access to Kaggle/UCI, so
`task3_cleaning.py` generates a realistic **synthetic** dataset matching the real dataset's schema
described in the task card. To run on the real dataset, replace the `load_data()` function with
`pd.read_csv('your_downloaded_file.csv')` — every analysis/model step afterward is unchanged.

## Key Findings
- 66 nulls and 30 duplicate rows identified and resolved.
- Gender/Department categories standardised; mixed date formats parsed into one dtype.
- 17 salary outliers detected via IQR and winsorized (capped) rather than dropped.

## Screenshots
See the `screenshots/` folder for all generated charts.
