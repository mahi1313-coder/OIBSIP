# Level 1 - Task 1: EDA on Retail Sales Data

**Oasis Infobyte SIP — Data Analytics Track**

## Objective
Exploratory Data Analysis on a retail sales dataset to uncover sales trends, customer demographics, and top-performing products/categories.

## Tech Stack
Python, pandas, numpy, scikit-learn, matplotlib, seaborn (see `task1_eda_retail.py` for the full list of imports).

## How to Run
```bash
pip install -r ../requirements.txt
python task1_eda_retail.py
```
Outputs (charts, cleaned/raw CSVs, and a text log of all printed results) are written next to the script.

## Data Note
This task was completed in a sandboxed environment with no internet access to Kaggle/UCI, so
`task1_eda_retail.py` generates a realistic **synthetic** dataset matching the real dataset's schema
described in the task card. To run on the real dataset, replace the `load_data()` function with
`pd.read_csv('your_downloaded_file.csv')` — every analysis/model step afterward is unchanged.

## Key Findings
- Sales peak in the Oct-Dec festive season (~1.4x normal months).
- Electronics is the top revenue category overall; the South region outperforms on nearly every category.
- Customer age and unit price show negligible correlation with order size.

## Screenshots
See the `screenshots/` folder for all generated charts.
