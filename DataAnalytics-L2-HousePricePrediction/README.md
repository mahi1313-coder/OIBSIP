# Level 2 - Task 1: Predicting House Prices with Linear Regression

**Oasis Infobyte SIP — Data Analytics Track**

## Objective
Linear Regression model predicting house price from area, rooms, age, and location, with full coefficient interpretation and Ridge/Lasso comparison.

## Tech Stack
Python, pandas, numpy, scikit-learn, matplotlib, seaborn (see `task1_house_prices.py` for the full list of imports).

## How to Run
```bash
pip install -r ../requirements.txt
python task1_house_prices.py
```
Outputs (charts, cleaned/raw CSVs, and a text log of all printed results) are written next to the script.

## Data Note
This task was completed in a sandboxed environment with no internet access to Kaggle/UCI, so
`task1_house_prices.py` generates a realistic **synthetic** dataset matching the real dataset's schema
described in the task card. To run on the real dataset, replace the `load_data()` function with
`pd.read_csv('your_downloaded_file.csv')` — every analysis/model step afterward is unchanged.

## Key Findings
- Linear Regression achieved R-squared ~0.93 on the test set.
- Waterfront location has the largest positive price impact; Rural has the largest negative impact.
- Residuals are randomly scattered -> linear model assumptions reasonably hold.

## Screenshots
See the `screenshots/` folder for all generated charts.
