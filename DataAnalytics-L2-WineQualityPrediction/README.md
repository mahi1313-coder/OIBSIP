# Level 2 - Task 2: Wine Quality Prediction

**Oasis Infobyte SIP — Data Analytics Track**

## Objective
Compare Random Forest, SGD Classifier, and SVC in predicting wine quality (binned into low/medium/high) from physicochemical properties, addressing class imbalance.

## Tech Stack
Python, pandas, numpy, scikit-learn, matplotlib, seaborn (see `task2_wine_quality.py` for the full list of imports).

## How to Run
```bash
pip install -r ../requirements.txt
python task2_wine_quality.py
```
Outputs (charts, cleaned/raw CSVs, and a text log of all printed results) are written next to the script.

## Data Note
This task was completed in a sandboxed environment with no internet access to Kaggle/UCI, so
`task2_wine_quality.py` generates a realistic **synthetic** dataset matching the real dataset's schema
described in the task card. To run on the real dataset, replace the `load_data()` function with
`pd.read_csv('your_downloaded_file.csv')` — every analysis/model step afterward is unchanged.

## Key Findings
- Random Forest performed best (~72% accuracy) with the most balanced recall across classes.
- Alcohol content and volatile acidity are the two most important features.
- Raw quality scores were binned into 3 classes to counter severe class imbalance.

## Screenshots
See the `screenshots/` folder for all generated charts.
