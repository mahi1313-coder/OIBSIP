# Level 2 - Task 3: Fraud Detection

**Oasis Infobyte SIP — Data Analytics Track**

## Objective
Detect fraudulent transactions in a ~0.6%-fraud imbalanced dataset using SMOTE oversampling, Logistic Regression and Random Forest, evaluated via AUC-ROC.

## Tech Stack
Python, pandas, numpy, scikit-learn, matplotlib, seaborn (see `task3_fraud.py` for the full list of imports).

## How to Run
```bash
pip install -r ../requirements.txt
python task3_fraud.py
```
Outputs (charts, cleaned/raw CSVs, and a text log of all printed results) are written next to the script.

## Data Note
This task was completed in a sandboxed environment with no internet access to Kaggle/UCI, so
`task3_fraud.py` generates a realistic **synthetic** dataset matching the real dataset's schema
described in the task card. To run on the real dataset, replace the `load_data()` function with
`pd.read_csv('your_downloaded_file.csv')` — every analysis/model step afterward is unchanged.

## Key Findings
- A model predicting 'always legit' would score 99.4% accuracy while catching zero fraud -- accuracy is a misleading metric here.
- SMOTE applied to the training set only; Random Forest reached AUC-ROC ~0.92.
- Discusses the precision/recall trade-off and a streaming architecture for scaling to 1M tx/hour.

## Screenshots
See the `screenshots/` folder for all generated charts.
