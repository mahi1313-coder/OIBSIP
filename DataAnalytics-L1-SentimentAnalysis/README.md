# Level 1 - Task 4: Sentiment Analysis

**Oasis Infobyte SIP — Data Analytics Track**

## Objective
NLP binary/multi-class sentiment classifier (positive/negative/neutral) on product reviews using TF-IDF + Naive Bayes / Logistic Regression.

## Tech Stack
Python, pandas, numpy, scikit-learn, matplotlib, seaborn (see `task4_sentiment.py` for the full list of imports).

## How to Run
```bash
pip install -r ../requirements.txt
python task4_sentiment.py
```
Outputs (charts, cleaned/raw CSVs, and a text log of all printed results) are written next to the script.

## Data Note
This task was completed in a sandboxed environment with no internet access to Kaggle/UCI, so
`task4_sentiment.py` generates a realistic **synthetic** dataset matching the real dataset's schema
described in the task card. To run on the real dataset, replace the `load_data()` function with
`pd.read_csv('your_downloaded_file.csv')` — every analysis/model step afterward is unchanged.

## Key Findings
- Best model (Multinomial Naive Bayes) reached ~93% accuracy on held-out reviews.
- Misclassifications cluster around the neutral class, which shares vocabulary with both polar classes.
- WordClouds highlight distinct vocabulary for positive vs negative reviews.

## Screenshots
See the `screenshots/` folder for all generated charts.
