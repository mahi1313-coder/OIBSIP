# Level 2 - Task 4: Unveiling the Android App Market (Google Play Store)

**Oasis Infobyte SIP — Data Analytics Track**

## Objective
Clean messy Play Store data (Installs/Size/Price as strings), analyse category/rating/pricing trends, and run sentiment analysis on user reviews.

## Tech Stack
Python, pandas, numpy, scikit-learn, matplotlib, seaborn (see `task4_playstore.py` for the full list of imports).

## How to Run
```bash
pip install -r ../requirements.txt
python task4_playstore.py
```
Outputs (charts, cleaned/raw CSVs, and a text log of all printed results) are written next to the script.

## Data Note
This task was completed in a sandboxed environment with no internet access to Kaggle/UCI, so
`task4_playstore.py` generates a realistic **synthetic** dataset matching the real dataset's schema
described in the task card. To run on the real dataset, replace the `load_data()` function with
`pd.read_csv('your_downloaded_file.csv')` — every analysis/model step afterward is unchanged.

## Key Findings
- GAME is the most saturated category; FINANCE is the least saturated.
- App size shows only a weak correlation with install count.
- Sentiment-by-category breakdown highlights where new entrants could differentiate on reliability.

## Screenshots
See the `screenshots/` folder for all generated charts.
