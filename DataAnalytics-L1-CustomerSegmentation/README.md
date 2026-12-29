# Level 1 - Task 2: Customer Segmentation Analysis

**Oasis Infobyte SIP — Data Analytics Track**

## Objective
RFM (Recency, Frequency, Monetary) feature engineering + K-Means clustering to segment e-commerce customers for targeted marketing.

## Tech Stack
Python, pandas, numpy, scikit-learn, matplotlib, seaborn (see `task2_segmentation.py` for the full list of imports).

## How to Run
```bash
pip install -r ../requirements.txt
python task2_segmentation.py
```
Outputs (charts, cleaned/raw CSVs, and a text log of all printed results) are written next to the script.

## Data Note
This task was completed in a sandboxed environment with no internet access to Kaggle/UCI, so
`task2_segmentation.py` generates a realistic **synthetic** dataset matching the real dataset's schema
described in the task card. To run on the real dataset, replace the `load_data()` function with
`pd.read_csv('your_downloaded_file.csv')` — every analysis/model step afterward is unchanged.

## Key Findings
- Elbow method identifies K=4 as a reasonable cluster count.
- Clusters map to business segments: Champions, At-Risk/Churned, Frequent-but-Low-Spend, Occasional.
- Each segment gets a distinct recommended marketing action (loyalty perks, win-back campaign, upsell, nurture).

## Screenshots
See the `screenshots/` folder for all generated charts.
