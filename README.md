# OIBSIP — Oasis Infobyte SIP Submissions

**Track:** Data Analytics
**Intern:** Mahendra

This repository holds all task submissions for the Oasis Infobyte Data Analytics internship.
Each folder below follows the required `DataAnalytics-L{level}-{ProjectName}` naming convention
and contains: the Python source code, a `README.md`, generated output CSVs, and a `screenshots/`
folder with the charts produced by the analysis.

## Level 1
- [DataAnalytics-L1-EDARetailSales](./DataAnalytics-L1-EDARetailSales) — EDA on Retail Sales Data
- [DataAnalytics-L1-CustomerSegmentation](./DataAnalytics-L1-CustomerSegmentation) — Customer Segmentation Analysis
- [DataAnalytics-L1-CleaningData](./DataAnalytics-L1-CleaningData) — Cleaning Data
- [DataAnalytics-L1-SentimentAnalysis](./DataAnalytics-L1-SentimentAnalysis) — Sentiment Analysis

## Level 2
- [DataAnalytics-L2-HousePricePrediction](./DataAnalytics-L2-HousePricePrediction) — Predicting House Prices with Linear Regression
- [DataAnalytics-L2-WineQualityPrediction](./DataAnalytics-L2-WineQualityPrediction) — Wine Quality Prediction
- [DataAnalytics-L2-FraudDetection](./DataAnalytics-L2-FraudDetection) — Fraud Detection
- [DataAnalytics-L2-PlayStoreAnalysis](./DataAnalytics-L2-PlayStoreAnalysis) — Unveiling the Android App Market (Google Play Store)
- [DataAnalytics-L2-AutocompleteAutocorrect](./DataAnalytics-L2-AutocompleteAutocorrect) — Autocomplete and Autocorrect Data Analytics

## Note on Data
Each task was solved using a synthetic dataset generated in code (matching the schema of the
real Kaggle/UCI dataset suggested by the task card), since the development environment had no
internet access to download the originals. Every script's `load_data()` function can be swapped
for `pd.read_csv('real_file.csv')` to run unchanged on the real data.
