#!/bin/bash
set -e
for dir in \
  "DataAnalytics-L1-EDARetailSales:task1_eda_retail.py" \
  "DataAnalytics-L1-CustomerSegmentation:task2_segmentation.py" \
  "DataAnalytics-L1-CleaningData:task3_cleaning.py" \
  "DataAnalytics-L1-SentimentAnalysis:task4_sentiment.py" \
  "DataAnalytics-L2-HousePricePrediction:task1_house_prices.py" \
  "DataAnalytics-L2-WineQualityPrediction:task2_wine_quality.py" \
  "DataAnalytics-L2-FraudDetection:task3_fraud.py" \
  "DataAnalytics-L2-PlayStoreAnalysis:task4_playstore.py" \
  "DataAnalytics-L2-AutocompleteAutocorrect:task5_autocomplete.py"
do
  folder="${dir%%:*}"
  script="${dir##*:}"
  echo "=== Running $folder ==="
  cd "$folder"
  mkdir -p outputs
  python3 "$script"
  cd ..
done
echo "ALL 9 TASKS COMPLETE"
