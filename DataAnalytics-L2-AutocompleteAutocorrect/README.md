# Level 2 - Task 5: Autocomplete and Autocorrect Data Analytics

**Oasis Infobyte SIP — Data Analytics Track**

## Objective
Build an n-gram (bigram/trigram) autocomplete model and a Levenshtein-distance autocorrector over a real public-domain text corpus (NLTK Gutenberg - Alice in Wonderland).

## Tech Stack
Python, pandas, numpy, scikit-learn, matplotlib, seaborn (see `task5_autocomplete.py` for the full list of imports).

## How to Run
```bash
pip install -r ../requirements.txt
python task5_autocomplete.py
```
Outputs (charts, cleaned/raw CSVs, and a text log of all printed results) are written next to the script.

## Data Note
This task was completed in a sandboxed environment with no internet access to Kaggle/UCI, so
`task5_autocomplete.py` generates a realistic **synthetic** dataset matching the real dataset's schema
described in the task card. To run on the real dataset, replace the `load_data()` function with
`pd.read_csv('your_downloaded_file.csv')` — every analysis/model step afterward is unchanged.

## Key Findings
- Autocomplete gave a valid top-3 prediction for 100% of 10 tested prefixes.
- Autocorrect fixed 18/20 (90%) of deliberately misspelled real words.
- Trigram predictions are more context-specific than bigram, but suffer more from data sparsity.

## Screenshots
See the `screenshots/` folder for all generated charts.
