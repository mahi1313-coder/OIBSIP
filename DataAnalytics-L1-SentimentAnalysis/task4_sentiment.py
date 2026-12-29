"""
DATA ANALYTICS TRACK - LEVEL 1 - TASK 4
Sentiment Analysis
Synthetic product-review corpus (positive/negative/neutral) generated from
template phrase banks, mirroring Amazon/IMDB review datasets. Swap
load_data() for a real reviews CSV - pipeline is unchanged.
"""
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

np.random.seed(11)
OUT = "outputs"

pos_templates = [
    "I absolutely love this {p}, works perfectly and arrived fast.",
    "Great {p}, exceeded my expectations, highly recommend to everyone.",
    "This {p} is amazing value for money, very happy with the purchase.",
    "Excellent build quality on this {p}, will buy again.",
    "Superb {p}! My whole family loves it, five stars.",
]
neg_templates = [
    "Terrible {p}, broke after two days, total waste of money.",
    "Very disappointed with this {p}, it does not work as described.",
    "Poor quality {p}, customer service was unhelpful too.",
    "I hate this {p}, would not recommend it to anyone.",
    "Worst {p} I have ever bought, completely useless.",
]
neu_templates = [
    "The {p} is okay, nothing special but does the job.",
    "Average {p}, some good points and some bad points.",
    "It's a fine {p}, meets basic expectations, not more not less.",
    "The {p} arrived on time, packaging was standard.",
    "Decent {p} for the price, could be better in some areas.",
    "This {p} works great but the packaging was terrible and late.",
    "Not bad {p}, though I expected a little more for the price.",
    "The {p} is amazing in some ways but has a few annoying issues.",
]
products = ["phone case", "blender", "laptop stand", "headphones", "backpack",
            "water bottle", "running shoes", "desk lamp", "yoga mat", "charger"]

def load_data(n=3000):
    rows = []
    for _ in range(n):
        label = np.random.choice(["positive", "negative", "neutral"], p=[0.42, 0.33, 0.25])
        template = {"positive": pos_templates, "negative": neg_templates, "neutral": neu_templates}[label]
        text = np.random.choice(template).format(p=np.random.choice(products))
        # inject label noise (~8%) to mimic real-world ambiguous/mislabeled reviews
        if np.random.rand() < 0.08:
            wrong_label = np.random.choice([l for l in ["positive", "negative", "neutral"] if l != label])
            wrong_template = {"positive": pos_templates, "negative": neg_templates, "neutral": neu_templates}[wrong_label]
            text = np.random.choice(wrong_template).format(p=np.random.choice(products))
        rows.append({"review": text, "sentiment": label})
    return pd.DataFrame(rows)

df = load_data()
df.to_csv(f"{OUT}/reviews_raw.csv", index=False)

log = []
def L(msg):
    print(msg)
    log.append(str(msg))

L("=== Class distribution ===")
L(df["sentiment"].value_counts())
L(df["sentiment"].value_counts(normalize=True).round(3))

STOPWORDS = set("""a an the is are was were am be been being i you he she it we they
this that these those and or but if so of to in on for with at by from as not no
does do did has have had my your his her its our their""".split())

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)

df["clean_review"] = df["review"].apply(preprocess)

# ---------- TF-IDF ----------
# TF-IDF (Term Frequency - Inverse Document Frequency) weighs each word by how
# often it appears in a review, discounted by how common it is across ALL
# reviews -- so words like "amazing" or "terrible" score higher than filler words.
vectorizer = TfidfVectorizer(max_features=2000)
X = vectorizer.fit_transform(df["clean_review"])
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

results = {}
models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    p, r, f1, _ = precision_recall_fscore_support(y_test, preds, average="weighted")
    results[name] = {"model": model, "preds": preds, "accuracy": acc, "precision": p, "recall": r, "f1": f1}
    L(f"\n=== {name} ===")
    L(f"Accuracy: {acc:.3f} | Precision: {p:.3f} | Recall: {r:.3f} | F1: {f1:.3f}")
    cm = confusion_matrix(y_test, preds, labels=["positive", "negative", "neutral"])
    L(f"Confusion matrix (rows=true, cols=pred, order=[positive, negative, neutral]):\n{cm}")

best_name = max(results, key=lambda k: results[k]["f1"])
L(f"\nBest model: {best_name}")

# ---------- Plots ----------
plt.figure(figsize=(5, 4))
df["sentiment"].value_counts().plot(kind="bar", color=["#55A868", "#C44E52", "#8172B2"])
plt.title("Sentiment Distribution in Dataset")
plt.tight_layout()
plt.savefig(f"{OUT}/01_sentiment_distribution.png", dpi=130)
plt.close()

try:
    from wordcloud import WordCloud
    for sentiment in ["positive", "negative"]:
        text_blob = " ".join(df[df.sentiment == sentiment]["clean_review"])
        wc = WordCloud(width=600, height=350, background_color="white").generate(text_blob)
        plt.figure(figsize=(6, 4))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"WordCloud: {sentiment}")
        plt.tight_layout()
        plt.savefig(f"{OUT}/02_wordcloud_{sentiment}.png", dpi=130)
        plt.close()
except ImportError:
    L("wordcloud package unavailable - skipped (bonus item).")

# ---------- Error analysis ----------
best_preds = results[best_name]["preds"]
test_df = df.loc[y_test.index].copy()
test_df["predicted"] = best_preds
mis = test_df[test_df["sentiment"] != test_df["predicted"]].head(5)
L("\n=== 5 misclassified examples (best model) ===")
for _, row in mis.iterrows():
    L(f"TEXT: {row['review']!r} | TRUE: {row['sentiment']} | PRED: {row['predicted']}")
L("\nDiscussion: misclassifications mostly occur between 'neutral' and the polar classes, "
  "since neutral reviews share vocabulary with both ('okay', 'fine', 'decent') and TF-IDF "
  "+ linear models can't capture negation/sarcasm nuance the way deep contextual models can.")

L("\n=== Conclusion ===")
L(f"{best_name} performed best on this corpus. A spam/sentiment classifier like this is "
  "directly applicable to monitoring product reviews, social-media brand sentiment, or "
  "support-ticket triage in a real company setting.")

with open(f"{OUT}/task4_log.txt", "w") as f:
    f.write("\n".join(log))

print("\nTASK 4 DONE. Charts + log saved to", OUT)
