"""
DATA ANALYTICS TRACK - LEVEL 2 - TASK 4
Unveiling the Android App Market (Google Play Store Analysis)
Synthetic Play Store apps + user reviews datasets, mirroring the schema of
the well-known Kaggle "Google Play Store Apps" dataset (installs stored as
strings like "10,000+", mixed nulls, etc.)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob

np.random.seed(17)
OUT = "outputs"

categories = ["GAME", "SOCIAL", "TOOLS", "PRODUCTIVITY", "FINANCE", "EDUCATION",
              "PHOTOGRAPHY", "HEALTH_AND_FITNESS", "SHOPPING", "COMMUNICATION"]
install_buckets = ["1,000+", "10,000+", "100,000+", "1,000,000+", "10,000,000+", "100,000,000+"]

def load_apps(n=2000):
    rows = []
    for i in range(n):
        cat = np.random.choice(categories, p=[.22, .1, .13, .08, .07, .1, .07, .08, .07, .08])
        rating = np.clip(np.random.normal(4.1, 0.5), 1.0, 5.0)
        installs = np.random.choice(install_buckets, p=[.25, .25, .2, .15, .1, .05])
        size_mb = max(1, np.random.normal(35, 25))
        is_paid = np.random.rand() < 0.08
        price = round(np.random.uniform(0.99, 9.99), 2) if is_paid else 0.0
        rows.append({
            "App": f"App_{i}",
            "Category": cat,
            "Rating": round(rating, 1) if np.random.rand() > 0.05 else np.nan,
            "Installs": installs,
            "Size": f"{size_mb:.1f}M",
            "Type": "Paid" if is_paid else "Free",
            "Price": f"${price}" if is_paid else "0",
        })
    df = pd.DataFrame(rows)
    dupes = df.sample(15, random_state=2)
    return pd.concat([df, dupes], ignore_index=True)

pos_phr = ["love this app", "works great", "amazing experience", "very useful", "five stars easily"]
neg_phr = ["crashes constantly", "full of ads", "terrible experience", "waste of storage", "worst app ever"]
neu_phr = ["it's okay", "does the job", "average app", "nothing special", "could be improved"]

def load_reviews(apps_df, n=4000):
    rows = []
    app_names = apps_df["App"].unique()
    for _ in range(n):
        app = np.random.choice(app_names)
        bucket = np.random.choice(["pos", "neg", "neu"], p=[.45, .3, .25])
        phrase = {"pos": pos_phr, "neg": neg_phr, "neu": neu_phr}[bucket]
        rows.append({"App": app, "Review": np.random.choice(phrase)})
    return pd.DataFrame(rows)

apps = load_apps()
reviews = load_reviews(apps)
apps.to_csv(f"{OUT}/playstore_apps_raw.csv", index=False)
reviews.to_csv(f"{OUT}/playstore_reviews_raw.csv", index=False)

log = []
def L(msg):
    print(msg)
    log.append(str(msg))

L("=== Raw nulls / duplicates ===")
L(apps.isnull().sum())
L(f"Duplicate rows: {apps.duplicated().sum()}")

# ---------- Cleaning ----------
apps = apps.drop_duplicates()
apps["Rating"] = apps["Rating"].fillna(apps["Rating"].median())
apps["Installs_num"] = apps["Installs"].str.replace(",", "", regex=False).str.replace("+", "", regex=False).astype(int)
apps["Size_MB"] = apps["Size"].str.replace("M", "", regex=False).astype(float)
apps["Price_num"] = apps["Price"].str.replace("$", "", regex=False).astype(float)
L(f"\nCleaned: 'Installs' strings like '10,000+' -> numeric; 'Size' 'M' suffix -> float; "
  f"'Price' '$' sign -> float. Rows after de-dup: {len(apps)}")

# ---------- Category analysis ----------
cat_counts = apps["Category"].value_counts()
plt.figure(figsize=(8, 5))
cat_counts.plot(kind="bar", color="#4C72B0")
plt.title("App Distribution Across Categories")
plt.tight_layout()
plt.savefig(f"{OUT}/01_category_distribution.png", dpi=130)
plt.close()
L(f"\nMost saturated category: {cat_counts.idxmax()} ({cat_counts.max()} apps)")

# ---------- Ratings analysis ----------
plt.figure(figsize=(6, 4))
sns.histplot(apps["Rating"], bins=20, kde=True, color="#55A868")
plt.title("App Rating Distribution")
plt.tight_layout()
plt.savefig(f"{OUT}/02_rating_distribution.png", dpi=130)
plt.close()

avg_rating_cat = apps.groupby("Category")["Rating"].mean().sort_values(ascending=False)
L("\nAverage rating by category:")
L(avg_rating_cat.round(2))

# ---------- Size vs installs ----------
plt.figure(figsize=(6, 5))
sns.scatterplot(data=apps, x="Size_MB", y="Installs_num", alpha=0.4)
plt.yscale("log")
plt.title("App Size vs Installs")
plt.tight_layout()
plt.savefig(f"{OUT}/03_size_vs_installs.png", dpi=130)
plt.close()
corr_size_installs = apps["Size_MB"].corr(np.log10(apps["Installs_num"]))
L(f"\nCorrelation (Size_MB vs log(Installs)): {corr_size_installs:.3f} -- "
  f"{'weak' if abs(corr_size_installs) < 0.2 else 'moderate'} relationship; "
  "app size alone does not strongly predict popularity.")

# ---------- Pricing ----------
type_counts = apps["Type"].value_counts()
L("\nFree vs Paid:")
L(type_counts)
paid_prices = apps[apps["Type"] == "Paid"]["Price_num"]
plt.figure(figsize=(6, 4))
sns.histplot(paid_prices, bins=15, color="#C44E52")
plt.title("Price Distribution (Paid Apps)")
plt.tight_layout()
plt.savefig(f"{OUT}/04_paid_price_distribution.png", dpi=130)
plt.close()

est_revenue_by_cat = (apps[apps.Type == "Paid"]
                       .assign(est_revenue=lambda d: d["Price_num"] * d["Installs_num"] * 0.01)  # assume 1% conv.
                       .groupby("Category")["est_revenue"].sum().sort_values(ascending=False))
L("\nEstimated revenue by category (illustrative, assumes 1% of installs convert to paid):")
L(est_revenue_by_cat.round(0))

# ---------- Sentiment on reviews ----------
def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.1:
        return "positive"
    elif polarity < -0.1:
        return "negative"
    return "neutral"

reviews["Sentiment"] = reviews["Review"].apply(get_sentiment)
sent_counts = reviews["Sentiment"].value_counts()
L("\nOverall review sentiment distribution:")
L(sent_counts)

merged = reviews.merge(apps[["App", "Category"]], on="App", how="left")
sent_by_cat = pd.crosstab(merged["Category"], merged["Sentiment"], normalize="index")
plt.figure(figsize=(8, 5))
sent_by_cat.plot(kind="bar", stacked=True, colormap="RdYlGn")
plt.title("Sentiment Share by Category")
plt.ylabel("Proportion")
plt.tight_layout()
plt.savefig(f"{OUT}/05_sentiment_by_category.png", dpi=130)
plt.close()

best_sent_cat = sent_by_cat["positive"].idxmax() if "positive" in sent_by_cat else "N/A"
worst_sent_cat = sent_by_cat["negative"].idxmax() if "negative" in sent_by_cat else "N/A"
L(f"\nMost positive sentiment category: {best_sent_cat} | Most negative: {worst_sent_cat}")

L("\n=== 3 data-driven insights for a developer planning a new app ===")
L(f"1. '{cat_counts.idxmin()}' is the least saturated category ({cat_counts.min()} apps) "
  "-- an easier space to stand out in than GAME or TOOLS.")
L(f"2. App size shows only a weak correlation with installs ({corr_size_installs:.2f}) -- "
  "optimizing size is not a reliable growth lever; focus on ratings/retention instead.")
L(f"3. '{worst_sent_cat}' apps draw the most negative reviews -- a new entrant that "
  "specifically fixes ads/crash/reliability complaints in that category has a clear differentiation angle.")

with open(f"{OUT}/task4_log.txt", "w") as f:
    f.write("\n".join(log))

print("\nL2 TASK 4 DONE.")
