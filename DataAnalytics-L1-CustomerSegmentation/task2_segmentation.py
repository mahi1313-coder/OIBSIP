"""
DATA ANALYTICS TRACK - LEVEL 1 - TASK 2
Customer Segmentation Analysis (RFM + K-Means)
NOTE: Synthetic e-commerce transaction data generated locally (same shape
as the classic UCI "Online Retail" dataset). Swap load_data() for the real
CSV - the RFM + clustering pipeline is unchanged.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

np.random.seed(7)
OUT = "outputs"

# ---------- 1. Load / simulate transactional data ----------
def load_data(n_customers=800, n_tx=6000):
    cust_ids = np.arange(1, n_customers + 1)
    # give customers latent behavior profiles so clusters actually emerge
    profile = np.random.choice(["low", "mid", "high"], size=n_customers, p=[.5, .35, .15])
    dates = pd.date_range("2023-01-01", "2023-12-31", freq="D")
    rows = []
    for i in range(n_tx):
        cid = np.random.choice(cust_ids)
        p = profile[cid - 1]
        freq_bias = {"low": 0.3, "mid": 1.0, "high": 2.2}[p]
        amt_bias = {"low": 300, "mid": 900, "high": 2500}[p]
        if np.random.rand() > freq_bias / 2.2:  # low/mid profiles transact less often
            continue
        date = np.random.choice(dates)
        amount = max(20, np.random.normal(amt_bias, amt_bias * 0.3))
        rows.append({"CustomerID": cid, "InvoiceDate": date, "Amount": round(amount, 2)})
    return pd.DataFrame(rows)

df = load_data()
df.to_csv(f"{OUT}/ecommerce_transactions_raw.csv", index=False)

log = []
def L(msg):
    print(msg)
    log.append(str(msg))

L("=== Shape / nulls ===")
L(df.shape)
L(df.isnull().sum())
df = df.dropna()

L("\n=== Descriptive stats ===")
L(df["Amount"].describe())

# ---------- 2. RFM feature engineering ----------
snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
    Frequency=("InvoiceDate", "count"),
    Monetary=("Amount", "sum"),
).reset_index()

L("\n=== RFM summary ===")
L(rfm[["Recency", "Frequency", "Monetary"]].describe())

# ---------- 3. Standardize ----------
scaler = StandardScaler()
X = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])

# ---------- 4. Elbow method ----------
inertias = []
K_range = range(1, 10)
for k in K_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertias.append(km.inertia_)

plt.figure(figsize=(6, 4))
plt.plot(list(K_range), inertias, marker="o")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal K")
plt.tight_layout()
plt.savefig(f"{OUT}/01_elbow_method.png", dpi=130)
plt.close()

# Chosen K (elbow visibly bends around 4 given the 3 synthetic profiles + noise)
K = 4
kmeans = KMeans(n_clusters=K, n_init=10, random_state=42)
rfm["Cluster"] = kmeans.fit_predict(X)

# ---------- 5. Visualize clusters ----------
plt.figure(figsize=(6, 5))
sns.scatterplot(data=rfm, x="Recency", y="Monetary", hue="Cluster", palette="Set2")
plt.title("Clusters: Recency vs Monetary")
plt.tight_layout()
plt.savefig(f"{OUT}/02_clusters_recency_monetary.png", dpi=130)
plt.close()

plt.figure(figsize=(6, 5))
sns.scatterplot(data=rfm, x="Frequency", y="Monetary", hue="Cluster", palette="Set2")
plt.title("Clusters: Frequency vs Monetary")
plt.tight_layout()
plt.savefig(f"{OUT}/03_clusters_frequency_monetary.png", dpi=130)
plt.close()

# ---------- 6. Cluster profiling ----------
profile_summary = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean().round(1)
counts = rfm["Cluster"].value_counts().sort_index()
profile_summary["CustomerCount"] = counts
L("\n=== Cluster profile (mean RFM values) ===")
L(profile_summary)

plt.figure(figsize=(6, 4))
counts.plot(kind="bar", color="#4C72B0")
plt.title("Customers per Cluster")
plt.xlabel("Cluster")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{OUT}/04_customers_per_cluster.png", dpi=130)
plt.close()

# ---------- 7. Business labels & recommendations ----------
labels = {}
for c, row in profile_summary.iterrows():
    if row["Monetary"] > profile_summary["Monetary"].median() and row["Recency"] < profile_summary["Recency"].median():
        labels[c] = "Champions / Loyal High-Value"
    elif row["Recency"] > profile_summary["Recency"].median() and row["Monetary"] < profile_summary["Monetary"].median():
        labels[c] = "At-Risk / Churned"
    elif row["Frequency"] > profile_summary["Frequency"].median():
        labels[c] = "Frequent but Low-Spend"
    else:
        labels[c] = "Occasional / Needs Nurturing"

L("\n=== Cluster labels & recommended marketing action ===")
rec_map = {
    "Champions / Loyal High-Value": "Reward with loyalty perks & early access to new products; avoid discount-only messaging.",
    "At-Risk / Churned": "Win-back email campaign with a time-limited discount; ask for feedback.",
    "Frequent but Low-Spend": "Upsell/cross-sell bundles to raise basket size.",
    "Occasional / Needs Nurturing": "Nurture via regular engagement content and reminders.",
}
for c, lbl in labels.items():
    L(f"Cluster {c}: {lbl} -> {rec_map[lbl]}")

with open(f"{OUT}/task2_log.txt", "w") as f:
    f.write("\n".join(log))

print("\nTASK 2 DONE. Charts + log saved to", OUT)
