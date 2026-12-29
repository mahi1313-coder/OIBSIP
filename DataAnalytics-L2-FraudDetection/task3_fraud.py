"""
DATA ANALYTICS TRACK - LEVEL 2 - TASK 3
Fraud Detection (heavily imbalanced classification)
Synthetic transaction dataset with a realistic ~0.5% fraud rate, mirroring
the classic Kaggle "Credit Card Fraud Detection" dataset's class imbalance.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                              roc_curve, confusion_matrix, classification_report)
from imblearn.over_sampling import SMOTE

np.random.seed(99)
OUT = "outputs"

def load_data(n=20000, fraud_rate=0.006):
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud
    hour_legit = np.random.normal(14, 5, n_legit) % 24
    hour_fraud = np.random.normal(3, 3, n_fraud) % 24  # fraud skews to odd hours
    amount_legit = np.random.lognormal(3.2, 1.0, n_legit)
    amount_fraud = np.random.lognormal(5.0, 1.3, n_fraud)  # fraud = larger amounts

    df = pd.DataFrame({
        "TransactionAmount": np.concatenate([amount_legit, amount_fraud]),
        "Hour": np.concatenate([hour_legit, hour_fraud]),
        "IsFraud": np.concatenate([np.zeros(n_legit), np.ones(n_fraud)]).astype(int),
    })
    # a couple of extra weak features
    df["V1"] = np.random.normal(0, 1, len(df)) + df["IsFraud"] * np.random.normal(1.5, 0.5, len(df))
    df["V2"] = np.random.normal(0, 1, len(df)) - df["IsFraud"] * np.random.normal(1.2, 0.5, len(df))
    return df.sample(frac=1, random_state=1).reset_index(drop=True)

df = load_data()
df.to_csv(f"{OUT}/transactions_raw.csv", index=False)

log = []
def L(msg):
    print(msg)
    log.append(str(msg))

fraud_pct = df["IsFraud"].mean() * 100
L(f"=== Class imbalance === \nFraudulent transactions: {fraud_pct:.3f}% of {len(df)} total "
  f"({df['IsFraud'].sum()} fraud vs {len(df) - df['IsFraud'].sum()} legit)")

plt.figure(figsize=(6, 4))
sns.kdeplot(data=df, x="TransactionAmount", hue="IsFraud", common_norm=False, clip=(0, 2000))
plt.title("Transaction Amount: Fraud vs Legit")
plt.tight_layout()
plt.savefig(f"{OUT}/01_amount_distribution.png", dpi=130)
plt.close()

plt.figure(figsize=(6, 4))
sns.kdeplot(data=df, x="Hour", hue="IsFraud", common_norm=False)
plt.title("Time-of-Day: Fraud vs Legit")
plt.tight_layout()
plt.savefig(f"{OUT}/02_hour_distribution.png", dpi=130)
plt.close()

L("\nWhy accuracy is misleading here: predicting 'not fraud' for every single "
  f"transaction already gives {100 - fraud_pct:.2f}% accuracy while catching ZERO fraud -- "
  "accuracy rewards the model for ignoring the minority class entirely, so "
  "precision/recall/F1/AUC-ROC must be used instead.")

X = df.drop(columns=["IsFraud"])
y = df["IsFraud"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

L(f"\nTrain fraud count: {y_train.sum()} | Test fraud count: {y_test.sum()} (stratified split preserves ratio)")

# SMOTE oversampling on the training set only
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
L(f"After SMOTE: training set balanced to {y_train_res.value_counts().to_dict()}")

results = {}
for name, model in [("Logistic Regression", LogisticRegression(max_iter=1000)),
                     ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=42))]:
    model.fit(X_train_res, y_train_res)
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    p, r, f1 = precision_score(y_test, preds), recall_score(y_test, preds), f1_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)
    results[name] = {"model": model, "proba": proba, "precision": p, "recall": r, "f1": f1, "auc": auc}
    L(f"\n=== {name} (trained on SMOTE-balanced data) ===")
    L(f"Precision: {p:.3f} | Recall: {r:.3f} | F1: {f1:.3f} | AUC-ROC: {auc:.3f}")
    L(confusion_matrix(y_test, preds))

L("\nRecall vs Precision trade-off: for fraud detection, missing a real fraud (false "
  "negative) is usually far costlier than a false alarm (false positive) that a human "
  "can quickly dismiss -- so RECALL is typically prioritized, accepting some precision loss, "
  "though an extremely low-precision model would overwhelm the review team.")

plt.figure(figsize=(6, 5))
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["proba"])
    plt.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/03_roc_curves.png", dpi=130)
plt.close()

rf = results["Random Forest"]["model"]
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
L("\nFeature importances (Random Forest):")
L(importances)

L("\nScalability discussion (1M transactions/hour): the current batch pipeline would need "
  "to move to a streaming architecture (e.g. Kafka + a lightweight online model or "
  "pre-trained model served via a low-latency API), with feature computation "
  "pre-aggregated/cached, horizontal scaling of the scoring service, and periodic "
  "batch retraining rather than retraining per request.")

with open(f"{OUT}/task3_log.txt", "w") as f:
    f.write("\n".join(log))

print("\nL2 TASK 3 DONE.")
