"""
DATA ANALYTICS TRACK - LEVEL 1 - TASK 3
Cleaning Data
A deliberately messy synthetic HR/employee dataset is generated (nulls,
duplicates, inconsistent categories, mixed date formats, outliers) and then
systematically cleaned, with every decision documented.
"""
import numpy as np
import pandas as pd

np.random.seed(3)
OUT = "outputs"

# ---------- 1. Generate a deliberately messy dataset ----------
def make_messy(n=1000):
    genders_raw = ["Male", "male", "M", "Female", "female", "F"]
    depts = ["Sales", "sales", "IT", "it ", "HR", "Finance", "finance"]
    rows = []
    for i in range(n):
        age = np.random.randint(21, 60)
        salary = np.random.normal(45000, 15000)
        if np.random.rand() < 0.02:
            salary = np.random.choice([-5000, 500000])  # outliers
        join_date = pd.Timestamp("2015-01-01") + pd.Timedelta(days=np.random.randint(0, 3500))
        # mixed date string formats
        if np.random.rand() < 0.5:
            date_str = join_date.strftime("%Y-%m-%d")
        else:
            date_str = join_date.strftime("%d/%m/%Y")
        rows.append({
            "EmployeeID": i + 1,
            "Age": age if np.random.rand() > 0.03 else np.nan,
            "Gender": np.random.choice(genders_raw),
            "Department": np.random.choice(depts),
            "Salary": round(salary, 2) if np.random.rand() > 0.04 else np.nan,
            "JoinDate": date_str,
        })
    df = pd.DataFrame(rows)
    # inject duplicate rows
    dupes = df.sample(30, random_state=1)
    df = pd.concat([df, dupes], ignore_index=True)
    return df

df = load_data = make_messy()
df.to_csv(f"{OUT}/employees_messy_raw.csv", index=False)

log = []
def L(msg):
    print(msg)
    log.append(str(msg))

def quality_report(data, label):
    L(f"\n--- Data quality report: {label} ---")
    L(f"Rows: {len(data)} | Duplicate rows: {data.duplicated().sum()}")
    L("Nulls per column:")
    L(data.isnull().sum())
    L("Dtypes:")
    L(data.dtypes)

quality_report(df, "BEFORE cleaning")

before_stats = {
    "nulls": int(df.isnull().sum().sum()),
    "duplicates": int(df.duplicated().sum()),
    "rows": len(df),
}

# ---------- 2. Missing data handling ----------
# Age: numeric, roughly symmetric -> median imputation (robust to the few outliers)
df["Age"] = df["Age"].fillna(df["Age"].median())
L("\nDecision: Age nulls -> filled with MEDIAN (robust, age is roughly symmetric).")

# Salary: numeric but right-skewed/has outliers -> median imputation too,
# computed AFTER outlier handling below would be circular, so use a trimmed median now
trimmed_median_salary = df["Salary"].dropna().clip(
    df["Salary"].quantile(0.05), df["Salary"].quantile(0.95)
).median()
df["Salary"] = df["Salary"].fillna(trimmed_median_salary)
L("Decision: Salary nulls -> filled with a trimmed median (5th-95th pct) to avoid outlier skew.")

# ---------- 3. Duplicate removal ----------
dupes_removed = df.duplicated().sum()
df = df.drop_duplicates()
L(f"\nDecision: Removed {dupes_removed} exact duplicate rows.")

# ---------- 4. Standardisation of categorical values ----------
gender_map = {"male": "Male", "m": "Male", "female": "Female", "f": "Female"}
df["Gender"] = df["Gender"].str.strip().str.lower().map(gender_map)
L("Decision: Gender standardised to 'Male'/'Female' (case/alias variants merged).")

dept_map = {"sales": "Sales", "it": "IT", "hr": "HR", "finance": "Finance"}
df["Department"] = df["Department"].str.strip().str.lower().map(dept_map)
L("Decision: Department standardised (trimmed whitespace, unified casing e.g. 'it '/'IT').")

# Dates -> unified datetime, handling both formats
def parse_mixed_date(s):
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return pd.to_datetime(s, format=fmt)
        except ValueError:
            continue
    return pd.NaT

df["JoinDate"] = df["JoinDate"].apply(parse_mixed_date)
L("Decision: JoinDate parsed from two mixed string formats into a single datetime dtype.")

# ---------- 5. Outlier detection (IQR method) on Salary ----------
Q1, Q3 = df["Salary"].quantile([0.25, 0.75])
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
outlier_mask = (df["Salary"] < lower) | (df["Salary"] > upper)
n_outliers = outlier_mask.sum()
# Decision: cap (winsorize) rather than remove -- preserves sample size for an HR dataset
df["Salary"] = df["Salary"].clip(lower, upper)
L(f"\nDecision: {n_outliers} Salary outliers detected via IQR method (bounds: "
  f"{lower:.0f} to {upper:.0f}). CAPPED (winsorized) rather than removed, "
  f"to preserve dataset size for downstream HR analysis.")

# ---------- 6. Data type correction ----------
df["EmployeeID"] = df["EmployeeID"].astype(str)
df["Age"] = df["Age"].astype(int)
df["Salary"] = df["Salary"].astype(float)
L("\nDecision: EmployeeID -> string (it's an identifier, not a quantity); "
  "Age -> int; Salary -> float; JoinDate -> datetime64.")

quality_report(df, "AFTER cleaning")

after_stats = {
    "nulls": int(df.isnull().sum().sum()),
    "duplicates": int(df.duplicated().sum()),
    "rows": len(df),
}

summary = pd.DataFrame([before_stats, after_stats], index=["Before", "After"])
L("\n=== BEFORE vs AFTER summary ===")
L(summary)

df.to_csv(f"{OUT}/employees_cleaned.csv", index=False)
with open(f"{OUT}/task3_log.txt", "w") as f:
    f.write("\n".join(log))

print("\nTASK 3 DONE. Cleaned CSV + log saved to", OUT)
