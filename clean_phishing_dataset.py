"""
Data cleaning for dataset_phishing.csv  ->  dataset_phishing_clean.csv  (+ cleaning_report.txt)

Only LABEL-FREE / ROW-LEVEL cleaning is done here, so it is safe to run BEFORE the train/test split:
  1. strip whitespace, fix label text, drop rows with missing/unknown label
  2. drop exact duplicate rows and duplicate URLs
  3. drop "near-duplicate" URLs (same URL after removing scheme, leading www., trailing slash, case)
  4. drop rows whose feature vector is identical but whose label conflicts (ambiguous)
  5. drop zero-variance columns (carry no information)
  6. turn impossible values (negative domain_age / domain_registration_length) into NaN
Things that LEARN from data (imputation, StandardScaler, PCA, outlier clipping) are deliberately NOT done here:
doing them on the whole file before the split leaks test information. phishing7.py already fits imputer+scaler+PCA
inside each training fold, which is the correct place for them.
"""
import pandas as pd, numpy as np, re, sys

SRC, DST, REP = "dataset_phishing.csv", "dataset_phishing_clean.csv", "cleaning_report.txt"
log = []
def say(msg): print(msg); log.append(msg)

df = pd.read_csv(SRC)
say(f"Loaded {SRC}: {df.shape[0]} rows x {df.shape[1]} cols")

# 1 -- basic hygiene -----------------------------------------------------------------------------------------------
df["url"] = df["url"].astype(str).str.strip()
df["status"] = df["status"].astype(str).str.strip().str.lower()
bad = ~df["status"].isin(["legitimate", "phishing"])
say(f"[1] rows with missing/unknown label removed: {int(bad.sum())}")
df = df[~bad]
num_cols = [c for c in df.columns if c not in ("url", "status")]
df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
say(f"    null cells in the file: {int(df.isna().sum().sum())}   (infinite values: {int(np.isinf(df[num_cols]).sum().sum())})")
df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)

# 2 -- exact duplicates ---------------------------------------------------------------------------------------------
n0 = len(df); df = df.drop_duplicates()
say(f"[2] exact duplicate rows removed: {n0-len(df)}")
n0 = len(df); df = df.drop_duplicates(subset="url", keep="first")
say(f"    duplicate URLs removed: {n0-len(df)}")

# 3 -- near-duplicate URLs ------------------------------------------------------------------------------------------
key = (df["url"].str.lower().str.replace(r"^https?://(www\.)?", "", regex=True).str.rstrip("/"))
n0 = len(df); df = df[~key.duplicated(keep="first")]
say(f"[3] near-duplicate URLs removed (differ only by scheme / www. / trailing '/'): {n0-len(df)}")

# 4 -- identical features, conflicting labels -------------------------------------------------------------------------
sig = df[num_cols].fillna(-999).astype(str).agg("|".join, axis=1)
conf = df.groupby(sig)["status"].transform("nunique") > 1
n0 = len(df); df = df[~conf]
say(f"[4] rows with identical features but conflicting labels removed: {n0-len(df)}")

# 5 -- zero-variance columns ----------------------------------------------------------------------------------------
const = [c for c in num_cols if df[c].nunique(dropna=True) <= 1]
df = df.drop(columns=const); num_cols = [c for c in num_cols if c not in const]
say(f"[5] constant columns dropped ({len(const)}): {const}")

# 6 -- impossible values -> NaN (imputed later, inside the CV pipeline) ----------------------------------------------
for c in ("domain_age", "domain_registration_length"):
    if c in df.columns:
        neg = df[c] < 0
        say(f"[6] {c}: {int(neg.sum())} negative values (impossible, e.g. -1 = 'WHOIS unavailable') -> NaN")
        df.loc[neg, c] = np.nan

df = df.reset_index(drop=True)
say(f"\nFinal: {df.shape[0]} rows x {df.shape[1]} cols   class balance: {df['status'].value_counts().to_dict()}")
say("Skewed columns (|skew|>5) -> consider log1p / tree models, handled INSIDE the pipeline: "
    + ", ".join(sorted(c for c in num_cols if abs(df[c].skew()) > 5)[:15]) + " ...")
df.to_csv(DST, index=False); open(REP, "w").write("\n".join(log))
say(f"Saved {DST} and {REP}")