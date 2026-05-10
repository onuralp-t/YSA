import numpy as np
import pandas as pd

meta = pd.read_csv("movies_metadata.csv", low_memory=False)
meta = meta[["title", "budget", "revenue", "release_date", "runtime"]].copy()

meta["budget"] = pd.to_numeric(meta["budget"], errors="coerce")
meta["revenue"] = pd.to_numeric(meta["revenue"], errors="coerce")
meta["runtime"] = pd.to_numeric(meta["runtime"], errors="coerce")

meta = meta.dropna(subset=["budget", "revenue", "release_date", "runtime"])
meta = meta[(meta["budget"] > 10_000) & (meta["revenue"] > 10_000)]

meta["release_date"] = pd.to_datetime(meta["release_date"], errors="coerce")
meta = meta.dropna(subset=["release_date"])

meta["release_year"] = meta["release_date"].dt.year
meta["release_month"] = meta["release_date"].dt.month

meta["log_revenue"] = np.log1p(meta["revenue"])
meta["log_budget"] = np.log1p(meta["budget"])

df = meta[
    ["title", "log_budget", "runtime", "release_year", "release_month", "log_revenue"]
]
df = df[(df["runtime"] > 30) & (df["runtime"] < 300)]
df = df[(df["release_year"] >= 1980)]
df = df.dropna()

# ── Split BEFORE saving, so test set is never seen during training ─────────────
np.random.seed(42)
idx = np.random.permutation(len(df))
split = int(0.8 * len(df))
train_idx = idx[:split]
test_idx = idx[split:]

train_df = df.iloc[train_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop=True)

train_df.to_csv("movies_train.csv", index=False)
test_df.to_csv("movies_test.csv", index=False)

print(f"Train set: {len(train_df)} movies → movies_train.csv")
print(
    f"Test set:  {len(test_df)} movies  → movies_test.csv  (locked away until evaluation)"
)
