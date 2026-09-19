"""Generate data/dirty_sales.csv: a synthetic, moderately-sized dataset with
deliberately injected data-quality issues.

Why this exists: the bundled data/sample.csv and data/sales.csv are too
small and too clean (0 missing values, 0 duplicates) to exercise the
data-quality-detection side of DataInspectionTool, or to give the
verification/revision loop (agent/verifier.py, agent/revision.py) a
realistic reason to fire on dirty data rather than on tool-argument bugs.
proposal.markdown's "Experimental Dataset" section explicitly calls for
self-constructed tasks with controlled issues (missing values, duplicates,
outliers, incorrect intermediate assumptions) -- this script produces one.

Deterministic (fixed seed) so the file is reproducible from source
(CLAUDE.md section 16) -- re-running this script regenerates an identical
data/dirty_sales.csv.

Injected issues, out of 235 total rows (exact counts printed by
`describe_dataset()` below, since duplication can make an outlier/invalid
row get counted twice -- run this module directly to see the real numbers
for the checked-in file):
* ~15 near-/exact-duplicate rows (appended copies of earlier rows, taken
  *after* the other issues below were injected into their source rows).
* ~5% of cells blanked out (missing) in each of region/sales/
  customer_rating/delivery_days.
* 5 rows where `sales` is the literal string "unknown" instead of a
  number -- forces the whole column to object dtype, so a tool that does
  `.to_numpy(dtype=float)` without cleaning first will raise, and a tool
  that does `select_dtypes(include=[np.number])` will silently drop the
  column. Both are realistic, instructive failure modes.
* 6 rows with sales outliers (20,000-60,000 against a normal range of
  ~50-2,000).
* 4 rows with quantity outliers (300-600 against a normal range of 1-10).
* 3 rows with a logically invalid negative quantity (-5..-1).
* 3 rows with a customer_rating outside the valid 1-5 scale.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = REPO_ROOT / "data" / "dirty_sales.csv"

SEED = 42
N_BASE_ROWS = 220
N_DUPLICATES = 15

REGIONS = ["North", "South", "East", "West"]
DEPARTMENTS = ["Electronics", "Grocery", "Clothing", "Toys", "Home"]


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)

    dates = pd.date_range("2026-01-01", "2026-06-30", periods=N_BASE_ROWS)
    df = pd.DataFrame(
        {
            "order_id": [f"ORD{i:05d}" for i in range(1, N_BASE_ROWS + 1)],
            "date": dates.strftime("%Y-%m-%d"),
            "region": rng.choice(REGIONS, size=N_BASE_ROWS),
            "department": rng.choice(DEPARTMENTS, size=N_BASE_ROWS),
            "sales": np.round(rng.gamma(shape=3.0, scale=250.0, size=N_BASE_ROWS), 2),
            "quantity": rng.integers(1, 11, size=N_BASE_ROWS),
            "customer_rating": np.round(rng.normal(loc=4.0, scale=0.6, size=N_BASE_ROWS).clip(1.0, 5.0), 1),
            "delivery_days": rng.integers(1, 15, size=N_BASE_ROWS),
        }
    )

    # --- outliers -----------------------------------------------------
    outlier_sales_idx = rng.choice(N_BASE_ROWS, size=6, replace=False)
    df.loc[outlier_sales_idx, "sales"] = rng.uniform(20_000, 60_000, size=6).round(2)

    remaining = np.setdiff1d(np.arange(N_BASE_ROWS), outlier_sales_idx)
    outlier_qty_idx = rng.choice(remaining, size=4, replace=False)
    df.loc[outlier_qty_idx, "quantity"] = rng.integers(300, 601, size=4)

    remaining = np.setdiff1d(remaining, outlier_qty_idx)
    negative_qty_idx = rng.choice(remaining, size=3, replace=False)
    df.loc[negative_qty_idx, "quantity"] = -rng.integers(1, 6, size=3)

    remaining = np.setdiff1d(remaining, negative_qty_idx)
    bad_rating_idx = rng.choice(remaining, size=3, replace=False)
    df.loc[bad_rating_idx, "customer_rating"] = rng.choice([-2.0, 0.0, 7.5, 9.0], size=3)

    # --- bad dtype trap: a string literal inside a numeric column ------
    remaining = np.setdiff1d(remaining, bad_rating_idx)
    unknown_sales_idx = rng.choice(remaining, size=5, replace=False)
    df["sales"] = df["sales"].astype(object)
    df.loc[unknown_sales_idx, "sales"] = "unknown"

    # --- duplicates: append exact copies of earlier (already-dirty) rows
    dup_source_idx = rng.choice(N_BASE_ROWS, size=N_DUPLICATES, replace=False)
    duplicates = df.loc[dup_source_idx].copy()
    df = pd.concat([df, duplicates], ignore_index=True)

    # --- missing values: blank out ~5% of cells in a few columns -------
    for column in ["region", "customer_rating", "delivery_days"]:
        n_missing = max(1, round(len(df) * 0.05))
        missing_idx = rng.choice(len(df), size=n_missing, replace=False)
        df.loc[missing_idx, column] = np.nan

    # sales already has "unknown" strings; additionally blank a few
    # genuinely numeric cells (not the "unknown" ones) to also produce
    # real NaN missingness in that column.
    numeric_sales_idx = df.index[df["sales"] != "unknown"]
    n_missing_sales = max(1, round(len(df) * 0.05))
    missing_sales_idx = rng.choice(numeric_sales_idx, size=n_missing_sales, replace=False)
    df.loc[missing_sales_idx, "sales"] = np.nan

    return df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def describe_dataset(df: pd.DataFrame) -> None:
    """Print the actual injected-issue counts (duplication can shift some
    of these by 1-2 vs. the nominal counts above, since a duplicated row
    can carry an outlier/invalid value along with it)."""
    sales_numeric = pd.to_numeric(df["sales"], errors="coerce")
    quantity_numeric = pd.to_numeric(df["quantity"], errors="coerce")
    rating_numeric = pd.to_numeric(df["customer_rating"], errors="coerce")
    print(f"rows: {len(df)}")
    print(f"missing per column:\n{df.isna().sum()}")
    print(f"duplicate rows: {df.duplicated().sum()}")
    print(f"sales == 'unknown': {(df['sales'] == 'unknown').sum()}")
    print(f"sales outliers (>5000): {(sales_numeric > 5000).sum()}")
    print(f"quantity outliers (>100): {(quantity_numeric > 100).sum()}")
    print(f"negative quantity: {(quantity_numeric < 0).sum()}")
    print(f"customer_rating outside [1,5]: {(rating_numeric.notna() & ~rating_numeric.between(1, 5)).sum()}")


if __name__ == "__main__":
    df = generate()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH}\n")
    describe_dataset(df)
