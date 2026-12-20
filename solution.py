"""
Lab 2 - Data Cleaning & Manipulation with NumPy and Pandas (CO2)

Loads a Titanic-style dataset, inspects it, cleans missing values, duplicates
and incorrect dtypes, then filters, sorts, groups and aggregates the data.
Finally it compares a NumPy vectorised calculation with a Python loop.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_CSV = BASE / "dataset.csv"
CLEANED_CSV = BASE / "cleaned_dataset.csv"
SUMMARY_CSV = BASE / "summary_by_class.csv"


def load_and_inspect(path=DATA_CSV):
    df = pd.read_csv(path)
    print("=== 1. Inspect structure ===")
    print("Shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))
    print("\nColumn dtypes (before cleaning):")
    print(df.dtypes.to_string())
    print("\nMissing values per column:")
    print(df.isna().sum().to_string())
    print("\nDuplicate rows:", df.duplicated().sum())
    return df


def clean_data(df):
    print("\n=== 2. Clean the data ===")
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicate row(s).")

    # Fare has values like "$7.25" -> string; strip "$" and convert.
    df["Fare"] = pd.to_numeric(
        df["Fare"].astype(str).str.replace(r"[$]", "", regex=True),
        errors="coerce",
    )
    # Age contains "unknown" and blanks -> convert, non-numeric becomes NaN.
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    print("Converted Fare and Age to numeric (non-numeric values -> NaN).")

    for col in ("Age", "Fare"):
        missing = int(df[col].isna().sum())
        if missing:
            df[col] = df[col].fillna(df[col].median())
            print(f"Filled {missing} missing {col} value(s) with the median.")

    for col in ("Embarked", "Sex"):
        missing = int(df[col].isna().sum())
        if missing:
            df[col] = df[col].fillna(df[col].mode()[0])
            print(f"Filled {missing} missing {col} value(s) with the mode.")

    print("\nDtypes after cleaning:")
    print(df.dtypes.to_string())
    df.to_csv(CLEANED_CSV, index=False)
    print("Saved cleaned data to:", CLEANED_CSV.name)
    return df


def filter_sort_aggregate(df):
    print("\n=== 3. Filter, sort, group and aggregate ===")
    filtered = df[(df["Survived"] == 1) & (df["Fare"] > 20)]
    sorted_df = filtered.sort_values("Fare", ascending=False)
    print("\nSurvived passengers with fare > 20, sorted by highest fare:")
    print(sorted_df[["PassengerId", "Name", "Pclass", "Fare"]].to_string(index=False))

    summary = df.groupby("Pclass").agg(
        passengers=("PassengerId", "count"),
        survivors=("Survived", "sum"),
        avg_fare=("Fare", "mean"),
        avg_age=("Age", "mean"),
    ).round(2)
    print("\nAggregates by passenger class:")
    print(summary.to_string())
    summary.to_csv(SUMMARY_CSV)
    print("Saved summary to:", SUMMARY_CSV.name)
    return sorted_df, summary


def compare_numpy_vs_loop(df):
    print("\n=== 4. NumPy vectorised vs Python loop ===")
    fares = df["Fare"].to_numpy()
    service_charge = 1.18

    start = time.perf_counter()
    vector_total = np.sum(fares * service_charge)
    vector_time = time.perf_counter() - start

    start = time.perf_counter()
    loop_total = 0.0
    for fare in fares:
        loop_total += fare * service_charge
    loop_time = time.perf_counter() - start

    print("On the dataset (14 rows):")
    print(f"  Vectorised total : {vector_total:.2f}  ({vector_time:.6f} s)")
    print(f"  Loop total       : {loop_total:.2f}  ({loop_time:.6f} s)")
    print("  Results match    :", bool(np.isclose(vector_total, loop_total)))

    # Repeat the fares so the timing difference is visible at scale.
    big_fares = np.tile(fares, 10_000)
    start = time.perf_counter()
    big_vector = np.sum(big_fares * service_charge)
    big_vector_time = time.perf_counter() - start

    start = time.perf_counter()
    big_loop = 0.0
    for fare in big_fares:
        big_loop += fare * service_charge
    big_loop_time = time.perf_counter() - start

    print(f"\nOn {len(big_fares):,} values:")
    print(f"  Vectorised total : {big_vector:.2f}  ({big_vector_time:.6f} s)")
    print(f"  Loop total       : {big_loop:.2f}  ({big_loop_time:.6f} s)")
    print("  Results match    :", bool(np.isclose(big_vector, big_loop)))
    if big_vector_time > 0:
        print(f"  Speed-up         : {big_loop_time / big_vector_time:.1f}x")


def main():
    df = load_and_inspect()
    df = clean_data(df)
    filter_sort_aggregate(df)
    compare_numpy_vs_loop(df)


if __name__ == "__main__":
    main()
