# Lab 2 — Data Cleaning & Manipulation with NumPy and Pandas (CO2)

## Problem statement
Load a real-world dataset (e.g., Titanic or retail sales) into a Pandas
DataFrame; inspect its structure; handle missing values, duplicates and
incorrect data types; then filter, sort, group and aggregate the data.
Compare a NumPy vectorised calculation with an equivalent Python loop.

*Source: CSE Fundamentals — Practical Delivery Plan, Session 2, CO2.*

## Files in this folder
| File | Purpose |
|---|---|
| `README.md` | This problem statement |
| `dataset.csv` | Sample Titanic-style dataset (missing values, duplicates, bad dtypes) |
| `solution.py` | Complete working solution |
| `cleaned_dataset.csv` | Generated — the dataset after cleaning |
| `summary_by_class.csv` | Generated — aggregated results by passenger class |

## How to run
Requires `pandas` and `numpy`:
```bat
pip install pandas numpy
cd %USERPROFILE%\Desktop\Lab_2
python solution.py
```

## What the solution does
1. Loads `dataset.csv` and inspects shape, head, dtypes, missing values and duplicates.
2. Removes duplicate rows, converts `Fare` (values like `$7.25`) and `Age`
   (values like `unknown`) to numeric, fills missing numerics with the median
   and missing categories with the mode.
3. Filters survivors with fare above 20, sorts by fare, and groups by passenger
   class to aggregate passenger counts, survivors, average fare and average age.
4. Compares a NumPy vectorised calculation against an equivalent Python loop,
   checking that both give the same result and reporting the speed-up.
