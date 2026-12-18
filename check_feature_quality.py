import pandas as pd
import numpy as np

from pathlib import Path

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "dataset" / "features" / "features.csv"

OUTPUT_DIR = BASE_DIR / "dataset" / "features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

exclude = [
    "label",
    "image_path",
    "mask_valid"
]

feature_columns = [
    col for col in df.columns
    if col not in exclude
]

print("\n====================================")
print("FEATURE QUALITY ANALYSIS")
print("====================================")

print("Dataset rows:", len(df))
print("Numerical features:", len(feature_columns))


# ==========================================
# 1. FEATURE SUMMARY
# ==========================================

summary = df[feature_columns].describe().T

summary["missing"] = df[feature_columns].isnull().sum()

summary["unique_values"] = (
    df[feature_columns].nunique()
)

summary.to_csv(
    OUTPUT_DIR / "feature_summary.csv"
)

print("\nFeature summary saved.")


# ==========================================
# 2. CONSTANT FEATURES
# ==========================================

constant_features = [
    col for col in feature_columns
    if df[col].nunique() <= 1
]

print("\nConstant features:")

if constant_features:
    for feature in constant_features:
        print("-", feature)
else:
    print("None")


# ==========================================
# 3. EXTREME VALUES
# ==========================================

extreme_results = []

for feature in feature_columns:

    values = df[feature].dropna()

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    count = (
        (values < lower) |
        (values > upper)
    ).sum()

    extreme_results.append({
        "feature": feature,
        "extreme_count": int(count),
        "minimum": values.min(),
        "maximum": values.max()
    })

extreme_df = pd.DataFrame(extreme_results)

extreme_df.to_csv(
    OUTPUT_DIR / "extreme_values.csv",
    index=False
)

print("\nExtreme value analysis saved.")


# ==========================================
# 4. RELIABLE VS UNRELIABLE MASKS
# ==========================================

mask_comparison = df.groupby(
    "mask_valid"
)[feature_columns].mean().T

mask_comparison.columns = [
    "Unreliable_Mask",
    "Reliable_Mask"
]

mask_comparison["Difference"] = (
    mask_comparison["Reliable_Mask"] -
    mask_comparison["Unreliable_Mask"]
)

mask_comparison.to_csv(
    OUTPUT_DIR / "mask_comparison.csv"
)

print("\nMask comparison saved.")


# ==========================================
# 5. CLASS-WISE FEATURE ANALYSIS
# ==========================================

class_summary = df.groupby(
    "label"
)[feature_columns].mean()

class_summary.to_csv(
    OUTPUT_DIR / "class_feature_means.csv"
)

print("\nClass-wise feature analysis saved.")


# ==========================================
# 6. COLOUR FEATURE ANALYSIS
# ==========================================

colour_features = [
    col for col in feature_columns
    if col.startswith("colour_")
]

colour_summary = df.groupby(
    "label"
)[colour_features].mean()

colour_summary.to_csv(
    OUTPUT_DIR / "colour_feature_analysis.csv"
)

print("\nColour feature analysis saved.")


# ==========================================
# 7. FINAL REPORT
# ==========================================

print("\n====================================")
print("QUALITY ANALYSIS COMPLETED")
print("====================================")

print("Constant features:", len(constant_features))

print(
    "Reliable masks:",
    int((df["mask_valid"] == 1).sum())
)

print(
    "Unreliable masks:",
    int((df["mask_valid"] == 0).sum())
)

print("\nGenerated reports:")

for file in OUTPUT_DIR.glob("*.csv"):

    if file.name != "features.csv":
        print("-", file.name)

print("\nAll original features.csv data preserved.")