import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "features" / "features_v2.csv"
MODEL_PATH = BASE_DIR / "models" / "random_forest_v1.pkl"

OUTPUT_PATH = BASE_DIR / "models" / "feature_importance.csv"

# ==========================================
# LOAD DATASET AND MODEL
# ==========================================

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH)

model = joblib.load(MODEL_PATH)

EXCLUDED = ["label", "image_path", "mask_valid"]

FEATURES = [
    c for c in df.select_dtypes(include=np.number).columns
    if c not in EXCLUDED
]

X = df[FEATURES].replace([np.inf, -np.inf], np.nan)
y = df["label"].astype(str)

# ==========================================
# RECREATE VALIDATION SPLIT
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)

# ==========================================
# RANDOM FOREST FEATURE IMPORTANCE
# ==========================================

print("\nCalculating Random Forest importance...")

imputer = model.named_steps["imputer"]
classifier = model.named_steps["classifier"]

transformed_names = imputer.get_feature_names_out(FEATURES)

importance_df = pd.DataFrame({
    "Feature": transformed_names,
    "Importance": classifier.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# ==========================================
# PERMUTATION IMPORTANCE
# ==========================================

print("\nCalculating permutation importance...")
print("This may take some time.")

result = permutation_importance(
    model,
    X_val,
    y_val,
    scoring="f1_macro",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "Feature": FEATURES,
    "Permutation_Importance": result.importances_mean,
    "Standard_Deviation": result.importances_std
})

permutation_df = permutation_df.sort_values(
    by="Permutation_Importance",
    ascending=False
)

# ==========================================
# SAVE RESULTS
# ==========================================

importance_df.to_csv(
    BASE_DIR / "models" / "random_forest_importance.csv",
    index=False
)

permutation_df.to_csv(
    OUTPUT_PATH,
    index=False
)

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n================================")
print("RANDOM FOREST FEATURE IMPORTANCE")
print("================================")

print(importance_df.to_string(index=False))

print("\n================================")
print("PERMUTATION FEATURE IMPORTANCE")
print("================================")

print(permutation_df.to_string(index=False))

print("\n================================")
print("ANALYSIS COMPLETED")
print("================================")

print("Saved:", OUTPUT_PATH)
print("Saved: models/random_forest_importance.csv")