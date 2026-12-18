import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#PATH CONFIGURATION

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "features" / "features_v2.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "random_forest_v1.pkl"
FEATURE_PATH = MODEL_DIR / "feature_columns.pkl"

#LOAD DATASET

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH)

print("Total images:", len(df))

#SELECT FEATURES

EXCLUDED_COLUMNS = ["label", "image_path", "mask_valid"]

FEATURES = [
col for col in df.select_dtypes(include=np.number).columns
if col not in EXCLUDED_COLUMNS
]

X = df[FEATURES].replace([np.inf, -np.inf], np.nan)
y = df["label"].astype(str)

print("Numerical features:", len(FEATURES))
print("Classes:", sorted(y.unique()))

#SPLIT DATASET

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

print("Training images:", len(X_train))
print("Validation images:", len(X_val))
print("Testing images:", len(X_test))

#BUILD MODEL

model = Pipeline([
("imputer", SimpleImputer(strategy="median", add_indicator=True)),
("classifier", RandomForestClassifier(
n_estimators=300,
min_samples_split=4,
min_samples_leaf=2,
class_weight="balanced",
random_state=42,
n_jobs=-1
))
])

#TRAIN

print("\nTraining Random Forest...")

model.fit(X_train, y_train)

print("Training completed.")

#VALIDATION

val_predictions = model.predict(X_val)

print("\nVALIDATION ACCURACY:")
print(round(accuracy_score(y_val, val_predictions) * 100, 2), "%")

#TEST

test_predictions = model.predict(X_test)

print("\nTEST ACCURACY:")
print(round(accuracy_score(y_test, test_predictions) * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")

print(classification_report(
y_test,
test_predictions,
zero_division=0
))

print("\nCONFUSION MATRIX:")

print(confusion_matrix(
y_test,
test_predictions,
labels=model.classes_
))

#SAVE MODEL

joblib.dump(model, MODEL_PATH)
joblib.dump(FEATURES, FEATURE_PATH)

print("\nMODEL SAVED SUCCESSFULLY")
print("Model:", MODEL_PATH)
print("Features:", FEATURE_PATH)