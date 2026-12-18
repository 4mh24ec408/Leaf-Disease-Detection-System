import uuid
import cv2
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from flask import Flask, request, render_template_string, send_from_directory
from werkzeug.utils import secure_filename
from sklearn.model_selection import train_test_split

from preprocess import preprocess_image
from extract_features_v2 import extract_features


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "random_forest_v1.pkl"
FEATURE_PATH = BASE_DIR / "models" / "feature_columns.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "features" / "features_v2.csv"

UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_FILE_SIZE = 10 * 1024 * 1024
TARGET_ACCEPTED_ACCURACY = 0.95

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not FEATURE_PATH.exists():
    raise FileNotFoundError(f"Feature columns not found: {FEATURE_PATH}")

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Feature dataset not found: {DATASET_PATH}")

model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURE_PATH)

classes = model.named_steps["classifier"].classes_

print("Model loaded successfully.")
print("Number of features:", len(feature_columns))
print("Classes:", list(classes))


# ==========================================
# CALIBRATE CONFIDENCE THRESHOLD
# ==========================================

def calibrate_threshold():

    print("Calibrating confidence threshold...")

    df = pd.read_csv(DATASET_PATH)

    X = df[feature_columns]
    y = df["label"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=42
    )

    probabilities = model.predict_proba(X_val)

    predictions = classes[np.argmax(probabilities, axis=1)]
    confidence = np.max(probabilities, axis=1)

    correct = predictions == y_val.to_numpy()

    for threshold in np.sort(np.unique(confidence)):

        accepted = confidence >= threshold

        if np.sum(accepted) == 0:
            continue

        accepted_accuracy = np.mean(correct[accepted])

        if accepted_accuracy >= TARGET_ACCEPTED_ACCURACY:
            print("Confidence threshold:", round(float(threshold), 4))
            print("Validation accepted accuracy:", round(float(accepted_accuracy), 4))
            print("Validation coverage:", round(float(np.mean(accepted)), 4))

            return float(threshold)

    print("No threshold achieved the target accuracy.")
    print("Uncertain predictions will be flagged.")

    return 1.01


CONFIDENCE_THRESHOLD = calibrate_threshold()

# ==========================================
# IMAGE VALIDATION
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ==========================================
# IMAGE PREDICTION
# ==========================================

def predict_image(image_path):

    temporary_path = None

    try:
        # Preprocess the uploaded image
        enhanced_image, normalized_image = preprocess_image(image_path)

        if enhanced_image is None:
            raise ValueError("Unable to process this image.")

        # Save preprocessed image temporarily
        temporary_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}_processed.jpg"

        if not cv2.imwrite(str(temporary_path), enhanced_image):
            raise ValueError("Could not save the processed image.")

        # Extract the 32 features
        extracted_features = extract_features(str(temporary_path))

        # Arrange features in the exact training order
        input_data = pd.DataFrame(
            [[extracted_features.get(feature, np.nan)
              for feature in feature_columns]],
            columns=feature_columns
        )

        # Predict class and confidence
        probabilities = model.predict_proba(input_data)[0]

        predicted_index = int(np.argmax(probabilities))
        predicted_class = str(classes[predicted_index])
        confidence = float(probabilities[predicted_index])

        # Check segmentation mask quality
        mask_valid = extracted_features.get("mask_valid", False)

        # Decide whether to accept the prediction
        if confidence < CONFIDENCE_THRESHOLD:
            status = "Uncertain"
        elif predicted_class == "Non_Chilli":
            status = "Non-Chilli Image"
        else:
            status = "Prediction Successful"

        return {
            "prediction": predicted_class,
            "confidence": confidence,
            "status": status,
            "mask_valid": bool(mask_valid)
        }

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

# ==========================================
# WEBSITE INTERFACE
# ==========================================

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Chilli Disease Detection</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>
        body {
            font-family: Arial, sans-serif;
            background: #f1f5f1;
            text-align: center;
            padding: 25px;
        }

        .container {
            background: white;
            max-width: 550px;
            margin: auto;
            padding: 25px;
            border-radius: 12px;
            box-shadow: 0 3px 12px rgba(0,0,0,0.12);
        }

        h1 {
            color: #237a35;
        }

        input, button {
            margin: 12px;
            padding: 12px;
        }

        button {
            background: #237a35;
            color: white;
            border: none;
            border-radius: 6px;
            cursor: pointer;
        }

        img {
            max-width: 100%;
            margin-top: 15px;
            border-radius: 8px;
        }

        .result {
            background: #edf7ed;
            padding: 15px;
            margin-top: 20px;
            border-radius: 8px;
        }

        .error {
            color: red;
        }
    </style>
</head>

<body>
    <div class="container">

        <h1>Chilli AI Disease Detection</h1>

        <p>Upload a chilli leaf image for classification.</p>

        <form method="POST" enctype="multipart/form-data">

            <input
                type="file"
                name="image"
                accept=".jpg,.jpeg,.png"
                required
            >

            <br>

            <button type="submit">Predict Disease</button>

        </form>

        {% if error %}
            <p class="error">{{ error }}</p>
        {% endif %}

        {% if result %}

            <div class="result">

                <h2>Prediction Result</h2>

                <p>
                    <strong>Class:</strong>
                    {{ result.prediction }}
                </p>

                <p>
                    <strong>Confidence:</strong>
                    {{ "%.2f"|format(result.confidence * 100) }}%
                </p>

                <p>
                    <strong>Status:</strong>
                    {{ result.status }}
                </p>

                {% if not result.mask_valid %}
                    <p>Warning: Leaf segmentation mask may be unreliable.</p>
                {% endif %}

               {% if image_url %}
    <img src="{{ image_url }}" alt="Uploaded image">
{% endif %}

</div>
{% endif %}

</div>
</body>
</html>
"""

# ==========================================
# FLASK ROUTES
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None
    image_url = None

    if request.method == "POST":

        uploaded_file = request.files.get("image")

        if uploaded_file is None or uploaded_file.filename == "":
            error = "Please select an image."

        elif not allowed_file(uploaded_file.filename):
            error = "Only JPG, JPEG and PNG images are allowed."

        else:
            filename = secure_filename(uploaded_file.filename)

            saved_filename = f"{uuid.uuid4().hex}_{filename}"
            image_path = UPLOAD_FOLDER / saved_filename

            try:
                uploaded_file.save(str(image_path))

                result = predict_image(str(image_path))
                image_url = f"/uploads/{saved_filename}"

            except Exception as exc:
                error = f"Prediction failed: {exc}"

                if image_path.exists():
                    image_path.unlink()

    return render_template_string(
        HTML_PAGE,
        result=result,
        error=error,
        image_url=image_url
    )


@app.route("/uploads/<filename>")
def uploaded_file(filename):

    return send_from_directory(UPLOAD_FOLDER, filename)


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == "__main__":

    print("Starting Chilli AI Disease Detection...")
    print("Open http://127.0.0.1:5000 in your browser.")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )