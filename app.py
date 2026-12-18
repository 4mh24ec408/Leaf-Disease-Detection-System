import uuid
import cv2
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from flask import (
    Flask,
    request,
    render_template_string,
    send_from_directory
)

from werkzeug.utils import secure_filename

from sklearn.model_selection import train_test_split

from preprocess import preprocess_image
from extract_features_v2 import extract_features


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "random_forest_v1.pkl"

FEATURE_PATH = BASE_DIR / "models" / "feature_columns.pkl"

DATASET_PATH = (
    BASE_DIR / "dataset" / "features" / "features_v2.csv"
)

UPLOAD_FOLDER = BASE_DIR / "temp_uploads"

STATIC_FOLDER = BASE_DIR / "website" / "static"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

STATIC_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

MAX_FILE_SIZE = 10 * 1024 * 1024

TARGET_ACCEPTED_ACCURACY = 0.95


# ==========================================
# FLASK APPLICATION
# ==========================================

app = Flask(
    __name__,
    static_folder=str(STATIC_FOLDER),
    static_url_path="/static"
)

app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not FEATURE_PATH.exists():
    raise FileNotFoundError(
        f"Feature columns not found: {FEATURE_PATH}"
    )

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Feature dataset not found: {DATASET_PATH}"
    )

model = joblib.load(MODEL_PATH)

feature_columns = joblib.load(FEATURE_PATH)

classes = model.named_steps["classifier"].classes_

print("\nModel loaded successfully.")

print("Number of features:", len(feature_columns))

print("Classes:", list(classes))


# ==========================================
# CONFIDENCE THRESHOLD CALIBRATION
# ==========================================

def calibrate_threshold():

    print("\nCalibrating confidence threshold...")

    df = pd.read_csv(DATASET_PATH)

    if "label" not in df.columns:
        raise ValueError(
            "Dataset does not contain label column."
        )

    missing = [
        feature
        for feature in feature_columns
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset features: {missing}"
        )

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

    predictions = classes[
        np.argmax(probabilities, axis=1)
    ]

    confidence = np.max(probabilities, axis=1)

    correct = predictions == y_val.to_numpy()

    for threshold in np.sort(np.unique(confidence)):

        accepted = confidence >= threshold

        if np.sum(accepted) == 0:
            continue

        accepted_accuracy = np.mean(
            correct[accepted]
        )

        if accepted_accuracy >= TARGET_ACCEPTED_ACCURACY:

            print(
                "Confidence threshold:",
                round(float(threshold), 4)
            )

            print(
                "Accepted accuracy:",
                round(float(accepted_accuracy), 4)
            )

            print(
                "Validation coverage:",
                round(float(np.mean(accepted)), 4)
            )

            return float(threshold)

    print("No threshold achieved target accuracy.")

    return 1.01


CONFIDENCE_THRESHOLD = calibrate_threshold()


# ==========================================
# IMAGE VALIDATION
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ==========================================
# IMAGE PREDICTION
# ==========================================

def predict_image(image_path):

    temporary_path = None

    try:

        enhanced_image, normalized_image = preprocess_image(
            image_path
        )

        if enhanced_image is None:

            raise ValueError(
                "Unable to process uploaded image."
            )

        temporary_path = (
            UPLOAD_FOLDER /
            f"{uuid.uuid4().hex}_processed.jpg"
        )

        if not cv2.imwrite(
            str(temporary_path),
            enhanced_image
        ):

            raise ValueError(
                "Could not save processed image."
            )

        # ----------------------------------
        # FEATURE EXTRACTION
        # ----------------------------------

        extracted_features = extract_features(
            str(temporary_path)
        )

        if extracted_features is None:

            raise ValueError(
                "Feature extraction returned no data."
            )

        if not isinstance(extracted_features, dict):

            raise ValueError(
                "Feature extraction must return a dictionary."
            )

        # ----------------------------------
        # DEBUG FEATURE INFORMATION
        # ----------------------------------

        print("\n========== FEATURE DEBUG ==========")

        print(
            "Expected feature count:",
            len(feature_columns)
        )

        print(
            "Extracted feature count:",
            len(extracted_features)
        )

        print(
            "\nExpected features:",
            feature_columns
        )

        print(
            "\nExtracted features:",
            list(extracted_features.keys())
        )

        # ----------------------------------
        # FIND MISSING FEATURES
        # ----------------------------------

        missing_features = [
            feature
            for feature in feature_columns
            if feature not in extracted_features
        ]

        print(
            "\nMissing features:",
            missing_features
        )

        # ----------------------------------
        # CREATE MODEL INPUT
        # ----------------------------------

        input_data = pd.DataFrame(
            [[
                extracted_features.get(feature, np.nan)
                for feature in feature_columns
            ]],
            columns=feature_columns
        )

        # ----------------------------------
        # CHECK INVALID FEATURES
        # ----------------------------------

        invalid_features = []

        for feature in feature_columns:

            value = input_data[feature].iloc[0]

            try:

                numeric_value = float(value)

                if not np.isfinite(numeric_value):

                    invalid_features.append(feature)

            except (TypeError, ValueError):

                invalid_features.append(feature)

        print(
            "\nInvalid features:",
            invalid_features
        )

        print(
            "\n===================================\n"
        )

        if missing_features:

            raise ValueError(
                f"Missing extracted features: {missing_features}"
            )

        if invalid_features:

            raise ValueError(
                f"Invalid extracted features: {invalid_features}"
            )

        # ----------------------------------
        # MODEL PREDICTION
        # ----------------------------------

        probabilities = model.predict_proba(
            input_data
        )[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_class = str(
            classes[predicted_index]
        )

        confidence = float(
            probabilities[predicted_index]
        )

        mask_valid = extracted_features.get(
            "mask_valid",
            False
        )

        # ----------------------------------
        # PREDICTION STATUS
        # ----------------------------------

        if predicted_class == "Non_Chilli":

            status = "Non-Chilli Image"

        elif confidence < CONFIDENCE_THRESHOLD:

            status = "Uncertain"

        else:

            status = "Prediction Successful"

        return {

            "prediction": predicted_class,

            "confidence": confidence,

            "status": status,

            "mask_valid": bool(mask_valid)

        }

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):

            temporary_path.unlink()


# ==========================================
# WEBSITE DESIGN
# ==========================================

HTML = r"""
<!DOCTYPE html>

<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport" content="width=device-width, initial-scale=1">

<title>Chilli AI | Disease Detection</title>

<style>

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

html {
    scroll-behavior: smooth;
}

body {
    font-family: Arial, sans-serif;
    color: #174b27;
    min-height: 100vh;
}

.hero {

    min-height: 100vh;

    background:
        linear-gradient(
            rgba(0, 30, 10, 0.25),
            rgba(0, 30, 10, 0.35)
        ),
        url("/static/background.jpg");

    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;

    display: flex;
    flex-direction: column;
}

.navbar {

    width: 100%;
    min-height: 85px;

    display: flex;
    align-items: center;
    justify-content: space-between;

    padding: 15px 5%;

    background: rgba(0, 65, 30, 0.94);

    border-bottom: 2px solid #75bd56;
}

.brand {

    display: flex;
    align-items: center;
    gap: 12px;
}

.brand-icon {
    font-size: 42px;
}

.brand h2 {
    font-size: 27px;
    color: white;
}

.brand p {
    font-size: 12px;
    color: #d7f5c8;
    margin-top: 4px;
}

.nav-links {
    display: flex;
    gap: 30px;
}

.nav-links a {
    color: white;
    text-decoration: none;
    font-size: 15px;
    font-weight: bold;
    transition: 0.3s;
}

.nav-links a:hover {
    color: #b6f58a;
}

.main-content {

    flex: 1;

    display: flex;
    flex-direction: column;
    align-items: center;

    padding: 40px 15px 30px;
}

.page-heading {
    text-align: center;
    margin-bottom: 30px;
}

.page-heading h1 {

    font-size: 40px;
    color: white;

    text-shadow: 2px 3px 7px black;

    margin-bottom: 12px;
}

.page-heading h1 span {
    color: #a9ed60;
}

.page-heading p {

    font-size: 18px;
    color: white;

    text-shadow: 1px 2px 5px black;
}

.upload-card {

    width: 100%;
    max-width: 700px;

    padding: 30px;

    background: rgba(245, 255, 237, 0.94);

    border: 2px solid #269b45;

    border-radius: 24px;

    box-shadow:
        0 10px 35px rgba(0,0,0,0.35),
        0 0 15px rgba(60,150,60,0.25);

    text-align: center;
}

.card-icon {
    font-size: 50px;
    margin-bottom: 8px;
}

.upload-card h2 {

    font-size: 30px;

    color: #07552a;

    margin-bottom: 8px;
}

.card-subtitle {

    font-size: 16px;

    color: #435b48;

    margin-bottom: 25px;
}

.upload-area {

    width: 100%;

    padding: 25px 15px;

    background: rgba(255,255,255,0.45);

    border: 2px dashed #389b53;

    border-radius: 15px;

    cursor: pointer;

    transition: 0.3s;
}

.upload-area:hover {

    background: #e8f8df;

    border-color: #08752f;
}

.upload-icon {

    font-size: 55px;

    color: #08752f;

    margin-bottom: 10px;
}

.upload-area p {

    font-size: 18px;

    font-weight: bold;

    color: #164c27;

    margin-bottom: 8px;
}

.upload-area small {

    font-size: 14px;

    color: #526b56;
}

input[type="file"] {

    display: block;

    width: 100%;
    max-width: 400px;

    margin: 15px auto 0;

    padding: 10px;

    background: white;

    border: 1px solid #83b88c;

    border-radius: 10px;

    color: #234c2e;
}

input[type="file"]::file-selector-button {

    background: #087d32;

    color: white;

    border: none;

    padding: 10px 16px;

    border-radius: 8px;

    cursor: pointer;

    margin-right: 10px;
}

.preview {

    display: none;

    max-width: 280px;
    width: 100%;

    max-height: 180px;

    object-fit: contain;

    margin: 18px auto 0;

    border: 3px solid white;

    border-radius: 12px;

    box-shadow: 0 3px 12px rgba(0,0,0,0.2);
}

.predict-button {

    width: 280px;
    max-width: 100%;

    padding: 15px;

    margin-top: 25px;

    background: #078b2b;

    color: white;

    border: 2px solid #006b24;

    border-radius: 14px;

    font-size: 20px;

    font-weight: bold;

    cursor: pointer;

    box-shadow: 0 5px 10px rgba(0,0,0,0.2);

    transition: 0.3s;
}

.predict-button:hover {
    background: #056321;
    transform: translateY(-2px);
}

.result {

    margin-top: 25px;

    padding: 20px;

    background: #e4f7dd;

    border: 2px solid #a3d49b;

    border-radius: 15px;
}

.result h2 {

    color: #15572b;

    font-size: 23px;

    margin-bottom: 15px;
}

.prediction-name {

    color: #08772c;

    font-size: 26px;

    font-weight: bold;

    margin-bottom: 15px;
}

.result-details {

    font-size: 16px;

    line-height: 2;

    color: #174b27;
}

.result img {

    max-width: 280px;
    width: 100%;

    max-height: 200px;

    object-fit: contain;

    border-radius: 12px;

    border: 3px solid white;

    margin-top: 15px;
}

.status {

    font-weight: bold;

    padding: 5px 10px;

    border-radius: 6px;

    display: inline-block;
}

.success {
    color: #08752f;
}

.warning {
    color: #a05a00;
}

.danger {
    color: #a00000;
}

.error {

    margin-top: 20px;

    padding: 13px;

    background: #ffe4e4;

    color: #a00000;

    border: 1px solid #e59a9a;

    border-radius: 10px;
}

.tagline {

    margin-top: 22px;

    color: #15582a;

    font-size: 17px;

    font-weight: bold;
}

.footer {

    padding: 17px;

    text-align: center;

    background: rgba(0, 65, 30, 0.94);

    color: white;

    font-size: 14px;
}

@media(max-width: 750px) {

    .navbar {
        flex-direction: column;
        gap: 15px;
        padding: 18px 10px;
    }

    .nav-links {
        gap: 18px;
        flex-wrap: wrap;
        justify-content: center;
    }

    .nav-links a {
        font-size: 13px;
    }

    .page-heading h1 {
        font-size: 29px;
    }

    .page-heading p {
        font-size: 15px;
    }

    .upload-card {
        padding: 23px 15px;
    }

    .upload-card h2 {
        font-size: 24px;
    }

    .card-subtitle {
        font-size: 14px;
    }

    .upload-area {
        padding: 20px 10px;
    }

    .tagline {
        font-size: 14px;
    }

    .hero {
        background-attachment: scroll;
    }

}

</style>

</head>

<body>

<div class="hero">

<header class="navbar">

    <div class="brand">

        <div class="brand-icon">🌿</div>

        <div>

            <h2>Chilli AI</h2>

            <p>Smart Farming • Healthy Crops</p>

        </div>

    </div>

    <nav class="nav-links">

        <a href="/">Home</a>

        <a href="#about">About</a>

        <a href="#benefits">Benefits</a>

        <a href="#contact">Contact</a>

    </nav>

</header>

<main class="main-content" id="about">

    <div class="page-heading">

        <h1>
            <span>Chilli</span> Leaf Disease Detection
        </h1>

        <p>
            AI-Based Chilli Plant Health Classification
        </p>

    </div>

    <div class="upload-card">

        <div class="card-icon">🌿</div>

        <h2>Upload Chilli Leaf Image</h2>

        <p class="card-subtitle">
            Select an image of chilli leaf and click Predict
            to check for disease.
        </p>

        <form method="POST"
              action="/predict"
              enctype="multipart/form-data">

            <div class="upload-area">

                <div class="upload-icon">☁</div>

                <p>Choose an image to upload</p>

                <small>JPG, JPEG, PNG supported</small>

                <input
                    type="file"
                    name="image"
                    id="imageInput"
                    accept=".jpg,.jpeg,.png"
                    required
                    onchange="previewImage(event)"
                >

                <img
                    id="preview"
                    class="preview"
                    alt="Uploaded chilli leaf preview"
                >

            </div>

            <button type="submit" class="predict-button">
                🔍 Predict Disease
            </button>

        </form>

        {% if error %}

            <div class="error">
                {{ error }}
            </div>

        {% endif %}

        {% if result %}

            <div class="result">

                <h2>🌿 Prediction Result</h2>

                <div class="prediction-name">
                    {{ result.prediction }}
                </div>

                <div class="result-details">

                    <p>
                        <strong>Confidence:</strong>
                        {{ "%.2f"|format(result.confidence * 100) }}%
                    </p>

                    <p>
                        <strong>Status:</strong>

                        {% if result.status == "Prediction Successful" %}

                            <span class="status success">
                                {{ result.status }}
                            </span>

                        {% elif result.status == "Non-Chilli Image" %}

                            <span class="status danger">
                                {{ result.status }}
                            </span>

                        {% else %}

                            <span class="status warning">
                                {{ result.status }}
                            </span>

                        {% endif %}

                    </p>

                    {% if not result.mask_valid %}

                        <p class="warning">
                            ⚠ Leaf segmentation mask may be unreliable.
                        </p>

                    {% endif %}

                </div>

                <img
                    src="{{ image_url }}"
                    alt="Uploaded chilli leaf"
                >

            </div>

        {% endif %}

        <div class="tagline">
            🌿 Healthy Leaves • Healthy Crops • Better Future
        </div>

    </div>

</main>

<footer class="footer" id="contact">

    <span id="benefits">
        © 2026 Chilli AI | AI-Based Plant Disease Detection
    </span>

</footer>

</div>

<script>

function previewImage(event) {

    const preview = document.getElementById("preview");

    const file = event.target.files[0];

    if (file) {

        if (preview.dataset.objectUrl) {
            URL.revokeObjectURL(preview.dataset.objectUrl);
        }

        const objectUrl = URL.createObjectURL(file);

        preview.dataset.objectUrl = objectUrl;

        preview.src = objectUrl;

        preview.style.display = "block";

    }

}

</script>

</body>

</html>
"""


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/", methods=["GET"])
def home():

    return render_template_string(
        HTML,
        result=None,
        image_url=None,
        error=None
    )


# ==========================================
# PREDICTION ROUTE
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    uploaded_file = request.files.get("image")

    if uploaded_file is None or uploaded_file.filename == "":

        return render_template_string(
            HTML,
            result=None,
            image_url=None,
            error="Please select an image."
        )

    if not allowed_file(uploaded_file.filename):

        return render_template_string(
            HTML,
            result=None,
            image_url=None,
            error="Only JPG, JPEG and PNG images are allowed."
        )

    filename = secure_filename(
        uploaded_file.filename
    )

    unique_name = (
        f"{uuid.uuid4().hex}_{filename}"
    )

    image_path = UPLOAD_FOLDER / unique_name

    try:

        uploaded_file.save(str(image_path))

        result = predict_image(str(image_path))

        return render_template_string(
            HTML,
            result=result,
            image_url=f"/uploads/{unique_name}",
            error=None
        )

    except Exception as exc:

        print("Prediction error:", exc)

        if image_path.exists():
            image_path.unlink()

        return render_template_string(
            HTML,
            result=None,
            image_url=None,
            error=f"Prediction failed: {exc}"
        )


# ==========================================
# DISPLAY UPLOADED IMAGE
# ==========================================

@app.route("/uploads/<filename>")
def uploaded_file(filename):

    return send_from_directory(
        str(UPLOAD_FOLDER),
        filename
    )


# ==========================================
# APPLICATION START
# ==========================================

if __name__ == "__main__":

    print("\nStarting Chilli AI Disease Detection...")

    print(
        "Open http://127.0.0.1:5000 in your browser."
    )

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )