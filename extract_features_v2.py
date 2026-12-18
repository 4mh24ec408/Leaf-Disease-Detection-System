import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm
from skimage.feature import graycomatrix, graycoprops
from skimage.morphology import skeletonize
from scipy.ndimage import convolve


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset" / "processed"
OUTPUT_DIR = BASE_DIR / "dataset" / "features"

OUTPUT_FILE = OUTPUT_DIR / "features_v2.csv"
ERROR_FILE = OUTPUT_DIR / "extraction_errors_v2.csv"

IMAGE_SIZE = 224

CLASSES = [
    "Bacterial_Spot",
    "Cercospora_Leaf_Spot",
    "Curl_Virus",
    "Healthy_Leaf",
    "Nutrition_Deficiency",
    "Powdery_Mildew",
    "Non_Chilli"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ==========================================
# IMAGE LOADING
# ==========================================

def load_image(path):

    image = cv2.imread(str(path))

    if image is None:
        raise ValueError("Unable to read image")

    return cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )


# ==========================================
# ESTIMATED REGION DETECTION
# ==========================================

def detect_leaf_region(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    lower = np.array([5, 25, 20])
    upper = np.array([100, 255, 255])

    mask = cv2.inRange(
        hsv,
        lower,
        upper
    )

    kernel = np.ones((3, 3), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    height, width = image.shape[:2]

    empty_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    if not contours:
        return empty_mask, False

    largest = max(
        contours,
        key=cv2.contourArea
    )

    area = cv2.contourArea(largest)

    ratio = area / (height * width)

    if ratio < 0.01 or ratio > 0.90:
        return empty_mask, False

    cv2.drawContours(
        empty_mask,
        [largest],
        -1,
        255,
        -1
    )

    return empty_mask, True


# ==========================================
# SELECT MEASUREMENT REGION
# ==========================================

def get_measurement_mask(mask, mask_valid):

    if mask_valid:
        return mask

    # Fallback to the complete image.
    return np.ones(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.uint8
    ) * 255


# ==========================================
# TEXTURE FEATURES - 6
# ==========================================

def extract_texture(gray):

    resized = cv2.resize(
        gray,
        (112, 112)
    )

    quantized = (
        resized // 16
    ).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2],
        levels=16,
        symmetric=True,
        normed=True
    )

    properties = [
        "contrast",
        "homogeneity",
        "energy",
        "correlation",
        "ASM",
        "dissimilarity"
    ]

    features = {}

    for prop in properties:

        values = graycoprops(glcm, prop)

        features[f"texture_{prop}"] = float(
            np.mean(values)
        )

    return features


# ==========================================
# SHAPE AND SIZE FEATURES - 8
# ==========================================

def extract_shape(mask, mask_valid):

    names = [
        "shape_area",
        "shape_perimeter",
        "shape_circularity",
        "shape_aspect_ratio",
        "size_width",
        "size_height",
        "size_area",
        "size_bbox_area"
    ]

    if not mask_valid:

        return {
            name: np.nan
            for name in names
        }

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:

        return {
            name: np.nan
            for name in names
        }

    contour = max(
        contours,
        key=cv2.contourArea
    )

    area = cv2.contourArea(contour)

    perimeter = cv2.arcLength(
        contour,
        True
    )

    x, y, w, h = cv2.boundingRect(contour)

    circularity = (
        4 * np.pi * area / (perimeter ** 2)
        if perimeter > 0 else np.nan
    )

    return {
        "shape_area": float(area),
        "shape_perimeter": float(perimeter),
        "shape_circularity": float(circularity),
        "shape_aspect_ratio": float(w / h) if h else np.nan,
        "size_width": float(w / IMAGE_SIZE),
        "size_height": float(h / IMAGE_SIZE),
        "size_area": float(area / (IMAGE_SIZE ** 2)),
        "size_bbox_area": float((w * h) / (IMAGE_SIZE ** 2))
    }


# ==========================================
# VEIN FEATURES - 9
# ==========================================

def extract_vein_features(gray, measurement_mask):

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (9, 9)
    )

    blackhat = cv2.morphologyEx(
        gray,
        cv2.MORPH_BLACKHAT,
        kernel
    )

    blackhat[measurement_mask == 0] = 0

    _, threshold = cv2.threshold(
        blackhat,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    threshold[measurement_mask == 0] = 0

    skeleton = skeletonize(
        threshold > 0
    ).astype(np.uint8)

    neighbors = convolve(
        skeleton,
        np.ones((3, 3), dtype=np.uint8),
        mode="constant"
    )

    skeleton_pixels = int(np.sum(skeleton))

    branch_points = int(
        np.sum(
            (skeleton == 1) &
            (neighbors >= 4)
        )
    )

    endpoints = int(
        np.sum(
            (skeleton == 1) &
            (neighbors == 2)
        )
    )

    area = max(
        int(np.count_nonzero(measurement_mask)),
        1
    )

    h, w = skeleton.shape

    regions = [
        skeleton[:h//2, :w//2],
        skeleton[:h//2, w//2:],
        skeleton[h//2:, :w//2],
        skeleton[h//2:, w//2:]
    ]

    features = {
        "vein_length_estimate": skeleton_pixels,
        "vein_density": skeleton_pixels / area,
        "vein_branching_estimate": branch_points,
        "vein_endpoints_estimate": endpoints
    }

    for i, region in enumerate(regions):

        features[
            f"vein_distribution_{i+1}"
        ] = int(np.sum(region))

    return features


# ==========================================
# EDGE FEATURES - 4
# ==========================================

def extract_edge_features(gray, measurement_mask):

    edges = cv2.Canny(
        gray,
        50,
        150
    )

    edges[measurement_mask == 0] = 0

    edge_count = int(
        np.count_nonzero(edges)
    )

    area = max(
        int(np.count_nonzero(measurement_mask)),
        1
    )

    gx = cv2.Sobel(
        gray,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    gy = cv2.Sobel(
        gray,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    magnitude = np.sqrt(
        gx ** 2 + gy ** 2
    )

    valid = magnitude[measurement_mask > 0]

    strength = (
        float(np.mean(valid))
        if len(valid) else 0.0
    )

    density = edge_count / area

    # Distinct edge irregularity measure:
    # Variation in edge counts across four regions.
    h, w = edges.shape

    regions = [
        edges[:h//2, :w//2],
        edges[:h//2, w//2:],
        edges[h//2:, :w//2],
        edges[h//2:, w//2:]
    ]

    regional_counts = [
        np.count_nonzero(region)
        for region in regions
    ]

    irregularity = (
        float(np.std(regional_counts) /
              (np.mean(regional_counts) + 1))
    )

    return {
        "edge_count": edge_count,
        "edge_density": float(density),
        "edge_strength": strength,
        "edge_irregularity": irregularity
    }


# ==========================================
# COLOUR FEATURES - 6
# ==========================================

def extract_colour_features(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    pixels = hsv.reshape(-1, 3)

    features = {}

    for i, channel in enumerate(["H", "S", "V"]):

        features[f"colour_{channel}_mean"] = float(
            np.mean(pixels[:, i])
        )

        features[f"colour_{channel}_std"] = float(
            np.std(pixels[:, i])
        )

    return features


# ==========================================
# COMPLETE EXTRACTION - 32 FEATURES
# ==========================================

def extract_features(image_path):

    image = load_image(image_path)

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    mask, mask_valid = detect_leaf_region(image)

    measurement_mask = get_measurement_mask(
        mask,
        mask_valid
    )

    features = {}

    features.update(
        extract_texture(gray)
    )

    features.update(
        extract_shape(mask, mask_valid)
    )

    features.update(
        extract_vein_features(
            gray,
            measurement_mask
        )
    )

    features.update(
        extract_edge_features(
            gray,
            measurement_mask
        )
    )

    features.update(
        extract_colour_features(image)
    )

    features["mask_valid"] = int(mask_valid)

    return features


# ==========================================
# FULL DATASET PROCESSING
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []
    errors = []

    total = 0

    print("\nFEATURE EXTRACTION V2 STARTED\n")

    for class_name in CLASSES:

        class_dir = (
            DATASET_DIR / "Non_Chilli"
            if class_name == "Non_Chilli"
            else DATASET_DIR / "Chilli" / class_name
        )

        if not class_dir.exists():
            print("Missing folder:", class_dir)
            continue

        images = sorted([
            p for p in class_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ])

        print(f"\n{class_name}: {len(images)} images")

        for image_path in tqdm(images, desc=class_name):

            try:

                features = extract_features(image_path)

                features["label"] = class_name
                features["image_path"] = str(image_path)

                rows.append(features)

                total += 1

            except Exception as error:

                errors.append({
                    "image_path": str(image_path),
                    "label": class_name,
                    "error": str(error)
                })

        # Save progress after every class.
        if rows:

            pd.DataFrame(rows).to_csv(
                OUTPUT_FILE,
                index=False
            )

    if errors:

        pd.DataFrame(errors).to_csv(
            ERROR_FILE,
            index=False
        )

    print("\n================================")
    print("EXTRACTION V2 COMPLETED")
    print("================================")

    print("Successfully processed:", total)
    print("Failed images:", len(errors))
    print("Numerical features:", 32)

    if rows:

        valid = sum(
            row["mask_valid"]
            for row in rows
        )

        print("Reliable masks:", valid)
        print("Unreliable masks:", len(rows) - valid)

    print("\nOutput:", OUTPUT_FILE)


if __name__ == "__main__":

    main()