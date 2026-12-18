import cv2
import numpy as np
import pandas as pd
import sys

from pathlib import Path
from tqdm import tqdm
from skimage.feature import graycomatrix, graycoprops
from skimage.morphology import skeletonize
from scipy.ndimage import convolve


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset" / "processed"
OUTPUT_DIR = BASE_DIR / "dataset" / "features"

OUTPUT_FILE = OUTPUT_DIR / "features.csv"
ERROR_FILE = OUTPUT_DIR / "extraction_errors.csv"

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

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png"
}


# ==================================================
# IMAGE LOADING
# ==================================================

def load_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read image")

    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    return image


# ==================================================
# ESTIMATED REGION DETECTION
# ==================================================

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

    kernel = np.ones(
        (3, 3),
        np.uint8
    )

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

    area_ratio = area / (height * width)

    # Reject obviously unreliable regions.
    if area_ratio < 0.01 or area_ratio > 0.90:

        return empty_mask, False

    cv2.drawContours(
        empty_mask,
        [largest],
        -1,
        255,
        -1
    )

    return empty_mask, True


# ==================================================
# TEXTURE FEATURES - 6
# ==================================================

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
        angles=[
            0,
            np.pi / 4,
            np.pi / 2
        ],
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

        values = graycoprops(
            glcm,
            prop
        )

        features[f"texture_{prop}"] = float(
            np.mean(values)
        )

    return features


# ==================================================
# SHAPE AND SIZE FEATURES - 8
# ==================================================

def extract_shape(mask):

    features = {}

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:

        return {
            "shape_area": 0.0,
            "shape_perimeter": 0.0,
            "shape_circularity": 0.0,
            "shape_aspect_ratio": 0.0,
            "size_width": 0.0,
            "size_height": 0.0,
            "size_area": 0.0,
            "size_bbox_area": 0.0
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

    x, y, w, h = cv2.boundingRect(
        contour
    )

    circularity = (
        (4 * np.pi * area) / (perimeter ** 2)
        if perimeter > 0 else 0
    )

    features["shape_area"] = float(area)

    features["shape_perimeter"] = float(
        perimeter
    )

    features["shape_circularity"] = float(
        circularity
    )

    features["shape_aspect_ratio"] = (
        float(w / h) if h > 0 else 0.0
    )

    features["size_width"] = w / IMAGE_SIZE

    features["size_height"] = h / IMAGE_SIZE

    features["size_area"] = (
        area / (IMAGE_SIZE * IMAGE_SIZE)
    )

    features["size_bbox_area"] = (
        (w * h) / (IMAGE_SIZE * IMAGE_SIZE)
    )

    return features


# ==================================================
# VEIN FEATURES - 9
# ==================================================

def extract_vein_features(gray, mask):

    features = {}

    blackhat_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (9, 9)
    )

    blackhat = cv2.morphologyEx(
        gray,
        cv2.MORPH_BLACKHAT,
        blackhat_kernel
    )

    blackhat[mask == 0] = 0

    _, threshold = cv2.threshold(
        blackhat,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    threshold[mask == 0] = 0

    skeleton = skeletonize(
        threshold > 0
    ).astype(np.uint8)

    neighbors = convolve(
        skeleton,
        np.ones((3, 3), dtype=np.uint8),
        mode="constant"
    )

    skeleton_pixels = int(
        np.sum(skeleton)
    )

    branch_points = int(
        np.sum(
            (skeleton == 1) &
            (neighbors >= 4)
        )
    )

    endpoint_count = int(
        np.sum(
            (skeleton == 1) &
            (neighbors == 2)
        )
    )

    leaf_area = max(
        int(np.count_nonzero(mask)),
        1
    )

    features["vein_length_estimate"] = (
        skeleton_pixels
    )

    features["vein_density"] = (
        skeleton_pixels / leaf_area
    )

    features["vein_branching_estimate"] = (
        branch_points
    )

    features["vein_endpoints_estimate"] = (
        endpoint_count
    )

    h, w = skeleton.shape

    regions = [
        skeleton[:h//2, :w//2],
        skeleton[:h//2, w//2:],
        skeleton[h//2:, :w//2],
        skeleton[h//2:, w//2:]
    ]

    for i, region in enumerate(regions):

        features[
            f"vein_distribution_{i+1}"
        ] = int(np.sum(region))

    return features


# ==================================================
# EDGE FEATURES - 4
# ==================================================

def extract_edge_features(gray, mask):

    edges = cv2.Canny(
        gray,
        50,
        150
    )

    edges[mask == 0] = 0

    edge_count = int(
        np.count_nonzero(edges)
    )

    area = max(
        int(np.count_nonzero(mask)),
        1
    )

    gradient_x = cv2.Sobel(
        gray,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    gradient_y = cv2.Sobel(
        gray,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    magnitude = np.sqrt(
        gradient_x ** 2 +
        gradient_y ** 2
    )

    valid_pixels = magnitude[mask > 0]

    edge_strength = (
        float(np.mean(valid_pixels))
        if len(valid_pixels) > 0 else 0.0
    )

    edge_density = edge_count / area

    features = {}

    features["edge_count"] = edge_count

    features["edge_density"] = edge_density

    features["edge_strength"] = edge_strength

    features["edge_irregularity"] = edge_density

    return features


# ==================================================
# COLOUR FEATURES - 6
# ==================================================

def extract_colour_features(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # Whole-image statistics are used here because
    # no reliable leaf segmentation is available.

    pixels = hsv.reshape(
        -1,
        3
    )

    features = {}

    channels = [
        "H",
        "S",
        "V"
    ]

    for i, channel in enumerate(channels):

        features[
            f"colour_{channel}_mean"
        ] = float(
            np.mean(pixels[:, i])
        )

        features[
            f"colour_{channel}_std"
        ] = float(
            np.std(pixels[:, i])
        )

    return features


# ==================================================
# COMPLETE FEATURE EXTRACTION - 32 FEATURES
# ==================================================

def extract_features(image_path):

    image = load_image(
        image_path
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    mask, mask_valid = detect_leaf_region(
        image
    )

    features = {}

    # 6 texture features
    features.update(
        extract_texture(gray)
    )

    # 8 shape and size features
    features.update(
        extract_shape(mask)
    )

    # 9 vein features
    features.update(
        extract_vein_features(
            gray,
            mask
        )
    )

    # 4 edge features
    features.update(
        extract_edge_features(
            gray,
            mask
        )
    )

    # 6 colour features
    features.update(
        extract_colour_features(image)
    )

    features["mask_valid"] = int(
        mask_valid
    )

    return features


# ==================================================
# PROCESS ALL DATASET IMAGES
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    errors = []

    total_images = 0

    for class_name in CLASSES:

        if class_name == "Non_Chilli":

            class_dir = (
                DATASET_DIR / "Non_Chilli"
            )

        else:

            class_dir = (
                DATASET_DIR /
                "Chilli" /
                class_name
            )

        if not class_dir.exists():

            print(
                "Missing folder:",
                class_dir
            )

            continue

        images = sorted([
            p for p in class_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ])

        total_images += len(images)

    print("\n======================================")
    print("FULL DATASET FEATURE EXTRACTION")
    print("======================================")

    print("Classes:", len(CLASSES))
    print("Total images found:", total_images)
    print("Expected images: 14000")
    print("Features: 32")
    print("======================================\n")

    if total_images == 0:

        print("No images found. Check dataset folders.")
        return

    for class_name in CLASSES:

        if class_name == "Non_Chilli":

            class_dir = (
                DATASET_DIR / "Non_Chilli"
            )

        else:

            class_dir = (
                DATASET_DIR /
                "Chilli" /
                class_name
            )

        if not class_dir.exists():

            continue

        images = sorted([
            p for p in class_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ])

        print(
            f"\nProcessing {class_name}: "
            f"{len(images)} images"
        )

        successful = 0
        failed = 0

        for image_path in tqdm(
            images,
            desc=class_name
        ):

            try:

                features = extract_features(
                    image_path
                )

                features["label"] = class_name

                features["image_path"] = str(
                    image_path
                )

                rows.append(features)

                successful += 1

            except Exception as error:

                failed += 1

                errors.append({
                    "image_path": str(image_path),
                    "label": class_name,
                    "error": str(error)
                })

        print(
            f"{class_name} completed | "
            f"Success: {successful} | "
            f"Failed: {failed}"
        )

        # Save progress after every class.
        if rows:

            pd.DataFrame(rows).to_csv(
                OUTPUT_FILE,
                index=False
            )

    # Final save
    if rows:

        dataframe = pd.DataFrame(rows)

        dataframe.to_csv(
            OUTPUT_FILE,
            index=False
        )

    if errors:

        pd.DataFrame(errors).to_csv(
            ERROR_FILE,
            index=False
        )

    print("\n======================================")
    print("FEATURE EXTRACTION COMPLETED")
    print("======================================")

    print("Total images found:", total_images)

    print("Successfully processed:", len(rows))

    print("Failed images:", len(errors))

    print(
        "Numerical features:",
        len([
            c for c in rows[0]
            if c not in [
                "label",
                "image_path",
                "mask_valid"
            ]
        ]) if rows else 0
    )

    if rows:

        print(
            "Reliable region detections:",
            sum(r["mask_valid"] for r in rows)
        )

        print(
            "Unreliable region detections:",
            sum(
                1 - r["mask_valid"]
                for r in rows
            )
        )

    print("\nOutput file:")
    print(OUTPUT_FILE)

    if errors:

        print("\nError report:")
        print(ERROR_FILE)

    print("\n======================================")


if __name__ == "__main__":

    main()