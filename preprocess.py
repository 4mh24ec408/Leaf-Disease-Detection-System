import cv2
import numpy as np

from pathlib import Path
from tqdm import tqdm


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "dataset" / "raw"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
NORMALIZED_DIR = BASE_DIR / "dataset" / "normalized"


# ==========================================
# CONFIGURATION
# ==========================================

IMAGE_SIZE = (224, 224)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

CLASSES = [
    "Bacterial_Spot",
    "Cercospora_Leaf_Spot",
    "Curl_Virus",
    "Healthy_Leaf",
    "Nutrition_Deficiency",
    "Powdery_Mildew",
    "Non_Chilli"
]


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    # STEP 1: RESIZING

    image = cv2.resize(
        image,
        IMAGE_SIZE,
        interpolation=cv2.INTER_AREA
    )

    # STEP 2: NOISE REMOVAL

    image = cv2.medianBlur(image, 3)

    # STEP 3: CONTRAST ENHANCEMENT

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l_channel)

    enhanced_lab = cv2.merge(
        (enhanced_l, a_channel, b_channel)
    )

    enhanced_image = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )

    # STEP 4: NORMALIZATION

    normalized_image = (
        enhanced_image.astype(np.float32) / 255.0
    )

    return enhanced_image, normalized_image


# ==========================================
# PROCESS DATASET
# ==========================================

def process_dataset():

    total_processed = 0
    total_failed = 0

    print("\nCHILLI AI IMAGE PREPROCESSING")
    print("=" * 45)

    for class_name in CLASSES:

        if class_name == "Non_Chilli":

            source_folder = RAW_DIR / "Non_Chilli"

            processed_folder = PROCESSED_DIR / "Non_Chilli"

            normalized_folder = NORMALIZED_DIR / "Non_Chilli"

        else:

            source_folder = RAW_DIR / "Chilli" / class_name

            processed_folder = (
                PROCESSED_DIR / "Chilli" / class_name
            )

            normalized_folder = (
                NORMALIZED_DIR / "Chilli" / class_name
            )

        if not source_folder.exists():

            print(f"\nMissing folder: {source_folder}")
            continue

        processed_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        normalized_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        images = [
            file for file in source_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(f"\nProcessing: {class_name}")
        print(f"Images found: {len(images)}")

        for image_path in tqdm(
            images,
            desc=class_name
        ):

            try:

                result = preprocess_image(image_path)

                if result is None:
                    total_failed += 1
                    continue

                processed, normalized = result

                output_jpg = (
                    processed_folder / image_path.name
                )

                output_npy = (
                    normalized_folder /
                    f"{image_path.stem}.npy"
                )

                jpg_success = cv2.imwrite(
                    str(output_jpg),
                    processed
                )

                if not jpg_success:
                    total_failed += 1
                    continue

                np.save(
                    output_npy,
                    normalized
                )

                total_processed += 1

            except Exception as error:

                print(
                    f"\nError processing {image_path.name}: {error}"
                )

                total_failed += 1

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 45)
    print("PREPROCESSING COMPLETED")
    print("=" * 45)

    print(f"Successfully processed: {total_processed}")
    print(f"Failed images: {total_failed}")

    print(f"\nJPG output: {PROCESSED_DIR}")
    print(f"NPY output: {NORMALIZED_DIR}")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    process_dataset()