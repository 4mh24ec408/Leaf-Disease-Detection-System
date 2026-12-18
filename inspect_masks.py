import cv2
import numpy as np

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATASET = BASE_DIR / "dataset" / "processed"
OUTPUT = BASE_DIR / "dataset" / "mask_inspection"

OUTPUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "Bacterial_Spot",
    "Cercospora_Leaf_Spot",
    "Curl_Virus",
    "Healthy_Leaf",
    "Nutrition_Deficiency",
    "Powdery_Mildew"
]

for class_name in CLASSES:

    folder = DATASET / "Chilli" / class_name

    images = sorted(folder.glob("*.jpg"))[:2]

    for image_path in images:

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        image = cv2.resize(image, (224, 224))

        hsv = cv2.cvtColor(
            image, cv2.COLOR_BGR2HSV
        )

        lower = np.array([5, 30, 25])
        upper = np.array([100, 255, 255])

        mask = cv2.inRange(
            hsv, lower, upper
        )

        kernel = np.ones((5, 5), np.uint8)

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel
        )

        overlay = image.copy()

        overlay[mask > 0] = (
            0.5 * image[mask > 0] +
            0.5 * np.array([0, 255, 0])
        ).astype(np.uint8)

        combined = np.hstack([
            image,
            cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
            overlay
        ])

        output_path = (
            OUTPUT /
            f"{class_name}_{image_path.stem}.jpg"
        )

        cv2.imwrite(
            str(output_path),
            combined
        )

print("MASK INSPECTION COMPLETED")
print("Output:", OUTPUT)