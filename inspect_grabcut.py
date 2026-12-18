import cv2
import numpy as np

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATASET = BASE_DIR / "dataset" / "processed"
OUTPUT = BASE_DIR / "dataset" / "grabcut_inspection"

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

        height, width = image.shape[:2]

        mask = np.zeros(
            (height, width),
            np.uint8
        )

        background_model = np.zeros(
            (1, 65), np.float64
        )

        foreground_model = np.zeros(
            (1, 65), np.float64
        )

        margin = 5

        rectangle = (
            margin,
            margin,
            width - 2 * margin,
            height - 2 * margin
        )

        cv2.grabCut(
            image,
            mask,
            rectangle,
            background_model,
            foreground_model,
            5,
            cv2.GC_INIT_WITH_RECT
        )

        leaf_mask = np.where(
            (mask == cv2.GC_FGD) |
            (mask == cv2.GC_PR_FGD),
            255,
            0
        ).astype(np.uint8)

        overlay = image.copy()

        overlay[leaf_mask > 0] = (
            0.5 * image[leaf_mask > 0] +
            0.5 * np.array([0, 255, 0])
        ).astype(np.uint8)

        combined = np.hstack([
            image,
            cv2.cvtColor(
                leaf_mask,
                cv2.COLOR_GRAY2BGR
            ),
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

print("\nGRABCUT INSPECTION COMPLETED")
print("Output:", OUTPUT)