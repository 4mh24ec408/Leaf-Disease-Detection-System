from pathlib import Path
from rembg import remove, new_session
from PIL import Image

# ======================================
# PROJECT PATHS
# ======================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "dataset" / "raw"

OUTPUT_DIR = BASE_DIR / "dataset" / "background_test"

CLASSES = [
    "Bacterial_Spot",
    "Cercospora_Leaf_Spot",
    "Curl_Virus",
    "Healthy_Leaf",
    "Nutrition_Deficiency",
    "Powdery_Mildew",
    "Non_Chilli"
]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# ======================================
# INITIALIZE U2NET
# ======================================

print("\nLoading U2-Net model...")

session = new_session("u2net")

print("U2-Net model loaded!")

# ======================================
# SELECT 20 SAMPLE IMAGES
# ======================================

samples = []

for class_name in CLASSES:

    if class_name == "Non_Chilli":
        folder = RAW_DIR / "Non_Chilli"
    else:
        folder = RAW_DIR / "Chilli" / class_name

    if not folder.exists():
        print(f"Missing folder: {folder}")
        continue

    images = sorted([
        f for f in folder.iterdir()
        if f.is_file()
        and f.suffix.lower() in EXTENSIONS
    ])

    samples.extend(images[:3])

    if len(samples) >= 20:
        samples = samples[:20]
        break

print(f"\nSelected images: {len(samples)}")

# ======================================
# PROCESS SAMPLE IMAGES
# ======================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

success = 0
failed = 0

for index, image_path in enumerate(samples, start=1):

    try:

        print(
            f"\nProcessing {index}/{len(samples)}: "
            f"{image_path.name}"
        )

        image = Image.open(image_path).convert("RGB")

        result = remove(
            image,
            session=session
        )

        output_path = (
            OUTPUT_DIR /
            f"{index}_{image_path.stem}.png"
        )

        result.save(output_path)

        success += 1

    except Exception as error:

        print(f"Failed: {error}")
        failed += 1

# ======================================
# FINAL REPORT
# ======================================

print("\n" + "=" * 40)
print("BACKGROUND REMOVAL TEST COMPLETED")
print("=" * 40)

print(f"Successful: {success}")
print(f"Failed: {failed}")

print(f"Output folder: {OUTPUT_DIR}")