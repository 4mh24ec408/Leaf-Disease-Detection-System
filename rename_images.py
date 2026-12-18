from pathlib import Path
import uuid

BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "dataset" / "raw"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def rename_images(folder):

    images = sorted([
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in EXTENSIONS
    ])

    temp_files = []

    for img in images:
        temp = folder / f"temp_{uuid.uuid4().hex}{img.suffix.lower()}"
        img.rename(temp)
        temp_files.append(temp)

    for i, img in enumerate(temp_files, start=1):
        img.rename(folder / f"{i}{img.suffix.lower()}")

    print(f"{folder.name}: {len(images)} images renamed")


for folder in (DATASET / "Chilli").iterdir():
    if folder.is_dir():
        rename_images(folder)

rename_images(DATASET / "Non_Chilli")

print("\nRenaming completed!")