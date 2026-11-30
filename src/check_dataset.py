
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "Dataset" / "MVTECH"

CATEGORY = "screw"

CATEGORY_PATH = DATASET / CATEGORY

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def count_images(folder):

    if not folder.exists():
        return 0

    return sum(
        1 for file in folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in EXTENSIONS
    )


print("=" * 60)
print("DATASET VERIFICATION")
print("=" * 60)

print("Dataset Path:", DATASET)
print("Product:", CATEGORY.upper())

if not CATEGORY_PATH.exists():
    print("ERROR: Category folder not found.")
    raise SystemExit

train_good = CATEGORY_PATH / "train" / "good"
test_path = CATEGORY_PATH / "test"
ground_truth = CATEGORY_PATH / "ground_truth"

print("\nTRAINING DATA")
print("Normal Images:", count_images(train_good))

print("\nTESTING DATA")

if test_path.exists():

    for folder in sorted(test_path.iterdir()):

        if folder.is_dir():
            print(folder.name, ":", count_images(folder))

print("\nGROUND TRUTH MASKS")

if ground_truth.exists():

    for folder in sorted(ground_truth.iterdir()):

        if folder.is_dir():
            print(folder.name, ":", count_images(folder))

print("\nTotal Training Images:", count_images(train_good))
print("Total Testing Images:", count_images(test_path))
print("Total Masks:", count_images(ground_truth))

print("\n" + "=" * 60)
print("DATASET VERIFICATION COMPLETED")
print("=" * 60)
