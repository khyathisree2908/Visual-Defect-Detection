from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "Dataset" / "MVTECH"

CATEGORIES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper"
]

print("=" * 60)
print("MVTec DATASET CHECK")
print("=" * 60)

for category in CATEGORIES:

    path = DATASET / category

    if not path.exists():
        print("[MISSING]", category)
        continue

    train_good = path / "train" / "good"
    test_good = path / "test" / "good"
    ground_truth = path / "ground_truth"

    print()
    print("CATEGORY:", category)
    print("  Category folder :", path.exists())
    print("  Train/good      :", train_good.exists())
    print("  Test/good       :", test_good.exists())
    print("  Ground truth    :", ground_truth.exists())

print()
print("=" * 60)