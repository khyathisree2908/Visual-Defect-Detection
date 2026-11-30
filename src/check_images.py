from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "Input_Images"

EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
}

print("=" * 60)
print("INPUT IMAGE CHECK")
print("=" * 60)

if not INPUT.exists():
    print("ERROR: Input_Images folder does not exist.")
    raise SystemExit

images = [
    image
    for image in INPUT.iterdir()
    if image.is_file()
    and image.suffix.lower() in EXTENSIONS
]

print("Input folder:", INPUT)
print("Number of images:", len(images))

print()

for image in images:
    print(image.name)

print("=" * 60)