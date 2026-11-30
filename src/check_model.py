
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import torch

ROOT = Path(__file__).resolve().parent.parent

print("=" * 65)
print("PROJECT AND MODEL VERIFICATION")
print("=" * 65)

print("\nProject Root:", ROOT)

print("\nINSTALLED LIBRARIES")
print("-" * 65)

libraries = [
    "anomalib",
    "torch",
    "torchvision",
    "timm",
    "lightning",
    "opencv-python",
    "numpy"
]

for library in libraries:
    try:
        print(f"{library}: {version(library)}")
    except PackageNotFoundError:
        print(f"{library}: NOT INSTALLED")

print("\nDEVICE INFORMATION")
print("-" * 65)

print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Device: CPU")

print("\nSEARCHING FOR TRAINED MODELS")
print("-" * 65)

extensions = {
    ".ckpt",
    ".pt",
    ".pth",
    ".onnx",
    ".bin",
    ".xml"
}

found = []

for folder_name in ["models", "results"]:

    folder = ROOT / folder_name

    if not folder.exists():
        continue

    for file in folder.rglob("*"):

        if file.is_file() and file.suffix.lower() in extensions:

            found.append(file)

            size = file.stat().st_size / (1024 * 1024)

            print("\nModel:", file.name)
            print("Path:", file)
            print(f"Size: {size:.2f} MB")

if not found:
    print("No saved model found in models or results.")
else:
    print("\nTotal model files found:", len(found))

print("\n" + "=" * 65)
print("VERIFICATION COMPLETED")
print("=" * 65)
