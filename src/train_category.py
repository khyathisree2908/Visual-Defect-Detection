
from pathlib import Path

import torch
import numpy as np
import joblib

from PIL import Image
from torchvision import models
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "Dataset" / "MVTECH"
MODELS = ROOT / "models"

MODELS.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    "bottle", "cable", "capsule",
    "carpet", "grid", "hazelnut",
    "leather", "metal_nut", "pill",
    "screw", "tile", "toothbrush",
    "transistor", "wood", "zipper"
]

DEVICE = torch.device("cpu")

# Limit images per category to save time
MAX_IMAGES = 80

print("Loading MobileNetV3...")

weights = models.MobileNet_V3_Small_Weights.DEFAULT

extractor = models.mobilenet_v3_small(
    weights=weights
)

extractor.classifier = torch.nn.Identity()

extractor = extractor.to(DEVICE)
extractor.eval()

transform = weights.transforms()


def extract_feature(image_path):

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        tensor = transform(image).unsqueeze(0)

    tensor = tensor.to(DEVICE)

    with torch.inference_mode():
        feature = extractor(tensor)

    return feature.cpu().numpy().flatten()


features = []
labels = []

rng = np.random.default_rng(42)

for category in CATEGORIES:

    folder = DATASET / category / "train" / "good"

    if not folder.exists():
        print("Missing category:", category)
        continue

    images = sorted([
        p for p in folder.iterdir()
        if p.suffix.lower() in [
            ".png", ".jpg", ".jpeg", ".bmp"
        ]
    ])

    rng.shuffle(images)

    images = images[:MAX_IMAGES]

    print(
        f"\nProcessing {category}: "
        f"{len(images)} images"
    )

    for index, image_path in enumerate(images):

        try:

            feature = extract_feature(image_path)

            features.append(feature)
            labels.append(category)

            if (index + 1) % 20 == 0:

                print(
                    f"Processed {index + 1}"
                    f"/{len(images)}"
                )

        except Exception as error:

            print("Image error:", error)


X = np.asarray(features)
y = np.asarray(labels)

print("\nTotal images:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining category classifier...")

classifier = SVC(
    kernel="rbf",
    probability=True,
    class_weight="balanced",
    random_state=42
)

classifier.fit(X_train, y_train)

predictions = classifier.predict(X_test)

accuracy = accuracy_score(
    y_test, predictions
)

print("\nCATEGORY CLASSIFICATION RESULTS")

print(
    f"Validation Accuracy: {accuracy * 100:.2f}%"
)

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

output = MODELS / "category_classifier.pkl"

joblib.dump(classifier, output)

print("\nClassifier saved:", output)

print("CATEGORY TRAINING COMPLETED")

from pathlib import Path

import torch
import numpy as np
import joblib

from PIL import Image
from torchvision import models
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "Dataset" / "MVTECH"
MODELS = ROOT / "models"

MODELS.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    "bottle", "cable", "capsule",
    "carpet", "grid", "hazelnut",
    "leather", "metal_nut", "pill",
    "screw", "tile", "toothbrush",
    "transistor", "wood", "zipper"
]

DEVICE = torch.device("cpu")

# Limit images per category to save time
MAX_IMAGES = 80

print("Loading MobileNetV3...")

weights = models.MobileNet_V3_Small_Weights.DEFAULT

extractor = models.mobilenet_v3_small(
    weights=weights
)

extractor.classifier = torch.nn.Identity()

extractor = extractor.to(DEVICE)
extractor.eval()

transform = weights.transforms()


def extract_feature(image_path):

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        tensor = transform(image).unsqueeze(0)

    tensor = tensor.to(DEVICE)

    with torch.inference_mode():
        feature = extractor(tensor)

    return feature.cpu().numpy().flatten()


features = []
labels = []

rng = np.random.default_rng(42)

for category in CATEGORIES:

    folder = DATASET / category / "train" / "good"

    if not folder.exists():
        print("Missing category:", category)
        continue

    images = sorted([
        p for p in folder.iterdir()
        if p.suffix.lower() in [
            ".png", ".jpg", ".jpeg", ".bmp"
        ]
    ])

    rng.shuffle(images)

    images = images[:MAX_IMAGES]

    print(
        f"\nProcessing {category}: "
        f"{len(images)} images"
    )

    for index, image_path in enumerate(images):

        try:

            feature = extract_feature(image_path)

            features.append(feature)
            labels.append(category)

            if (index + 1) % 20 == 0:

                print(
                    f"Processed {index + 1}"
                    f"/{len(images)}"
                )

        except Exception as error:

            print("Image error:", error)


X = np.asarray(features)
y = np.asarray(labels)

print("\nTotal images:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining category classifier...")

classifier = SVC(
    kernel="rbf",
    probability=True,
    class_weight="balanced",
    random_state=42
)

classifier.fit(X_train, y_train)

predictions = classifier.predict(X_test)

accuracy = accuracy_score(
    y_test, predictions
)

print("\nCATEGORY CLASSIFICATION RESULTS")

print(
    f"Validation Accuracy: {accuracy * 100:.2f}%"
)

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

output = MODELS / "category_classifier.pkl"

joblib.dump(classifier, output)

print("\nClassifier saved:", output)

print("CATEGORY TRAINING COMPLETED")
