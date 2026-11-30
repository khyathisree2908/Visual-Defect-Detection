
from pathlib import Path
from functools import lru_cache

import torch
import joblib
import numpy as np

from PIL import Image
from torchvision import models


ROOT = Path(__file__).resolve().parent.parent

CLASSIFIER = (
    ROOT / "models" / "category_classifier.pkl"
)

INPUT = ROOT / "Input_images"


@lru_cache(maxsize=1)
def load_category_model():

    if not CLASSIFIER.exists():
        raise FileNotFoundError(
            "Run train_category.py first."
        )

    classifier = joblib.load(CLASSIFIER)

    weights = models.MobileNet_V3_Small_Weights.DEFAULT

    extractor = models.mobilenet_v3_small(
        weights=weights
    )

    extractor.classifier = torch.nn.Identity()
    extractor.eval()

    transform = weights.transforms()

    return classifier, extractor, transform


def identify_category(image_path):

    classifier, extractor, transform = (
        load_category_model()
    )

    with Image.open(image_path) as image:

        image = image.convert("RGB")
        tensor = transform(image).unsqueeze(0)

    with torch.inference_mode():

        feature = extractor(tensor)

    feature = feature.cpu().numpy()

    probabilities = classifier.predict_proba(
        feature
    )[0]

    index = np.argmax(probabilities)

    category = classifier.classes_[index]

    confidence = float(probabilities[index])

    return category, confidence


if __name__ == "__main__":

    print("=" * 60)
    print("AUTOMATIC PRODUCT CATEGORY RECOGNITION")
    print("=" * 60)

    for image_path in sorted(INPUT.iterdir()):

        if image_path.suffix.lower() not in [
            ".png", ".jpg", ".jpeg", ".bmp"
        ]:
            continue

        try:

            category, confidence = identify_category(
                image_path
            )

            print("\nImage      :", image_path.name)
            print("Category   :", category.upper())
            print(
                f"Confidence : {confidence * 100:.2f}%"
            )

        except Exception as error:

            print("Error:", error)

    print("\nCATEGORY IDENTIFICATION COMPLETED")
