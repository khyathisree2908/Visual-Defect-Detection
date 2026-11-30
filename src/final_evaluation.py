
from pathlib import Path
import random
import tempfile
import shutil
import uuid

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from predict_multi import (
    inspect_product,
    find_checkpoint
)

ROOT = Path(__file__).resolve().parent.parent

OUTPUT = ROOT / "results" / "final_evaluation"
OUTPUT.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    "bottle",
    "screw",
    "custom_bottle"
]

random.seed(42)

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def get_images(folder):

    return sorted([
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    ])


def select_images(category):

    if category == "custom_bottle":

        test = (
            ROOT / "Dataset" / "CustomWebcam"
            / "bottle" / "test"
        )

        good = get_images(test / "good")
        bad = get_images(test / "defective")

        limit = 20

    else:

        test = (
            ROOT / "Dataset" / "MVTECH"
            / category / "test"
        )

        good = get_images(test / "good")

        bad = [
            p for p in get_images(test)
            if p.parent.name != "good"
        ]

        limit = 10

    good = random.sample(
        good, min(limit, len(good))
    )

    bad = random.sample(
        bad, min(limit, len(bad))
    )

    return (
        [(p, 0) for p in good]
        + [(p, 1) for p in bad]
    )


def evaluate_category(category):

    if find_checkpoint(category) is None:

        print(f"Skipping {category}: No model")
        return []

    samples = select_images(category)

    records = []

    print("\n" + "=" * 60)
    print("Evaluating:", category.upper())
    print("Total images:", len(samples))
    print("=" * 60)

    with tempfile.TemporaryDirectory() as temp:

        for index, (path, actual) in enumerate(samples):

            print(
                f"\nImage {index + 1}/{len(samples)}"
            )

            # Random filename prevents label information
            # from being passed through the image path.

            image_path = (
                Path(temp)
                / (uuid.uuid4().hex + path.suffix)
            )

            shutil.copy2(path, image_path)

            try:

                result = inspect_product(
                    image_path,
                    show_window=False,
                    forced_category=category
                )

                decision = result["decision"]

                if decision == "ACCEPT":
                    predicted = 0

                elif decision == "REJECT":
                    predicted = 1

                else:
                    predicted = None

                records.append({
                    "category": category,
                    "image": str(path),
                    "actual": actual,
                    "predicted": predicted,
                    "decision": decision,
                    "score": result.get("score"),
                    "inference_time":
                        result.get("inference_time"),
                    "total_time": result.get("time"),
                    "defect_area":
                        result.get("defect_area"),
                    "error": ""
                })

            except Exception as error:

                records.append({
                    "category": category,
                    "image": str(path),
                    "actual": actual,
                    "predicted": None,
                    "decision": "FAILED",
                    "score": None,
                    "inference_time": None,
                    "total_time": None,
                    "defect_area": None,
                    "error": str(error)
                })

    return records


def calculate_metrics(df, category):

    valid = df[
        df["predicted"].notna()
    ].copy()

    total = len(df)

    held = int(
        (df["decision"] == "HOLD").sum()
    )

    failed = int(
        (df["decision"] == "FAILED").sum()
    )

    metrics = {
        "Category": category,
        "Total Images": total,
        "Decided Images": len(valid),
        "Held Images": held,
        "Failed Images": failed,
        "Decision Coverage (%)":
            100 * len(valid) / total
            if total else np.nan
    }

    if not valid.empty:

        y_true = valid["actual"].astype(int)
        y_pred = valid["predicted"].astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).ravel()

        metrics.update({
            "Accuracy (%)":
                accuracy_score(y_true, y_pred) * 100,

            "Precision (%)":
                precision_score(
                    y_true, y_pred,
                    zero_division=0
                ) * 100,

            "Recall (%)":
                recall_score(
                    y_true, y_pred,
                    zero_division=0
                ) * 100,

            "F1 Score (%)":
                f1_score(
                    y_true, y_pred,
                    zero_division=0
                ) * 100,

            "False Rejection Rate (%)":
                100 * fp / (fp + tn)
                if fp + tn else np.nan,

            "False Acceptance Rate (%)":
                100 * fn / (fn + tp)
                if fn + tp else np.nan,

            "Correct Decisions / All Images (%)":
                100 * (tp + tn) / total,

            "True Negative": tn,
            "False Positive": fp,
            "False Negative": fn,
            "True Positive": tp
        })

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Good", "Defective"]
        )

        display.plot(cmap="Blues")

        plt.title(
            f"{category.upper()} - Confusion Matrix"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT / f"{category}_confusion_matrix.png",
            dpi=200
        )

        plt.close()

    scored = df.dropna(subset=["score"])

    if scored["actual"].nunique() == 2:

        metrics["Image AUROC (%)"] = (
            roc_auc_score(
                scored["actual"],
                scored["score"]
            ) * 100
        )

    else:

        metrics["Image AUROC (%)"] = np.nan

    metrics["Average Inference Time (s)"] = (
        df["inference_time"].mean()
    )

    metrics["Average Total Time (s)"] = (
        df["total_time"].mean()
    )

    return metrics


def main():

    all_records = []
    all_metrics = []

    for category in CATEGORIES:

        records = evaluate_category(category)

        if not records:
            continue

        all_records.extend(records)

        df = pd.DataFrame(records)

        metrics = calculate_metrics(
            df, category
        )

        all_metrics.append(metrics)

    if not all_records:

        print("No evaluation images found.")
        return

    predictions = pd.DataFrame(all_records)

    predictions.to_csv(
        OUTPUT / "individual_predictions.csv",
        index=False
    )

    performance = pd.DataFrame(all_metrics)

    performance.to_csv(
        OUTPUT / "final_performance_metrics.csv",
        index=False
    )

    # ======================================
    # PERFORMANCE COMPARISON GRAPH
    # ======================================

    columns = [
        "Accuracy (%)",
        "Precision (%)",
        "Recall (%)",
        "F1 Score (%)",
        "Image AUROC (%)"
    ]

    available = [
        c for c in columns
        if c in performance.columns
    ]

    if available:

        performance.set_index("Category")[
            available
        ].plot(
            kind="bar",
            figsize=(12, 6)
        )

        plt.title("Model Performance Comparison")
        plt.ylabel("Percentage")
        plt.ylim(0, 105)
        plt.xticks(rotation=0)
        plt.tight_layout()

        plt.savefig(
            OUTPUT / "performance_comparison.png",
            dpi=200
        )

        plt.close()

    # ======================================
    # KPI COMPARISON
    # ======================================

    targets = {
        "Accuracy (%)": (95, ">="),
        "Precision (%)": (90, ">="),
        "Recall (%)": (95, ">="),
        "F1 Score (%)": (90, ">="),
        "Image AUROC (%)": (95, ">="),
        "False Rejection Rate (%)": (5, "<="),
        "Average Inference Time (s)": (1, "<=")
    }

    kpi_records = []

    for metrics in all_metrics:

        for name, (target, operator) in targets.items():

            achieved = metrics.get(name, np.nan)

            if pd.isna(achieved):

                status = "NOT MEASURED"

            else:

                passed = (
                    achieved >= target
                    if operator == ">="
                    else achieved <= target
                )

                status = (
                    "ACHIEVED"
                    if passed
                    else "NOT ACHIEVED"
                )

            kpi_records.append({
                "Category": metrics["Category"],
                "KPI": name,
                "Target": f"{operator} {target}",
                "Achieved": achieved,
                "Status": status
            })

    pd.DataFrame(kpi_records).to_csv(
        OUTPUT / "kpi_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL PERFORMANCE EVALUATION")
    print("=" * 60)

    print(
        performance.round(4).to_string(index=False)
    )

    print("\nTotal images:", len(predictions))
    print("\nResults saved at:")
    print(OUTPUT)

    print("\nEVALUATION COMPLETED")

    print(
        "\nNOTE: This is retrospective evaluation. "
        "Some images may have been used for calibration. "
        "Independent validation is still required."
    )


if __name__ == "__main__":
    main()
