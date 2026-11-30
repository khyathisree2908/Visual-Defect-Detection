
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent

BASELINE = (
    ROOT / "results" / "evaluation_baseline"
    / "individual_predictions.csv"
)

CURRENT = (
    ROOT / "results" / "evaluation"
    / "individual_predictions.csv"
)

INPUT = BASELINE if BASELINE.exists() else CURRENT

OUTPUT = ROOT / "results" / "threshold_optimization"

OUTPUT.mkdir(parents=True, exist_ok=True)

if not INPUT.exists():
    raise FileNotFoundError(
        "Run evaluate.py first."
    )

df = pd.read_csv(INPUT)

df = df.dropna(
    subset=["Actual", "Anomaly Score"]
)

df = df[df["Category"] == "screw"]

if df.empty:
    raise ValueError("No screw evaluation records.")

actual = df["Actual"].astype(int).to_numpy()

scores = df["Anomaly Score"].to_numpy()

thresholds = np.arange(0.30, 0.91, 0.01)

records = []

print("=" * 65)
print("PATCHCORE THRESHOLD OPTIMIZATION")
print("=" * 65)

print("Category: SCREW")
print("Total images:", len(df))

for threshold in thresholds:

    predicted = (
        scores >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        actual, predicted
    )

    precision = precision_score(
        actual, predicted,
        zero_division=0
    )

    recall = recall_score(
        actual, predicted,
        zero_division=0
    )

    f1 = f1_score(
        actual, predicted,
        zero_division=0
    )

    cm = confusion_matrix(
        actual, predicted,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    frr = (
        fp / (fp + tn)
        if fp + tn else 0
    )

    far = (
        fn / (fn + tp)
        if fn + tp else 0
    )

    balanced_accuracy = (
        recall + (1 - frr)
    ) / 2

    records.append({
        "Threshold": round(threshold, 2),
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100,
        "Balanced Accuracy":
            balanced_accuracy * 100,
        "False Rejection Rate": frr * 100,
        "False Acceptance Rate": far * 100,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

results = pd.DataFrame(records)

# Prioritize detecting at least 95%
# of defective products.

eligible = results[
    results["Recall"] >= 95
]

if eligible.empty:

    print("No threshold meets recall target.")

    eligible = results

best = eligible.sort_values(
    by=[
        "False Rejection Rate",
        "Recall",
        "F1 Score"
    ],
    ascending=[True, False, False]
).iloc[0]

baseline = results.loc[
    results["Threshold"] == 0.50
].iloc[0]

print("\nBASELINE THRESHOLD RESULTS")
print("-" * 65)

print(baseline.to_string())

print("\nCANDIDATE OPTIMIZED THRESHOLD")
print("-" * 65)

print(best.to_string())

print(
    "\nCandidate threshold:",
    best["Threshold"]
)

results.to_csv(
    OUTPUT / "threshold_comparison.csv",
    index=False
)

pd.DataFrame([best]).to_csv(
    OUTPUT / "candidate_threshold.csv",
    index=False
)

# Generate threshold performance graph

plt.figure(figsize=(10, 6))

plt.plot(
    results["Threshold"],
    results["Accuracy"],
    label="Accuracy"
)

plt.plot(
    results["Threshold"],
    results["Recall"],
    label="Recall"
)

plt.plot(
    results["Threshold"],
    results["F1 Score"],
    label="F1 Score"
)

plt.plot(
    results["Threshold"],
    results["False Rejection Rate"],
    label="False Rejection Rate"
)

plt.axvline(
    best["Threshold"],
    linestyle="--",
    label="Candidate Threshold"
)

plt.xlabel("Anomaly Score Threshold")
plt.ylabel("Performance (%)")

plt.title("PatchCore Threshold Optimization")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "threshold_performance.png",
    dpi=200
)

plt.close()

print("\nTHRESHOLD ANALYSIS COMPLETED")

print("Results saved in:", OUTPUT)

print(
    "\nNOTE: Candidate threshold must be "
    "validated on separate images."
)
