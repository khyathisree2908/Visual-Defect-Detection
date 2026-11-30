
from pathlib import Path
import time
import uuid
import tempfile

import cv2

from predict_multi import (
    inspect_product,
    find_checkpoint,
    CATEGORIES
)


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

OUTPUT = ROOT / "results" / "live_inspection"

OUTPUT.mkdir(parents=True, exist_ok=True)

CAMERA_INDEX = 0

INSPECTION_INTERVAL = 3.0

ROI_SIZE = 400

HEADER_HEIGHT = 200


# ==========================================
# SELECT PRODUCT CATEGORY
# ==========================================

print("=" * 60)
print("AI LIVE MANUFACTURING INSPECTION")
print("=" * 60)

print("\nAvailable trained categories:")

available = [
    category for category in CATEGORIES
    if find_checkpoint(category) is not None
]

for category in available:
    print("-", category)

print("\nEnter 'auto' for automatic recognition.")

selection = input(
    "\nEnter product category: "
).strip().lower()

if selection == "auto":

    FORCED_CATEGORY = None

elif selection in available:

    FORCED_CATEGORY = selection

else:

    raise ValueError(
        "Invalid or untrained product category."
    )

category_mode = (
    "AUTO"
    if FORCED_CATEGORY is None
    else "MANUAL"
)


# ==========================================
# INITIALIZE CAMERA
# ==========================================

camera = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

if not camera.isOpened():

    camera.release()

    raise RuntimeError(
        "Unable to open webcam."
    )

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH, 640
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT, 480
)

last_inspection = time.monotonic()

category = FORCED_CATEGORY or "Waiting"

score = None

defect_area = None

decision = "WAITING"

prediction_time = 0

auto_mode = True

overlay = None

print("\nCategory Mode:", category_mode)

print(
    "Selected Category:",
    FORCED_CATEGORY or "Automatic"
)

print("Automatic inspection: ON")

print("SPACE : Inspect immediately")
print("A     : Toggle automatic inspection")
print("Q     : Exit")


# ==========================================
# REGION OF INTEREST COORDINATES
# ==========================================

def get_roi_coordinates(frame):

    height, width = frame.shape[:2]

    size = min(
        ROI_SIZE,
        height,
        width
    )

    x = (width - size) // 2
    y = (height - size) // 2

    return x, y, size


# ==========================================
# PREPROCESS CAMERA FRAME
# ==========================================

def preprocess_frame(frame):

    x, y, size = get_roi_coordinates(frame)

    roi = frame[
        y:y + size,
        x:x + size
    ].copy()

    return roi


# ==========================================
# CAMERA DISPLAY
# ==========================================

def create_display(frame):

    if decision == "ACCEPT":

        color = (0, 255, 0)

    elif decision == "REJECT":

        color = (0, 0, 255)

    else:

        color = (0, 255, 255)

    score_text = (
        f"{score:.4f}"
        if score is not None
        else "N/A"
    )

    area_text = (
        f"{defect_area:.2f}%"
        if defect_area is not None
        else "N/A"
    )

    # Separate information panel

    display = cv2.copyMakeBorder(
        frame,
        HEADER_HEIGHT,
        30,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(20, 20, 20)
    )

    lines = [
        f"Category: {category.upper()}",
        f"Category Mode: {category_mode}",
        f"Anomaly Score: {score_text}",
        f"Defect Area: {area_text}",
        f"Decision: {decision}",
        f"Inspection Time: {prediction_time:.2f}s",
        f"Auto Mode: {'ON' if auto_mode else 'OFF'}"
    ]

    for index, text in enumerate(lines):

        cv2.putText(
            display,
            text,
            (10, 25 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # ======================================
    # DRAW PRODUCT POSITIONING BOX
    # ======================================

    x, y, size = get_roi_coordinates(frame)

    cv2.rectangle(
        display,
        (x, y + HEADER_HEIGHT),
        (
            x + size - 1,
            y + size - 1 + HEADER_HEIGHT
        ),
        (255, 255, 0),
        2
    )

    cv2.putText(
        display,
        "Place product inside box",
        (x, y + HEADER_HEIGHT - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 0),
        1
    )

    cv2.putText(
        display,
        "SPACE: Inspect | A: Auto | Q: Exit",
        (10, display.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    return display


# ==========================================
# CONTINUOUS LIVE INSPECTION
# ==========================================

try:

    with tempfile.TemporaryDirectory() as temp:

        while True:

            success, frame = camera.read()

            if not success:

                print("Camera frame unavailable")
                break

            # Display live camera

            cv2.imshow(
                "Live AI Inspection",
                create_display(frame)
            )

            # Display previous inspection result

            if overlay is not None:

                cv2.imshow(
                    "Last Inspected Product",
                    cv2.resize(
                        overlay,
                        (400, 400)
                    )
                )

            key = cv2.waitKey(1) & 0xFF

            # Exit camera

            if key in (
                ord("q"), ord("Q")
            ):

                break

            # Toggle automatic inspection

            if key in (
                ord("a"), ord("A")
            ):

                auto_mode = not auto_mode

                print(
                    "Automatic inspection:",
                    auto_mode
                )

            # Automatic inspection trigger

            auto_trigger = (
                auto_mode
                and time.monotonic()
                - last_inspection
                >= INSPECTION_INTERVAL
            )

            # Manual or automatic inspection

            if key == 32 or auto_trigger:

                image_path = (
                    Path(temp)
                    / f"{uuid.uuid4().hex}.png"
                )

                category = (
                    FORCED_CATEGORY or "Analyzing"
                )

                score = None

                defect_area = None

                decision = "INSPECTING"

                prediction_time = 0

                overlay = None

                cv2.imshow(
                    "Live AI Inspection",
                    create_display(frame)
                )

                cv2.waitKey(1)

                print("\nInspecting product...")

                start = time.perf_counter()

                try:

                    # ==========================
                    # CROP REGION OF INTEREST
                    # ==========================

                    processed_frame = (
                        preprocess_frame(frame)
                    )

                    # Save cropped image only

                    saved = cv2.imwrite(
                        str(image_path),
                        processed_frame
                    )

                    if not saved:

                        raise RuntimeError(
                            "Unable to save camera image."
                        )

                    print(
                        "ROI image size:",
                        processed_frame.shape
                    )

                    # ==========================
                    # ACTUAL PATCHCORE INFERENCE
                    # ==========================

                    result = inspect_product(
                        image_path,
                        show_window=False,
                        forced_category=FORCED_CATEGORY
                    )

                    category = str(
                        result.get(
                            "category",
                            "Unknown"
                        )
                    )

                    score = result.get("score")

                    defect_area = result.get(
                        "defect_area"
                    )

                    decision = result.get(
                        "decision",
                        "HOLD"
                    )

                    overlay_path = result.get(
                        "overlay"
                    )

                    if overlay_path:

                        overlay = cv2.imread(
                            overlay_path
                        )

                    if overlay is None:

                        overlay = (
                            processed_frame.copy()
                        )

                    # ==========================
                    # SAVE INSPECTION OUTPUT
                    # ==========================

                    output_path = (
                        OUTPUT
                        / f"{image_path.stem}_{decision}.png"
                    )

                    if not cv2.imwrite(
                        str(output_path),
                        overlay
                    ):

                        print(
                            "Warning: Output not saved"
                        )

                    prediction_time = (
                        time.perf_counter() - start
                    )

                    # ==========================
                    # PRINT RESULTS
                    # ==========================

                    print("-" * 50)

                    print(
                        "Category:",
                        category
                    )

                    print(
                        "Mode:",
                        category_mode
                    )

                    print(
                        "Anomaly Score:",
                        score
                    )

                    print(
                        "Defect Area:",
                        defect_area
                    )

                    print(
                        "Defect Location (ROI coordinates):",
                        result.get("location")
                    )

                    print(
                        "Decision:",
                        decision
                    )

                    print(
                        "Inference Time:",
                        result.get("inference_time")
                    )

                    print(
                        "Total Inspection Time:",
                        round(prediction_time, 3),
                        "seconds"
                    )

                    print(
                        "Reason:",
                        result.get("reason", "")
                    )

                    print(
                        "Output saved:",
                        output_path
                    )

                    print("-" * 50)

                except Exception as error:

                    category = (
                        FORCED_CATEGORY or "Unknown"
                    )

                    score = None

                    defect_area = None

                    decision = "HOLD"

                    overlay = None

                    prediction_time = (
                        time.perf_counter() - start
                    )

                    print(
                        "Inspection error:",
                        error
                    )

                finally:

                    last_inspection = (
                        time.monotonic()
                    )

                    image_path.unlink(
                        missing_ok=True
                    )

except KeyboardInterrupt:

    print("\nInspection stopped by user.")

finally:

    camera.release()

    cv2.destroyAllWindows()


print("\nLive inspection completed.")

print("Results saved in:", OUTPUT)
