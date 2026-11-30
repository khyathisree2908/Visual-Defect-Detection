
import sys
from pathlib import Path
import tempfile
import uuid

import cv2
import numpy as np
import streamlit as st
import pandas as pd

# ==========================================
# PROJECT SETUP
# ==========================================

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))

from predict_multi import (
    inspect_product,
    find_checkpoint,
    CATEGORIES
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Visual Defect Detection",
    page_icon="🔍",
    layout="wide"
)

# ==========================================
# CATEGORY CONFIGURATION
# ==========================================

MVTEC_CATEGORIES = [
    category for category in CATEGORIES
    if category != "custom_bottle"
]

available_models = [
    category for category in CATEGORIES
    if find_checkpoint(category) is not None
]

available_mvtec = [
    category for category in available_models
    if category != "custom_bottle"
]

custom_available = (
    "custom_bottle" in available_models
)

# ==========================================
# SESSION STATE
# ==========================================

if "records" not in st.session_state:
    st.session_state.records = []

if "visuals" not in st.session_state:
    st.session_state.visuals = []

# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def prepare_image(
    uploaded,
    image_path,
    crop_camera=False
):

    image_bytes = uploaded.getvalue()

    image = cv2.imdecode(
        np.frombuffer(
            image_bytes,
            dtype=np.uint8
        ),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            "Unable to decode uploaded image."
        )

    if crop_camera:

        height, width = image.shape[:2]

        roi_size = min(
            400, height, width
        )

        x = (width - roi_size) // 2
        y = (height - roi_size) // 2

        image = image[
            y:y + roi_size,
            x:x + roi_size
        ].copy()

    success = cv2.imwrite(
        str(image_path),
        image
    )

    if not success:
        raise RuntimeError(
            "Unable to save inspection image."
        )

    return image_path.read_bytes()


# ==========================================
# HEADER
# ==========================================

st.title("🔍 AI Visual Defect Detection")

st.subheader(
    "Manufacturing Quality Control System"
)

st.caption(
    "MobileNetV3 + SVM + PatchCore"
)

st.divider()

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("System Configuration")

    st.write(
        "**Category Model:** MobileNetV3 + SVM"
    )

    st.write(
        "**Defect Model:** PatchCore"
    )

    st.write(
        "**Datasets:** MVTec AD + Custom Webcam"
    )

    st.write("**Device:** CPU")

    st.metric(
        "Category Recognition Coverage",
        f"{len(MVTEC_CATEGORIES)} / 15"
    )

    st.metric(
        "Trained MVTec Models",
        f"{len(available_mvtec)} / 15"
    )

    st.metric(
        "Custom Webcam Model",
        "Available"
        if custom_available
        else "Not trained"
    )

    st.metric(
        "Total Trained Models",
        len(available_models)
    )

    with st.expander("Available Models"):

        for category in CATEGORIES:

            name = category.replace(
                "_", " "
            ).upper()

            if category in available_models:

                st.success(
                    f"{name} — Trained"
                )

            else:

                st.caption(
                    f"{name} — Not trained"
                )

    st.divider()

    # INSPECTION MODE

    mode = st.radio(
        "Select Inspection Mode",
        [
            "Single Image",
            "Multiple Images",
            "Camera Capture"
        ]
    )

    # CATEGORY SELECTION

    category_mode = st.radio(
        "Category Selection",
        [
            "Automatic Recognition",
            "Manual Selection"
        ]
    )

    forced_category = None

    if category_mode == "Manual Selection":

        if available_models:

            forced_category = st.selectbox(
                "Select Product Category",
                available_models,
                format_func=lambda category:
                    category.replace(
                        "_", " "
                    ).upper()
            )

        else:

            st.error(
                "No trained models available."
            )

    else:

        st.caption(
            "AI automatically identifies "
            "MVTec product categories."
        )

        st.caption(
            "Select Custom Bottle manually "
            "for webcam-trained inspection."
        )

    st.divider()

    if st.button(
        "Clear Results",
        use_container_width=True
    ):

        st.session_state.records = []
        st.session_state.visuals = []

        st.rerun()

# ==========================================
# INPUT SECTION
# ==========================================

st.header("Product Inspection")

uploaded_files = []

if mode == "Single Image":

    uploaded = st.file_uploader(
        "Upload a product image",
        type=["png", "jpg", "jpeg", "bmp"]
    )

    if uploaded is not None:

        uploaded_files = [uploaded]

elif mode == "Multiple Images":

    uploaded_files = st.file_uploader(
        "Upload multiple product images",
        type=["png", "jpg", "jpeg", "bmp"],
        accept_multiple_files=True
    )

else:

    if forced_category == "custom_bottle":

        st.info(
            "Place the bottle in the center "
            "of the camera. Maintain the same "
            "lighting and background used "
            "during dataset collection."
        )

        st.caption(
            "The central 400 x 400 pixel region "
            "will be inspected when available."
        )

    captured = st.camera_input(
        "Capture product image"
    )

    if captured is not None:

        uploaded_files = [captured]

# ==========================================
# INPUT PREVIEW
# ==========================================

if uploaded_files:

    st.info(
        f"{len(uploaded_files)} image(s) selected"
    )

    if len(uploaded_files) == 1:

        st.image(
            uploaded_files[0],
            caption="Input Product",
            width=300
        )

# ==========================================
# START INSPECTION
# ==========================================

disable_inspection = (
    not uploaded_files
    or (
        category_mode == "Manual Selection"
        and forced_category is None
    )
)

if st.button(
    "START AI INSPECTION",
    disabled=disable_inspection,
    type="primary",
    use_container_width=True
):

    records = []
    visuals = []

    progress = st.progress(0)
    status = st.empty()

    with tempfile.TemporaryDirectory() as temp:

        for index, uploaded in enumerate(
            uploaded_files
        ):

            status.info(
                f"Inspecting {uploaded.name}..."
            )

            original_bytes = uploaded.getvalue()

            try:

                unique_name = (
                    uuid.uuid4().hex + ".png"
                )

                image_path = (
                    Path(temp) / unique_name
                )

                crop_camera = (
                    mode == "Camera Capture"
                    and forced_category == "custom_bottle"
                )

                original_bytes = prepare_image(
                    uploaded,
                    image_path,
                    crop_camera=crop_camera
                )

                # ACTUAL PATCHCORE INFERENCE

                result = inspect_product(
                    image_path,
                    show_window=False,
                    forced_category=forced_category
                )

                result["image"] = uploaded.name

                visual = {
                    "original": original_bytes
                }

                for key in [
                    "heatmap",
                    "mask",
                    "overlay"
                ]:

                    path = result.get(key)

                    if path and Path(path).exists():

                        visual[key] = (
                            Path(path).read_bytes()
                        )

                records.append(result)
                visuals.append(visual)

            except Exception as error:

                records.append({
                    "image": uploaded.name,
                    "category": (
                        forced_category or "Unknown"
                    ),
                    "result": "FAILED",
                    "decision": "HOLD",
                    "reason": str(error)
                })

                visuals.append({
                    "original": original_bytes
                })

            progress.progress(
                (index + 1)
                / len(uploaded_files)
            )

    st.session_state.records = records
    st.session_state.visuals = visuals

    if any(
        r["result"] == "FAILED"
        for r in records
    ):

        status.warning(
            "Inspection finished with errors. "
            "Check individual results."
        )

    else:

        status.success(
            "AI inspection completed!"
        )

# ==========================================
# DISPLAY RESULTS
# ==========================================

records = st.session_state.records
visuals = st.session_state.visuals

if records:

    st.divider()

    st.header("Inspection Dashboard")

    good = sum(
        r["result"] == "GOOD"
        for r in records
    )

    defective = sum(
        r["result"] == "DEFECTIVE"
        for r in records
    )

    review = sum(
        r["result"] == "REVIEW REQUIRED"
        for r in records
    )

    failed = sum(
        r["result"] == "FAILED"
        for r in records
    )

    # ======================================
    # SUMMARY METRICS
    # ======================================

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Total Inspections",
        len(records)
    )

    c2.metric("Accepted", good)
    c3.metric("Rejected", defective)
    c4.metric("Review Required", review)
    c5.metric("Failed", failed)

    valid_times = [
        r["inference_time"]
        for r in records
        if r.get("inference_time") is not None
    ]

    if valid_times:

        average_time = (
            sum(valid_times)
            / len(valid_times)
        )

        st.metric(
            "Average Inference Time",
            f"{average_time:.3f} seconds"
        )

    st.divider()

    # ======================================
    # INDIVIDUAL INSPECTION RESULTS
    # ======================================

    for index, (result, visual) in enumerate(
        zip(records, visuals)
    ):

        st.subheader(result["image"])

        category = result.get(
            "category", "Unknown"
        )

        st.write(
            "**Product Category:**",
            str(category).replace(
                "_", " "
            ).upper()
        )

        st.write(
            "**Category Mode:**",
            result.get(
                "category_mode", "N/A"
            )
        )

        classification = result["result"]

        if classification == "GOOD":

            st.success(
                "GOOD PRODUCT — ACCEPTED"
            )

        elif classification == "DEFECTIVE":

            st.error(
                "DEFECTIVE PRODUCT — REJECTED"
            )

        elif classification == "FAILED":

            st.error(
                "INSPECTION FAILED — HOLD"
            )

        else:

            st.warning(
                "PRODUCT HELD FOR REVIEW"
            )

        confidence = result.get("confidence")
        score = result.get("score")
        area = result.get("defect_area")
        duration = result.get("time")

        inference_time = result.get(
            "inference_time"
        )

        a, b, c, d, e = st.columns(5)

        a.metric(
            "Category Confidence",
            f"{confidence * 100:.2f}%"
            if confidence is not None
            else "N/A"
        )

        b.metric(
            "Anomaly Score",
            f"{score:.4f}"
            if score is not None
            else "N/A"
        )

        c.metric(
            "Defect Area",
            f"{area:.2f}%"
            if area is not None
            else "N/A"
        )

        d.metric(
            "Inference Time",
            f"{inference_time:.3f} s"
            if inference_time is not None
            else "N/A"
        )

        e.metric(
            "Total Processing Time",
            f"{duration:.3f} s"
            if duration is not None
            else "N/A"
        )

        # ==================================
        # DECISION DETAILS
        # ==================================

        st.write(
            "**Decision:**",
            result["decision"]
        )

        st.write(
            "**Defect Location:**",
            result.get("location") or "None"
        )

        if category == "custom_bottle":

            st.caption(
                "Experimental image threshold: 0.55"
            )

        if result.get("localization_method"):

            st.caption(
                result["localization_method"]
            )

        if result.get("reason"):

            st.warning(
                result["reason"]
            )

        if inference_time is not None:

            if inference_time <= 1.0:

                st.success(
                    "Inference speed target achieved "
                    "(≤ 1 second)"
                )

            else:

                st.warning(
                    "Inference time exceeds "
                    "the 1-second target."
                )

        # ==================================
        # VISUALIZATION
        # ==================================

        v1, v2, v3, v4 = st.columns(4)

        v1.image(
            visual["original"],
            caption="Inspected Image"
        )

        if "heatmap" in visual:

            v2.image(
                visual["heatmap"],
                caption="Anomaly Heatmap"
            )

        else:

            v2.caption("Heatmap unavailable")

        if "mask" in visual:

            v3.image(
                visual["mask"],
                caption="Predicted Defect Mask"
            )

        else:

            v3.caption("Mask unavailable")

        if "overlay" in visual:

            v4.image(
                visual["overlay"],
                caption="Defect Localization"
            )

            v4.download_button(
                "Download Localization",
                data=visual["overlay"],
                file_name=(
                    Path(result["image"]).stem
                    + "_localization.png"
                ),
                mime="image/png",
                key=f"overlay_download_{index}"
            )

        else:

            v4.caption("Localization unavailable")

        st.divider()

    # ======================================
    # REPORT SECTION
    # ======================================

    st.header("Quality Control Report")

    report = pd.DataFrame(records)

    report = report.drop(
        columns=[
            "heatmap",
            "mask",
            "overlay"
        ],
        errors="ignore"
    )

    st.dataframe(
        report,
        use_container_width=True
    )

    # ======================================
    # CLASSIFICATION CHART
    # ======================================

    chart_data = pd.DataFrame({
        "Status": [
            "Accepted",
            "Rejected",
            "Review",
            "Failed"
        ],
        "Count": [
            good,
            defective,
            review,
            failed
        ]
    })

    st.subheader(
        "Inspection Status Distribution"
    )

    st.bar_chart(
        chart_data.set_index("Status")
    )

    # ======================================
    # INFERENCE TIME CHART
    # ======================================

    if valid_times:

        timing_data = pd.DataFrame({
            "Inspection": list(
                range(1, len(valid_times) + 1)
            ),
            "Inference Time": valid_times,
            "Target": [1.0] * len(valid_times)
        })

        st.subheader(
            "Inference Performance"
        )

        st.line_chart(
            timing_data.set_index("Inspection")
        )

    # ======================================
    # DOWNLOAD REPORT
    # ======================================

    st.download_button(
        label="Download Inspection Report",
        data=report.to_csv(index=False),
        file_name="quality_control_report.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.caption(
        "Inspection counts represent model "
        "predictions, not independently "
        "validated accuracy."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Visual Defect Detection for Manufacturing "
    "Quality Control | AI Inspection System"
)
