"""
SmartQC — Streamlit Live Demo

Browser-based demonstration of SmartQC.

Features:
- Single-image inspection
- Browser camera capture
- Confidence thresholding
- Good / Defective / Uncertain prediction
- Confidence scores
- Grad-CAM explainability
- Current-session inspection history
- Defect-rate trend
- Batch inspection
- CSV export

IMPORTANT:
This public web demo runs CPU inference on Streamlit Cloud.
It does NOT execute inference on a Snapdragon NPU.

The original SmartQC desktop application is the on-device deployment
version designed for Snapdragon NPU execution using the Qualcomm AI
Hub / QNN deployment path.

Run locally:
    pip install -r streamlit_demo/requirements.txt
    streamlit run streamlit_demo/app.py

Run it from the main project folder, so .streamlit/config.toml is used.
The look is in style.css.
"""

import base64
import html
import os
import time

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import models


# ============================================================================
# CONFIGURATION
# ============================================================================

WEIGHTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "smartqc_weights.pt"
)

IMG_SIZE = 224

HERE = os.path.dirname(os.path.abspath(__file__))

PORTFOLIO_URL = "https://samaythakur.vercel.app/#smartqc"

GITHUB_URL = (
    "https://github.com/samaythakur/"
    "SmartQC-On-Device-Visual-Quality-Inspection"
)


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="SmartQC: Visual Quality Inspection",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================================
# STYLE
# ============================================================================

@st.cache_resource
def load_css(changed):
    """style.css plus the font. `changed` reloads it when the file is edited."""

    with open(os.path.join(HERE, "instrument-sans.woff2"), "rb") as f:
        font = base64.b64encode(f.read()).decode()

    with open(os.path.join(HERE, "style.css"), encoding="utf-8") as f:
        css = f.read()

    return (
        '<style>@font-face{font-family:"Instrument Sans";font-weight:400 700;'
        "font-stretch:75% 100%;font-display:swap;"
        f'src:url("data:font/woff2;base64,{font}") format("woff2")}}\n{css}</style>'
    )


def show(markup):
    st.markdown(markup, unsafe_allow_html=True)


show(load_css(os.path.getmtime(os.path.join(HERE, "style.css"))))


# ============================================================================
# SESSION STATE
# ============================================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ============================================================================
# MODEL LOADING
# ============================================================================

@st.cache_resource
def load_model():

    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(
            f"Model weights not found at: {WEIGHTS_PATH}"
        )

    checkpoint = torch.load(
        WEIGHTS_PATH,
        map_location="cpu"
    )

    class_names = checkpoint["class_names"]

    model = models.mobilenet_v2()

    model.classifier[1] = torch.nn.Linear(
        model.last_channel,
        len(class_names)
    )

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    model.eval()

    return model, class_names


model, CLASS_NAMES = load_model()


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def clean_label(raw_label: str) -> str:
    """
    Convert dataset class names into user-facing labels.
    """

    low = raw_label.lower()

    if "good" in low or "fresh" in low:
        return "Good"

    return "Defective"


def preprocess(image_rgb: np.ndarray) -> torch.Tensor:
    """
    Convert RGB image into MobileNetV2 input tensor.
    """

    img = cv2.resize(
        image_rgb,
        (IMG_SIZE, IMG_SIZE)
    )

    img = img.astype(
        np.float32
    ) / 255.0

    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )

    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32
    )

    img = (
        img - mean
    ) / std

    img = np.transpose(
        img,
        (2, 0, 1)
    )

    img = img[None, ...].astype(
        np.float32
    )

    return torch.from_numpy(img)


def predict_image(image_rgb: np.ndarray):
    """
    Standard CPU prediction without Grad-CAM.

    Used for batch inspection.
    """

    x = preprocess(image_rgb)

    start = time.perf_counter()

    with torch.no_grad():

        logits = model(x)

        probs = F.softmax(
            logits,
            dim=1
        )[0]

    latency_ms = (
        time.perf_counter() - start
    ) * 1000.0

    class_idx = int(
        torch.argmax(probs).item()
    )

    confidence = float(
        probs[class_idx].item()
    )

    label = clean_label(
        CLASS_NAMES[class_idx]
    )

    per_class = {
        clean_label(name): float(probs[i].item())
        for i, name in enumerate(CLASS_NAMES)
    }

    return (
        label,
        confidence,
        latency_ms,
        per_class
    )


def predict_with_gradcam(
    image_rgb: np.ndarray
):
    """
    Prediction + Grad-CAM.

    Grad-CAM hooks are registered temporarily so that Streamlit reruns
    do not accumulate duplicate hooks.
    """

    x = preprocess(image_rgb)

    target_layer = model.features[-1]

    state = {
        "activations": None,
        "gradients": None
    }

    def save_activation(
        module,
        input,
        output
    ):
        state["activations"] = output.detach()

    def save_gradient(
        module,
        grad_input,
        grad_output
    ):
        state["gradients"] = grad_output[0].detach()

    forward_handle = target_layer.register_forward_hook(
        save_activation
    )

    backward_handle = target_layer.register_full_backward_hook(
        save_gradient
    )

    try:

        start = time.perf_counter()

        model.zero_grad()

        logits = model(x)

        probs = F.softmax(
            logits,
            dim=1
        )[0]

        class_idx = int(
            torch.argmax(probs).item()
        )

        confidence = float(
            probs[class_idx].item()
        )

        logits[0, class_idx].backward()

        latency_ms = (
            time.perf_counter() - start
        ) * 1000.0

        activations = state["activations"][0]

        gradients = state["gradients"][0]

        # Average gradients across spatial dimensions
        weights = gradients.mean(
            dim=(1, 2)
        )

        cam = torch.zeros(
            activations.shape[1:],
            dtype=torch.float32
        )

        for channel, weight in enumerate(weights):

            cam += (
                weight *
                activations[channel]
            )

        cam = F.relu(
            cam
        ).numpy()

        if cam.max() > 0:

            cam = (
                cam /
                cam.max()
            )

        cam_resized = cv2.resize(
            cam,
            (
                image_rgb.shape[1],
                image_rgb.shape[0]
            )
        )

        heatmap = cv2.applyColorMap(
            np.uint8(
                255 * cam_resized
            ),
            cv2.COLORMAP_JET
        )

        heatmap_rgb = cv2.cvtColor(
            heatmap,
            cv2.COLOR_BGR2RGB
        )

        overlay = cv2.addWeighted(
            image_rgb,
            0.60,
            heatmap_rgb,
            0.40,
            0
        )

        label = clean_label(
            CLASS_NAMES[class_idx]
        )

        per_class = {
            clean_label(name): float(probs[i].item())
            for i, name in enumerate(CLASS_NAMES)
        }

        return {
            "label": label,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "overlay": overlay,
            "per_class": per_class,
            "class_idx": class_idx
        }

    finally:

        forward_handle.remove()
        backward_handle.remove()


def add_history(
    filename,
    label,
    confidence,
    latency_ms,
    uncertain
):
    """
    Add an inspection to the current browser session history.
    """

    if uncertain:
        result = "Uncertain"
    else:
        result = label

    entry = {
        "Time": time.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "File": filename,
        "Result": result,
        "Confidence": round(
            confidence * 100,
            1
        ),
        "Latency (ms)": round(
            latency_ms,
            2
        ),
        "Backend": "CPU"
    }

    st.session_state.history.append(
        entry
    )


def history_dataframe():

    if not st.session_state.history:

        return pd.DataFrame(
            columns=[
                "Time",
                "File",
                "Result",
                "Confidence",
                "Latency (ms)",
                "Backend"
            ]
        )

    return pd.DataFrame(
        st.session_state.history
    )


def calculate_summary():

    df = history_dataframe()

    if df.empty:

        return {
            "total": 0,
            "good": 0,
            "defective": 0,
            "uncertain": 0
        }

    return {
        "total": len(df),
        "good": int(
            (df["Result"] == "Good").sum()
        ),
        "defective": int(
            (df["Result"] == "Defective").sum()
        ),
        "uncertain": int(
            (df["Result"] == "Uncertain").sum()
        )
    }


# ============================================================================
# SMALL PIECES OF THE SCREEN
# ============================================================================

def heading(title, text):
    show(f'<h2>{title}</h2><p class="lede">{text}</p>')


def empty(title, text):
    show(f'<div class="empty"><div><b>{title}</b>{text}</div></div>')


def numbers(items):
    cells = "".join(
        f"<div><dt>{name}</dt><dd>{value}</dd></div>" for name, value in items
    )
    show(f'<dl class="nums">{cells}</dl>')


def meter(name, value, note="", mark=None):
    tick = f'<u style="left:{mark}%"></u>' if mark is not None else ""
    note = f"<small>{note}</small>" if note else ""
    show(
        f'<div class="meter"><p><b>{name}</b><span>{value * 100:.1f}%</span></p>'
        f'<div class="track"><i style="width:{value * 100:.1f}%"></i>{tick}</div>'
        f"{note}</div>"
    )


def show_result(last):
    label = last["label"]
    confidence = last["confidence"]

    if last["uncertain"]:
        kind = "Uncertain"
        text = f"Best guess: {label} ({confidence * 100:.1f}%). A person should check it."
    else:
        kind = label
        text = f"{confidence * 100:.1f}% confidence"

    show(
        f'<div class="verdict {kind.lower()}" role="status">'
        f"<b>{kind}</b><span>{text}</span></div>"
    )

    limit = last["threshold"]
    meter(
        "Confidence",
        confidence,
        f"The line marks your threshold, {limit}%. Below it, the result is Uncertain.",
        mark=limit,
    )

    for name, value in last["per_class"].items():
        meter(f"Probability: {name}", value)

    show(
        '<dl class="facts">'
        f"<div><dt>Photo</dt><dd>{html.escape(last['filename'])}</dd></div>"
        f"<div><dt>Latency</dt><dd>{last['latency_ms']:.1f} ms</dd></div>"
        "<div><dt>Backend</dt><dd>CPU (Streamlit server)</dd></div>"
        "</dl>"
    )


# ============================================================================
# TOP BAR AND TABS
# ============================================================================

show(
    '<div class="bar"><div><div class="name" role="heading" aria-level="1">SmartQC'
    "<span>On-Device Visual Quality Inspection</span></div><nav>"
    f'<a href="{GITHUB_URL}" target="_blank" rel="noopener">Source code</a>'
    f'<a href="{PORTFOLIO_URL}" target="_blank" rel="noopener">About the project</a>'
    "</nav></div></div>"
)

(
    inspection_tab,
    history_tab,
    trend_tab,
    explainability_tab,
    batch_tab
) = st.tabs(["Inspection", "History", "Trend", "Explainability", "Batch"])


# ============================================================================
# INSPECTION TAB
# ============================================================================

with inspection_tab:

    setup, output = st.columns([1, 2], gap="large")

    with setup, st.container(key="setup"):

        input_source = st.radio(
            "Input source",
            ["Upload Image", "Camera"],
            horizontal=True
        )

        if input_source == "Upload Image":
            uploaded_file = st.file_uploader(
                "Upload a bread image",
                type=["png", "jpg", "jpeg"],
                help="Upload a clear image of the product."
            )
        else:
            uploaded_file = st.camera_input("Take a picture")

        threshold = st.slider(
            "Confidence threshold (%)",
            min_value=50,
            max_value=99,
            value=70,
            step=1
        )

        st.caption(
            "Predictions below this threshold are flagged as **Uncertain** "
            "instead of being forced into Good or Defective."
        )

        run_inspection = st.button(
            "Run Inspection",
            type="primary",
            width="stretch",
            disabled=uploaded_file is None
        )

    with output:

        if uploaded_file is None:

            empty(
                "No photo yet",
                "Upload a bread photo or use the camera, then press Run Inspection."
            )

        else:

            image_rgb = np.array(Image.open(uploaded_file).convert("RGB"))

            # style.css puts the result above the photo on phones
            with st.container(key="view"):
                photo_side, result_side = st.columns(2, gap="medium")

            with photo_side:
                st.image(image_rgb, caption="Inspection image", width="stretch")

            with result_side:

                if run_inspection:

                    with st.spinner("Running SmartQC inspection..."):
                        result = predict_with_gradcam(image_rgb)

                    result["uncertain"] = result["confidence"] < threshold / 100.0
                    result["threshold"] = threshold

                    # Save the result for the other tabs
                    st.session_state.last_result = {
                        **result,
                        "image": image_rgb,
                        "filename": uploaded_file.name
                    }

                    add_history(
                        filename=uploaded_file.name,
                        label=result["label"],
                        confidence=result["confidence"],
                        latency_ms=result["latency_ms"],
                        uncertain=result["uncertain"]
                    )

                if st.session_state.last_result is not None:
                    show_result(st.session_state.last_result)
                else:
                    empty("Ready to inspect", "Press Run Inspection to check this photo.")


# ============================================================================
# BATCH TAB
# Runs before History and Trend, so both already include the new results.
# ============================================================================

with batch_tab:

    heading(
        "Batch Inspection",
        "Select a folder. SmartQC will inspect all supported images inside it."
    )

    setup, output = st.columns([1, 2], gap="large")

    with setup, st.container(key="batch_setup"):

        batch_files = st.file_uploader(
            "Select inspection folder",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files="directory",
            key="batch_uploader",
            help="Select a folder. SmartQC will inspect all supported images inside it."
        )

        batch_threshold = st.slider(
            "Batch confidence threshold (%)",
            min_value=50,
            max_value=99,
            value=70,
            step=1,
            key="batch_threshold"
        )

        if batch_files:
            st.caption(f"{len(batch_files)} image(s) found in the selected folder.")

        run_batch = st.button(
            "Run Batch Inspection",
            type="primary",
            width="stretch",
            disabled=not batch_files
        )

    with output:

        if run_batch:

            batch_results = []
            progress = st.progress(0)
            status = st.empty()

            for index, file in enumerate(batch_files):

                status.write(f"Inspecting {index + 1}/{len(batch_files)}: {file.name}")

                try:

                    image_rgb = np.array(Image.open(file).convert("RGB"))

                    label, confidence, latency_ms, per_class = predict_image(image_rgb)

                    uncertain = confidence < batch_threshold / 100.0

                    batch_results.append(
                        {
                            "File": file.name,
                            "Result": "Uncertain" if uncertain else label,
                            "Confidence (%)": round(confidence * 100, 1),
                            "Latency (ms)": round(latency_ms, 2),
                            "Backend": "CPU"
                        }
                    )

                    add_history(
                        filename=file.name,
                        label=label,
                        confidence=confidence,
                        latency_ms=latency_ms,
                        uncertain=uncertain
                    )

                except Exception:

                    batch_results.append(
                        {
                            "File": file.name,
                            "Result": "Error",
                            "Confidence (%)": 0.0,
                            "Latency (ms)": 0.0,
                            "Backend": "CPU"
                        }
                    )

                progress.progress((index + 1) / len(batch_files))

            status.empty()
            progress.empty()

            st.session_state.batch_results = pd.DataFrame(batch_results)

            st.success(f"Completed inspection of {len(batch_results)} image(s).")

        batch_df = st.session_state.get("batch_results")

        if batch_df is not None and not batch_df.empty:

            counts = batch_df["Result"].value_counts()
            valid = [int(counts.get(k, 0)) for k in ("Good", "Defective", "Uncertain")]

            numbers(
                [
                    ("Total", sum(valid)),
                    ("Good", valid[0]),
                    ("Defective", valid[1]),
                    ("Uncertain", valid[2])
                ]
            )

            st.dataframe(batch_df, width="stretch", hide_index=True)

            st.download_button(
                "Export Batch Results to CSV",
                data=batch_df.to_csv(index=False),
                file_name="smartqc_batch_results.csv",
                mime="text/csv"
            )

        elif batch_files:

            empty("Ready to inspect", "Press Run Batch Inspection to check every image.")

        else:

            empty("No folder yet", "Select a folder to start a batch inspection.")


# ============================================================================
# HISTORY TAB
# ============================================================================

with history_tab:

    heading(
        "Inspection History",
        "History shown here is for the current browser session."
    )

    summary = calculate_summary()

    if summary["total"] > 0:

        df_history = history_dataframe()

        numbers(
            [
                ("Total", summary["total"]),
                ("Good", summary["good"]),
                ("Defective", summary["defective"]),
                ("Uncertain", summary["uncertain"])
            ]
        )

        st.dataframe(df_history, width="stretch", hide_index=True)

        with st.container(horizontal=True):

            st.download_button(
                "Export History CSV",
                data=df_history.to_csv(index=False),
                file_name="smartqc_history.csv",
                mime="text/csv"
            )

            if st.button("Clear Current Session History"):
                st.session_state.history = []
                st.rerun()

    else:

        empty("No inspections yet", "Every photo you inspect is listed here.")


# ============================================================================
# TREND TAB
# ============================================================================

with trend_tab:

    heading(
        "Defect Rate Trend",
        "Rolling defect rate over the last 10 inspections in this session."
    )

    df_history = history_dataframe()

    if not df_history.empty:

        total = len(df_history)
        is_defective = df_history["Result"].eq("Defective").astype(int)
        defective = int(is_defective.sum())

        numbers(
            [
                ("Total Inspections", total),
                ("Defective", defective),
                ("Defect Rate", f"{defective / total * 100:.1f}%")
            ]
        )

        trend_df = pd.DataFrame(
            {
                "Inspection": range(1, total + 1),
                "Defect rate": is_defective.rolling(
                    window=min(10, total),
                    min_periods=1
                ).mean()
            }
        )

        st.altair_chart(
            alt.Chart(trend_df)
            .mark_line(color="#111111", strokeWidth=2, point={"color": "#111111", "size": 45})
            .encode(
                x=alt.X(
                    "Inspection:Q",
                    title="Inspection number",
                    scale=alt.Scale(domain=[1, max(total, 2)], nice=False),
                    axis=alt.Axis(format="d", tickMinStep=1, grid=False)
                ),
                y=alt.Y(
                    "Defect rate:Q",
                    title="Defect rate",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%", tickCount=5)
                ),
                tooltip=["Inspection", alt.Tooltip("Defect rate:Q", format=".0%")]
            )
            .properties(height=320),
            width="stretch"
        )

    else:

        empty("No trend yet", "Run a few inspections to generate the trend.")


# ============================================================================
# EXPLAINABILITY TAB
# ============================================================================

with explainability_tab:

    heading(
        "Grad-CAM Explainability",
        "Grad-CAM highlights image regions that influenced the model's prediction."
    )

    last = st.session_state.last_result

    if last is not None:

        numbers(
            [
                ("Prediction", last["label"]),
                ("Confidence", f"{last['confidence'] * 100:.1f}%")
            ]
        )

        left, right = st.columns(2, gap="medium")

        with left:
            st.markdown("### Original Image")
            st.image(last["image"], width="stretch")

        with right:
            st.markdown("### Grad-CAM Heatmap")
            st.image(last["overlay"], width="stretch")

        show(
            '<p class="lede">Warmer regions such as red and yellow contributed more '
            "strongly to the model's decision. Grad-CAM explains what the model "
            "looked at. It is not a pixel-level defect mask.</p>"
        )

    else:

        empty("Nothing to explain yet", "Run an inspection first. The latest one appears here.")


# ============================================================================
# FOOTER
# ============================================================================

show(
    '<div class="foot">Built by Samay Thakur. This public web demo runs on a CPU. '
    "The Snapdragon NPU path belongs to the original Windows app. "
    f'<a href="{GITHUB_URL}" target="_blank" rel="noopener">See the code on GitHub</a></div>'
)
