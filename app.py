"""Bangladesh Snake Classifier - Streamlit application.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st
from PIL import Image

from src.inference import InferenceError, PredictionResult, predict_image
from src.metadata import Metadata, MetadataError, load_metadata
from src.model_loader import LoadedModel, ModelLoadError, load_model
from src.preprocessing import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_BYTES,
    NORM_MEAN,
    NORM_STD,
    ImageValidationError,
    load_image_from_bytes,
)

logger = logging.getLogger("snake_app")

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_IMAGE_PATH = PROJECT_ROOT / "tests" / "samples" / "notebook_cell39_true_venomous.png"

# Values copied from the training notebook's printed outputs (extend_snake.ipynb,
# cell 21) for the model object that was saved in cell 42. They are reported,
# not re-measured.
NOTEBOOK_REPORTED = {
    "final_epoch": 13,
    "final_test_acc": 57.25,
    "test_images": 269,
}

st.set_page_config(
    page_title="Bangladesh Snake Classifier",
    page_icon="🐍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Styling (works cleanly in both Light and Dark Streamlit themes)
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
      .block-container {
        padding-top: 1.6rem;
        padding-bottom: 3rem;
        max-width: 1180px;
      }

      /* Hero Banner */
      .hero {
        background: linear-gradient(135deg, #0d3b2e 0%, #196449 55%, #2b8a62 100%);
        color: #ffffff;
        border-radius: 18px;
        padding: 1.75rem 2.1rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(13, 59, 46, 0.16);
      }
      .hero h1 {
        color: #ffffff;
        margin: 0.15rem 0 0.25rem 0;
        font-size: 2.05rem;
        font-weight: 700;
        letter-spacing: -0.01em;
      }
      .hero p.sub {
        color: #e4f6ec;
        margin: 0 0 0.65rem 0;
        font-size: 1.08rem;
        font-weight: 500;
      }
      .hero p.desc {
        color: #d2ecde;
        margin: 0;
        font-size: 0.94rem;
        line-height: 1.55;
        max-width: 820px;
      }
      .badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        margin: 0 0.35rem 0.55rem 0;
        background: rgba(255, 255, 255, 0.16);
        color: #ffffff;
        border: 1px solid rgba(255, 255, 255, 0.28);
      }

      /* Step Indicator */
      .steps {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.75rem;
        margin-bottom: 1.4rem;
      }
      .step {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.7rem 0.95rem;
        border-radius: 12px;
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.18);
        font-size: 0.88rem;
        opacity: 0.72;
        transition: all 0.2s ease;
      }
      .step.active {
        opacity: 1;
        border-color: #2b8a62;
        box-shadow: 0 2px 10px rgba(43, 138, 98, 0.14);
        font-weight: 600;
      }
      .step.done {
        opacity: 0.95;
        border-color: rgba(43, 138, 98, 0.45);
      }
      .step-num {
        width: 24px;
        height: 24px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.78rem;
        font-weight: 700;
        flex-shrink: 0;
        background: rgba(128, 128, 128, 0.2);
      }
      .step.active .step-num,
      .step.done .step-num {
        background: #2b8a62;
        color: #ffffff;
      }

      /* Cards */
      .card {
        background: var(--secondary-background-color);
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        border: 1px solid rgba(128, 128, 128, 0.18);
        margin-bottom: 1rem;
      }
      .card-venom {
        border-left: 6px solid #d63939;
      }
      .card-safe {
        border-left: 6px solid #2b8a62;
      }
      .card-unk {
        border-left: 6px solid #6c757d;
      }

      /* Result typography */
      .result-top {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        flex-wrap: wrap;
        gap: 0.6rem;
      }
      .result-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        opacity: 0.7;
        font-weight: 600;
      }
      .result-value {
        font-size: 1.95rem;
        font-weight: 700;
        margin: 0.1rem 0 0.55rem 0;
        line-height: 1.15;
      }
      .score-big {
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0.1rem 0 0.4rem 0;
      }

      /* Pills */
      .pill {
        display: inline-block;
        padding: 0.28rem 0.8rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.83rem;
      }
      .pill-venom { background: #fde2e1; color: #a61b1b; }
      .pill-safe  { background: #dcf3e6; color: #155d34; }
      .pill-unk   { background: #e9ecef; color: #495057; }

      /* Score bars */
      .bar-row { margin: 0.65rem 0; }
      .bar-head {
        display: flex;
        justify-content: space-between;
        font-size: 0.92rem;
        margin-bottom: 0.25rem;
      }
      .bar-track {
        background: rgba(128, 128, 128, 0.16);
        border-radius: 999px;
        height: 12px;
        overflow: hidden;
      }
      .bar-fill {
        height: 100%;
        border-radius: 999px;
        background: #2b8a62;
        transition: width 0.35s ease;
      }
      .bar-fill.venom  { background: #d63939; }
      .bar-fill.second { background: #8aa79a; opacity: 0.75; }

      /* Empty state placeholder */
      .empty-state {
        border: 2px dashed rgba(128, 128, 128, 0.28);
        border-radius: 16px;
        padding: 2.2rem 1.6rem;
        text-align: center;
        margin-bottom: 1rem;
      }
      .empty-icon {
        font-size: 2.6rem;
        margin-bottom: 0.5rem;
      }
      .empty-title {
        font-size: 1.12rem;
        font-weight: 600;
        margin-bottom: 0.35rem;
      }
      .tips-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 0.55rem;
        margin-top: 1.1rem;
        text-align: left;
      }
      .tip-item {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.15);
        border-radius: 10px;
        padding: 0.6rem 0.8rem;
        font-size: 0.84rem;
      }

      /* Key-Value & muted text */
      .muted {
        font-size: 0.84rem;
        opacity: 0.78;
        line-height: 1.5;
      }
      .kv {
        display: grid;
        grid-template-columns: 145px 1fr;
        gap: 0.42rem 0.85rem;
        font-size: 0.92rem;
        word-break: break-word;
      }
      .kv div:nth-child(odd) { opacity: 0.72; }
      .img-meta {
        font-size: 0.82rem;
        opacity: 0.75;
        margin-top: 0.25rem;
        margin-bottom: 0.75rem;
      }

      @media (max-width: 768px) {
        .steps { grid-template-columns: 1fr; }
        .tips-grid { grid-template-columns: 1fr; }
        .kv { grid-template-columns: 1fr; gap: 0.15rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
def _configured_model_url() -> Optional[str]:
    """Read optional MODEL_URL from Streamlit secrets or environment variables."""
    try:
        if "MODEL_URL" in st.secrets:
            val = str(st.secrets["MODEL_URL"]).strip()
            if val:
                return val
    except Exception:
        pass
    val = os.environ.get("MODEL_URL", "").strip()
    return val or None


@st.cache_resource(show_spinner="Loading the trained model (downloading on first run if needed)…")
def get_model() -> LoadedModel:
    return load_model(download_url=_configured_model_url())


@st.cache_resource(show_spinner=False)
def get_metadata() -> Metadata:
    return load_metadata()


def try_load_model() -> Optional[LoadedModel]:
    try:
        return get_model()
    except ModelLoadError as exc:
        st.error(f"**Model could not be loaded.** {exc}")
    except Exception:  # never expose stack traces to end users
        logger.exception("Unexpected model loading failure")
        st.error("**Model could not be loaded** due to an unexpected error. Check the server logs.")
    return None


def try_load_metadata() -> Optional[Metadata]:
    try:
        return get_metadata()
    except MetadataError as exc:
        st.warning(f"Reference information unavailable: {exc}")
    except Exception:
        logger.exception("Unexpected metadata loading failure")
        st.warning("Reference information unavailable due to an unexpected error.")
    return None


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def status_pill(status: str) -> str:
    cls = {"Venomous": "pill-venom", "Non-Venomous": "pill-safe"}.get(status, "pill-unk")
    icon = {"Venomous": "⚠️ ", "Non-Venomous": "✓ "}.get(status, "")
    return f'<span class="pill {cls}">{icon}{html.escape(status)}</span>'


def score_bars(result: PredictionResult, k: int = 3) -> str:
    rows = []
    for i, cs in enumerate(result.top_k(k)):
        pct = cs.score * 100
        if i == 0 and cs.class_name.lower() == "venomous":
            bar_cls = "venom"
        elif i == 0:
            bar_cls = ""
        else:
            bar_cls = "second"
        rows.append(
            f'<div class="bar-row">'
            f'  <div class="bar-head">'
            f'    <span>{"<strong>" + html.escape(cs.class_name) + "</strong>" if i == 0 else html.escape(cs.class_name)}</span>'
            f'    <span><strong>{pct:.2f}%</strong></span>'
            f'  </div>'
            f'  <div class="bar-track">'
            f'    <div class="bar-fill {bar_cls}" style="width:{pct:.2f}%"></div>'
            f'  </div>'
            f'</div>'
        )
    return "".join(rows)


def render_header(lm: Optional[LoadedModel], meta: Optional[Metadata]) -> None:
    binary = lm is not None and meta is not None and meta.label_type == "venom_category"
    desc = (
        "Upload a snake photograph or take one with your camera, then click "
        "<b>Identify Snake</b> to classify it with the trained PyTorch model. "
        + (
            "The currently loaded model predicts a <b>venom category</b> "
            "(Venomous / Non Venomous); it does not identify individual species."
            if binary
            else "Results show the model's top classes and their scores."
        )
    )
    st.markdown(
        f"""
        <div class="hero">
          <span class="badge">AI · Deep Learning</span>
          <span class="badge">Computer Vision</span>
          <span class="badge">PyTorch · Local CPU</span>
          <h1>🐍 Bangladesh Snake Classifier</h1>
          <p class="sub">AI-Based Snake Species Recognition and Classification</p>
          <p class="desc">{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_steps(has_image: bool, has_result: bool) -> None:
    s1 = "done" if has_image else "active"
    s2 = "done" if has_result else ("active" if has_image else "")
    s3 = "active" if has_result else ""
    n1 = "✓" if has_image else "1"
    n2 = "✓" if has_result else "2"
    st.markdown(
        f"""
        <div class="steps">
          <div class="step {s1}"><span class="step-num">{n1}</span><span>Add a snake photo</span></div>
          <div class="step {s2}"><span class="step-num">{n2}</span><span>Click Identify Snake</span></div>
          <div class="step {s3}"><span class="step-num">3</span><span>Review scores &amp; info</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(lm: Optional[LoadedModel], meta: Optional[Metadata]) -> None:
    with st.sidebar:
        st.header("Quick guide")
        st.markdown(
            "1. **Choose a photo** using Upload, Camera, or the built-in sample.\n"
            "2. **Click Identify Snake** to run the model on your computer.\n"
            "3. **Read the scores** carefully — remember they are AI estimates, not medical advice."
        )

        if lm is not None and lm.architecture == "mycnn":
            st.warning(
                f"**Research demo caveat:** The notebook reports **{NOTEBOOK_REPORTED['final_test_acc']}%** "
                f"test accuracy for this saved checkpoint (epoch {NOTEBOOK_REPORTED['final_epoch']}, "
                f"{NOTEBOOK_REPORTED['test_images']} test images). Treat results as a demonstration only."
            )

        st.divider()
        st.subheader("About the model")
        if lm is None:
            st.info("No model loaded.")
        else:
            st.markdown(
                f"""
                <div class="kv">
                  <div>Model</div><div>{html.escape(lm.architecture_label)}</div>
                  <div>Classes</div><div>{html.escape(", ".join(lm.class_names))}</div>
                  <div>Runs on</div><div>Local {lm.device.type.upper()} (offline)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("Technical details"):
                st.markdown(
                    f"""
                    <div class="kv">
                      <div>Input shape</div><div>1 × 3 × {lm.img_size} × {lm.img_size}</div>
                      <div>Normalisation</div><div>mean {NORM_MEAN}<br>std {NORM_STD}</div>
                      <div>Output</div><div>Raw logits → softmax</div>
                      <div>Parameters</div><div>{lm.num_parameters:,}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if meta and meta.dataset_url:
            st.divider()
            st.caption(
                f"Training data: [{meta.dataset_name or 'dataset'}]({meta.dataset_url})"
            )


def render_empty_results(has_image: bool) -> None:
    if has_image:
        st.markdown(
            """
            <div class="empty-state">
              <div class="empty-icon">🔍</div>
              <div class="empty-title">Image ready to classify</div>
              <div class="muted">Click the <b>Identify Snake</b> button on the left to see the model's prediction and scores.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="empty-state">
              <div class="empty-icon">🐍</div>
              <div class="empty-title">Waiting for a snake photo</div>
              <div class="muted">Upload an image on the left, use your camera, or click <b>Try Sample Image</b> to see how it works.</div>
              <div class="tips-grid">
                <div class="tip-item">☀️ <b>Good lighting</b><br><span class="muted">Avoid dark shadows or heavy glare.</span></div>
                <div class="tip-item">🎯 <b>Clear subject</b><br><span class="muted">Keep the snake centered and in focus.</span></div>
                <div class="tip-item">🖼️ <b>Supported files</b><br><span class="muted">JPG, JPEG, PNG, or WEBP (up to 10 MB).</span></div>
                <div class="tip-item">🛡️ <b>Stay safe</b><br><span class="muted">Never get close to a live snake for a photo.</span></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_result(result: PredictionResult, lm: LoadedModel, meta: Optional[Metadata]) -> None:
    info = meta.lookup(result.top_class) if meta else None
    binary = meta is not None and meta.label_type == "venom_category"

    status_for_card = info.venom_status if (info and info.found) else "Unknown"
    card_accent = {
        "Venomous": "card-venom",
        "Non-Venomous": "card-safe",
    }.get(status_for_card, "card-unk")

    pill_html = status_pill(status_for_card) if (info and info.found) else ""

    st.markdown(
        f"""
        <div class="card {card_accent}">
          <div class="result-top">
            <div>
              <div class="result-label">{"Predicted category" if binary else "Predicted class"}</div>
              <div class="result-value">{html.escape(result.top_class)}</div>
            </div>
            <div>{pill_html}</div>
          </div>
          <div class="result-label">Model score</div>
          <div class="score-big">{result.top_score * 100:.2f}%</div>
          <div class="muted">
            Classification status: <b>Prediction complete</b> ·
            class index {result.top_index} of {len(lm.class_names)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### Classification scores")
    st.markdown(
        f'<div class="card">{score_bars(result)}'
        '<div class="muted" style="margin-top:.7rem;">These are softmax outputs of the '
        "model, not calibrated probabilities. A high score does <b>not</b> guarantee a "
        "correct identification.</div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("##### Reference information")
    if meta is None:
        st.info("Reference information is unavailable. Venom status: **Unknown**.")
        return
    if info is None or not info.found:
        st.info(f"No reference record exists for “{result.top_class}”. Venom status: **Unknown**.")
        return

    rows = []
    if info.common_name:
        rows.append(("Common name", html.escape(info.common_name)))
    if info.scientific_name:
        rows.append(("Scientific name", f"<i>{html.escape(info.scientific_name)}</i>"))
    rows.append(("Venom status (label)" if binary else "Venom status", status_pill(info.venom_status)))
    if info.source:
        src = html.escape(info.source)
        rows.append(("Source", f'<a href="{src}" target="_blank" rel="noopener">{src}</a>'))
    kv = "".join(f"<div>{k}</div><div>{v}</div>" for k, v in rows)
    note = (
        f'<div class="muted" style="margin-top:.75rem;">{html.escape(info.source_note)}</div>'
        if info.source_note
        else ""
    )
    st.markdown(f'<div class="card"><div class="kv">{kv}</div>{note}</div>', unsafe_allow_html=True)

    if binary:
        st.caption(
            "This model was trained on two categories only, so species name and scientific "
            "name are not available. The venom status above is the predicted label itself — "
            "it is not independent verification."
        )


def render_history() -> None:
    history = st.session_state.get("history", [])
    if not history:
        return
    st.divider()
    with st.expander(f"Recent classifications in this session ({len(history)})", expanded=False):
        for item in history:
            st.markdown(
                f"- **{item['time']}** · `{item['name']}` → **{item['pred']}** "
                f"(model score: {item['score']:.2f}%)"
            )
        if st.button("Clear session history", key="clear_history"):
            st.session_state["history"] = []
            st.rerun()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    lm = try_load_model()
    meta = try_load_metadata()

    if lm is not None and meta is not None:
        missing = meta.missing_for(lm.class_names)
        if missing:
            st.warning("Reference information missing for: " + ", ".join(missing))

    render_header(lm, meta)
    render_sidebar(lm, meta)

    # Track whether the user clicked "Try Sample Image"
    if "use_sample" not in st.session_state:
        st.session_state["use_sample"] = False
    if "history" not in st.session_state:
        st.session_state["history"] = []

    step_placeholder = st.empty()

    left, right = st.columns([1, 1], gap="large")

    image: Optional[Image.Image] = None
    image_name: Optional[str] = None
    file_key: Optional[str] = None

    with left:
        st.subheader("1 · Choose a snake image")
        tab_upload, tab_camera = st.tabs(["📁 Upload photo", "📷 Use camera"])

        raw_bytes: Optional[bytes] = None
        with tab_upload:
            uploaded = st.file_uploader(
                f"Drag & drop or browse ({', '.join(e.upper() for e in ALLOWED_EXTENSIONS)}, "
                f"max {MAX_FILE_BYTES // 1_048_576} MB)",
                type=list(ALLOWED_EXTENSIONS),
                accept_multiple_files=False,
            )
            if uploaded is not None:
                st.session_state["use_sample"] = False
                raw_bytes = uploaded.getvalue()
                image_name = uploaded.name
                file_key = f"upload:{uploaded.name}:{uploaded.size}"

            if SAMPLE_IMAGE_PATH.is_file() and uploaded is None:
                sample_cols = st.columns([1, 1])
                with sample_cols[0]:
                    if st.button("🧪 Try Sample Image", width="stretch"):
                        st.session_state["use_sample"] = True
                        st.rerun()
                with sample_cols[1]:
                    if st.session_state["use_sample"] and st.button("✖ Clear sample", width="stretch"):
                        st.session_state["use_sample"] = False
                        st.session_state.pop("result", None)
                        st.session_state.pop("result_key", None)
                        st.rerun()

        with tab_camera:
            st.caption("Never approach a live snake to take a photo. Use this only for printed photos or safe demonstrations.")
            cam_photo = st.camera_input("Take a photo")
            if cam_photo is not None:
                st.session_state["use_sample"] = False
                raw_bytes = cam_photo.getvalue()
                image_name = cam_photo.name or "camera_capture.jpg"
                file_key = f"camera:{len(raw_bytes)}:{hash(raw_bytes[:64])}"

        if raw_bytes is None and st.session_state.get("use_sample") and SAMPLE_IMAGE_PATH.is_file():
            raw_bytes = SAMPLE_IMAGE_PATH.read_bytes()
            image_name = f"Sample ({SAMPLE_IMAGE_PATH.name})"
            file_key = f"sample:{SAMPLE_IMAGE_PATH.name}"

        if raw_bytes is not None:
            try:
                image = load_image_from_bytes(raw_bytes)
            except ImageValidationError as exc:
                st.error(str(exc))
            except Exception:
                logger.exception("Unexpected image decoding failure")
                st.error("The image could not be processed.")

        if image is not None:
            st.image(image, width="stretch")
            size_kb = len(raw_bytes) / 1024 if raw_bytes else 0
            st.markdown(
                f'<div class="img-meta">📎 {html.escape(image_name or "image")} · '
                f'{image.width} × {image.height} px · {size_kb:.0f} KB</div>',
                unsafe_allow_html=True,
            )

        identify = st.button(
            "🔍 Identify Snake",
            type="primary",
            width="stretch",
            disabled=(image is None or lm is None),
        )

    # Keep the last result for the current image across reruns.
    if st.session_state.get("result_key") != file_key:
        st.session_state.pop("result", None)

    with right:
        st.subheader("2 · Classification result")
        if lm is None:
            st.info("The model must be available before predictions can be made.")
        else:
            if identify and image is not None:
                try:
                    with st.spinner("Analyzing image…"):
                        res = predict_image(lm, image)
                        st.session_state["result"] = res
                        st.session_state["result_key"] = file_key
                        st.session_state["history"].insert(
                            0,
                            {
                                "time": datetime.now().strftime("%H:%M:%S"),
                                "name": image_name or "image",
                                "pred": res.top_class,
                                "score": res.top_score * 100,
                            },
                        )
                        st.session_state["history"] = st.session_state["history"][:10]
                except (InferenceError, ImageValidationError) as exc:
                    st.error(f"Prediction failed: {exc}")
                except Exception:
                    logger.exception("Unexpected inference failure")
                    st.error("Prediction failed due to an unexpected error.")

            result = st.session_state.get("result")
            if result is not None:
                render_result(result, lm, meta)
            else:
                render_empty_results(has_image=(image is not None))

    # Populate the 3-step indicator now that we know whether image & result exist.
    with step_placeholder.container():
        render_steps(has_image=(image is not None), has_result=(st.session_state.get("result") is not None))

    render_history()


main()
