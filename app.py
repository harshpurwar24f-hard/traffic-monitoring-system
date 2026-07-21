import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import streamlit as st

from main import process_video


BASE_DIR = Path(__file__).resolve().parent
TEMP_DIR = BASE_DIR / "temp"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_css():
    css_path = BASE_DIR / "assets" / "style.css"
    with css_path.open(encoding="utf-8") as css_file:
        st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)


def stage_uploaded_video(uploaded_file):
    """Persist an upload once per Streamlit session without a second byte copy."""
    upload_id = getattr(uploaded_file, "file_id", None) or f"{uploaded_file.name}:{uploaded_file.size}"
    if (
        st.session_state.get("uploaded_video_id") == upload_id
        and os.path.exists(st.session_state.get("uploaded_video_path", ""))
    ):
        return st.session_state["uploaded_video_path"]

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    input_path = TEMP_DIR / f"upload_{uuid4().hex}{suffix}"

    # getbuffer() exposes Streamlit's uploaded bytes as a memory view; unlike
    # getvalue(), it does not create another full in-memory copy of the video.
    with input_path.open("wb") as output_file:
        output_file.write(uploaded_file.getbuffer())

    st.session_state["uploaded_video_id"] = upload_id
    st.session_state["uploaded_video_path"] = str(input_path)
    st.session_state.pop("processed_video_path", None)
    return str(input_path)


st.set_page_config(page_title="Traffic Monitoring System", page_icon="🚦", layout="wide")
load_css()

st.markdown(
    """
    <div class="hero">
    <h1>🚦 Intelligent Traffic Monitoring System</h1>
    <p>AI Powered Vehicle Detection, Tracking & Counting</p>
    <p>YOLOv8 • DeepSORT • OpenCV • Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True,
)

for column, icon, label in zip(st.columns(4), ("🚗", "🚌", "🚚", "🏍"), ("Cars", "Buses", "Trucks", "Motorcycles")):
    with column:
        st.markdown(f'<div class="feature-card"><h2>{icon}</h2><h4>{label}</h4></div>', unsafe_allow_html=True)

left, right = st.columns([2, 1])
with left:
    st.subheader("📤 Upload Traffic Video")
    st.write("Upload a traffic-surveillance video for vehicle detection, tracking, counting, and class-wise analytics.")
with right:
    st.info("**Supported formats**\n\nMP4 • AVI • MOV • MKV")

st.divider()
uploaded_file = st.file_uploader("Choose a traffic video", type=["mp4", "avi", "mov", "mkv"])

if uploaded_file is not None:
    upload_progress = st.progress(0, text="Preparing uploaded video…")
    input_path = stage_uploaded_video(uploaded_file)
    upload_progress.progress(100, text="Video ready for processing")
    st.success(f"Video uploaded successfully ({uploaded_file.size / (1024 * 1024):.1f} MB).")

    with st.expander("Processing settings", expanded=False):
        detection_interval = st.slider(
            "Run YOLO every N frames",
            min_value=1,
            max_value=10,
            value=2,
            help="DeepSORT predicts between detector frames. Use 1 for dense traffic or 2–3 for faster processing.",
        )
        pixels_per_meter = st.number_input(
            "Pixels per metre (camera calibration)",
            min_value=1.0,
            value=20.0,
            step=1.0,
            help="Measure a known road distance in the image and divide pixels by metres. Speeds are approximate without perspective calibration.",
        )

    if st.button("▶ Start Detection", type="primary"):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / f"processed_{uuid4().hex}.mp4"
        progress_bar = st.progress(0, text="Opening video…")
        progress_details = st.empty()
        started_at = perf_counter()

        def update_progress(status):
            total_frames = status.get("total_frames", 0)
            frame_number = status.get("frame_number", 0)
            percent = int(status.get("percent", 0))
            elapsed = perf_counter() - started_at
            eta_seconds = status.get("eta_seconds")
            eta_text = "calculating…" if eta_seconds is None else f"{eta_seconds:.0f}s"
            progress_bar.progress(min(100, max(0, percent)), text=f"Processing frame {frame_number:,} of {total_frames:,}")
            progress_details.caption(f"{percent}% complete • elapsed {elapsed:.0f}s • estimated remaining {eta_text}")

        try:
            result = process_video(
                input_path,
                str(output_path),
                detection_interval=detection_interval,
                pixels_per_meter=pixels_per_meter,
                progress_callback=update_progress,
            )
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Processing failed: {exc}")
        else:
            progress_bar.progress(100, text="Processing complete")
            st.session_state["processed_video_path"] = result
            st.success("Processing completed. Your annotated video is ready.")

processed_video_path = st.session_state.get("processed_video_path")
if processed_video_path and os.path.exists(processed_video_path):
    st.video(processed_video_path)
    with open(processed_video_path, "rb") as video_file:
        st.download_button(
            label="📥 Download Processed Video",
            data=video_file,
            file_name="traffic_detection.mp4",
            mime="video/mp4",
        )
