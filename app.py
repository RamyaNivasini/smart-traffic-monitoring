import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
from collections import defaultdict
 
from lane_detection import detect_lanes
from vehicle_detection import detect_vehicles, reset_tracker
from utils import assign_lanes, lighting_condition, draw_overlay
 
# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Traffic Monitor",
    page_icon="🚦",
    layout="wide",
)
 
st.markdown("""
<style>
    .main > div { max-width: 1200px; margin: auto; }
    .metric-card {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 16px 20px;
        border: 1px solid #313155;
    }
    .stProgress > div > div { background-color: #00c87a; }
    h1 { letter-spacing: -1px; }
</style>
""", unsafe_allow_html=True)
 
# ── Header ────────────────────────────────────────────────────────────────────
st.title("🚦 Smart Traffic Monitoring System")
st.caption("YOLOv8 · Multi-lane detection · Vehicle tracking · Lighting analysis")
st.divider()
 
# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    conf_threshold = st.slider("Detection Confidence", 0.25, 0.85, 0.40, 0.05,
                               help="Minimum YOLO confidence to count a detection.")
    frame_skip = st.slider("Process Every N Frames", 1, 5, 1,
                           help="Skip frames for speed. 1 = process all.")
    show_raw   = st.checkbox("Show raw (un-annotated) frame", value=False)
    st.divider()
    st.info("Upload a traffic video to begin analysis.")
 
# ── Upload ────────────────────────────────────────────────────────────────────
video_file = st.file_uploader(
    "Upload Traffic Video",
    type=["mp4", "avi", "mov", "mkv"],
    help="Supports MP4, AVI, MOV, MKV up to 200 MB."
)
 
if not video_file:
    st.markdown("""
    ### How it works
    1. Upload a traffic video (dashcam, CCTV, drone footage)
    2. The system detects lanes using OpenCV Hough transforms
    3. YOLOv8 detects vehicles frame-by-frame with persistent tracking
    4. Vehicles are assigned to lanes using geometric lane boundary interpolation
    5. Lighting conditions are classified per frame
    6. Summary statistics are shown after processing
    """)
    st.stop()
 
# ── Process video ─────────────────────────────────────────────────────────────
reset_tracker()   # clear any previous video's tracker state
 
# Write upload to a temp file (Streamlit gives us a BytesIO object)
suffix = os.path.splitext(video_file.name)[-1]
with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
    tmp.write(video_file.read())
    tmp_path = tmp.name
 
cap = cv2.VideoCapture(tmp_path)
if not cap.isOpened():
    st.error("Could not open video file. Please try a different format.")
    st.stop()
 
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps          = cap.get(cv2.CAP_PROP_FPS) or 25
duration_s   = total_frames / fps
 
st.info(f"Video loaded — **{total_frames} frames**, **{fps:.1f} FPS**, "
        f"**{duration_s:.1f}s** duration")
 
# ── Layout during processing ──────────────────────────────────────────────────
col_video, col_stats = st.columns([3, 2])
with col_video:
    frame_window = st.empty()
with col_stats:
    st.subheader("Live Stats")
    metric_frame    = st.empty()
    metric_vehicles = st.empty()
    metric_lanes    = st.empty()
    metric_lighting = st.empty()
 
progress_bar  = st.progress(0, text="Processing…")
status_text   = st.empty()
 
# ── Accumulators ──────────────────────────────────────────────────────────────
lighting_stats        = defaultdict(int)           # condition → frame count
vehicles_by_lighting  = defaultdict(int)           # condition → vehicle count
lane_vehicle_totals   = defaultdict(int)           # lane label → total
unique_vehicle_ids    = set()
frames_processed      = 0
frame_idx             = 0
no_lane_frames        = 0
t_start               = time.time()
 
# ── Frame loop ────────────────────────────────────────────────────────────────
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
 
    frame_idx += 1
 
    # Optional frame skipping for speed
    if frame_idx % frame_skip != 0:
        continue
 
    frame = cv2.resize(frame, (960, 540))
    raw   = frame.copy()   # keep un-annotated copy for lighting analysis
 
    # Lighting — measured on RAW frame BEFORE drawing anything
    lighting = lighting_condition(raw)
    lighting_stats[lighting] += 1
 
    # Lane detection
    try:
        frame, lane_boundaries, n_lanes = detect_lanes(frame)
    except Exception:
        lane_boundaries, n_lanes = [], 0
        no_lane_frames += 1
 
    if n_lanes == 0:
        no_lane_frames += 1
 
    # Vehicle detection + tracking
    vehicles = detect_vehicles(frame if not show_raw else raw)
 
    # Lane assignment
    lane_counts, vehicle_lane = assign_lanes(vehicles, lane_boundaries)
 
    # Accumulate stats
    vehicles_by_lighting[lighting] += len(vehicles)
    for label, cnt in lane_counts.items():
        lane_vehicle_totals[label] += cnt
    for v in vehicles:
        unique_vehicle_ids.add(v[4])   # track_id
 
    # Draw HUD
    frame = draw_overlay(frame, lane_counts, lighting, vehicles, vehicle_lane)
 
    frames_processed += 1
 
    # ── Update UI ─────────────────────────────────────────────────────────────
    frame_window.image(frame, channels="BGR", use_container_width=True)
 
    with metric_frame:
        st.metric("Frames processed", frames_processed)
    with metric_vehicles:
        st.metric("Unique vehicles tracked", len(unique_vehicle_ids))
    with metric_lanes:
        lanes_str = " | ".join(f"{k}: {v}" for k, v in sorted(lane_counts.items()))
        st.metric("Current frame lanes", lanes_str or "—")
    with metric_lighting:
        st.metric("Current lighting", lighting)
 
    progress = min(frame_idx / max(total_frames, 1), 1.0)
    elapsed  = time.time() - t_start
    fps_proc = frames_processed / max(elapsed, 1e-3)
    progress_bar.progress(progress,
        text=f"Processing… {frame_idx}/{total_frames} frames  |  {fps_proc:.1f} fps")
 
cap.release()
os.unlink(tmp_path)
progress_bar.empty()
status_text.success("✅ Video processing complete!")
 
# ── Summary dashboard ─────────────────────────────────────────────────────────
st.divider()
st.header("📊 Analysis Summary")
 
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total frames processed", frames_processed)
c2.metric("Unique vehicles tracked", len(unique_vehicle_ids))
c3.metric("Frames w/o lane detection", no_lane_frames,
          delta=f"{no_lane_frames/max(frames_processed,1)*100:.1f}%",
          delta_color="inverse")
c4.metric("Processing speed",
          f"{frames_processed / max(time.time()-t_start,1):.1f} fps")
 
st.divider()
 
col_a, col_b = st.columns(2)
 
with col_a:
    st.subheader("🚗 Vehicles per Lane (cumulative)")
    if lane_vehicle_totals:
        import pandas as pd
        df_lanes = pd.DataFrame(
            {"Lane": list(lane_vehicle_totals.keys()),
             "Vehicles Detected": list(lane_vehicle_totals.values())}
        ).sort_values("Lane")
        st.bar_chart(df_lanes.set_index("Lane"))
    else:
        st.warning("No lane data collected.")
 
with col_b:
    st.subheader("💡 Lighting Condition Breakdown")
    if lighting_stats:
        import pandas as pd
        df_light = pd.DataFrame({
            "Condition": list(lighting_stats.keys()),
            "Frame Count": list(lighting_stats.values())
        })
        st.bar_chart(df_light.set_index("Condition"))
 
st.divider()
st.subheader("🔍 Vehicles Detected Under Each Lighting Condition")
import pandas as pd
df_vl = pd.DataFrame([
    {"Lighting": k,
     "Frames": lighting_stats.get(k, 0),
     "Total Vehicles Seen": vehicles_by_lighting.get(k, 0),
     "Avg Vehicles/Frame": round(
         vehicles_by_lighting.get(k, 0) / max(lighting_stats.get(k, 1), 1), 2
     )}
    for k in ["Bright", "Normal", "Low"]
])
st.dataframe(df_vl, use_container_width=True, hide_index=True)
 
st.caption("Built with YOLOv8 · OpenCV · Streamlit")