# 🚦 Smart Traffic Monitoring & Lane Detection System

A real-time computer vision pipeline that detects road lanes, tracks vehicles across frames, assigns vehicles to lanes, and classifies lighting conditions — all via an interactive Streamlit dashboard.

---

## Demo Output

| Feature | Example |
|---|---|
| Lane Detection | Left / Divider / Right boundaries drawn |
| Vehicle Tracking | Persistent IDs across frames (e.g. #3 Car · Lane 2) |
| Lane Assignment | Geometry-based (not midpoint heuristic) |
| Lighting | Low / Normal / Bright per frame |

---

## Architecture

```
app.py                  ← Streamlit UI, orchestrates the pipeline
│
├── lane_detection.py   ← Hough-based multi-lane detector
│     └── detect_lanes(frame) → (annotated_frame, boundaries, n_lanes)
│
├── vehicle_detection.py← YOLOv8 + IoU tracker
│     └── detect_vehicles(frame) → [(x1,y1,x2,y2,track_id,cls_id)]
│
└── utils.py            ← Assignment, lighting, HUD rendering
      ├── assign_lanes(vehicles, boundaries) → (lane_counts, vehicle_lane)
      ├── lighting_condition(raw_frame) → "Low"|"Normal"|"Bright"
      └── draw_overlay(...)
```

---

## Key Technical Decisions

### Lane Detection
- Trapezoidal ROI isolates the drivable region, reducing false edges
- Hough lines are classified into **left / divider / right** by slope sign and magnitude
- Each group is averaged via weighted polyfit (longer segments get higher weight)
- Lines are projected to full frame height for accurate vehicle assignment

### Vehicle Detection
- **YOLOv8n** (nano) for speed; confidence threshold = 0.40 to suppress false positives
- COCO classes used: `car (2)`, `motorcycle (3)`, `bus (5)`, `truck (7)`

### Vehicle Tracking
- Custom **IoU-based tracker** assigns persistent IDs across frames
- Prevents double-counting the same vehicle; cleans up tracks after 10 missing frames
- Enables per-vehicle trajectory analysis (extendable)

### Lane Assignment
- Uses **geometric interpolation** — for each vehicle's bottom-centre point, the x-position of each lane boundary is computed at that vehicle's y-coordinate
- Far more accurate than a single midpoint split, especially on curved or angled roads

### Lighting Analysis
- Applied to the **raw frame before annotation** to avoid brightness bias from drawn overlays

---

## Installation

```bash
git clone https://github.com/yourusername/traffic-monitoring-system.git
cd traffic-monitoring-system
pip install -r requirements.txt
```

The YOLOv8 model (`yolov8n.pt`) downloads automatically on first run.

---

## Run

```bash
streamlit run app.py
```

Upload any traffic video (MP4, AVI, MOV, MKV). Tested on:
- Highway dashcam footage
- Urban CCTV overhead video
- Drone traffic footage

---

## Datasets Used / Recommended

| Dataset | Purpose | Link |
|---|---|---|
| TuSimple | Lane detection benchmark (highway) | https://github.com/TuSimple/tusimple-benchmark/issues/3 |
| CULane | Lane detection (urban + night) | https://xingangpan.github.io/projects/CULane.html |
| UA-DETRAC | Multi-vehicle detection + tracking | https://detrac-db.rit.albany.edu/ |
| CityFlow | Vehicle re-ID + multi-camera tracking | https://www.aicitychallenge.org/ |

---

## Results

| Metric | Value |
|---|---|
| Detection model | YOLOv8n |
| Confidence threshold | 0.40 |
| Tracker | Custom IoU (threshold 0.30) |
| Lanes detected | Up to 3 (left, divider, right) |
| Processing speed | ~15–25 FPS on CPU (960×540) |

---

## Future Improvements

- [ ] Vehicle speed estimation via frame-to-frame displacement + camera calibration
- [ ] SORT / DeepSORT tracker integration for improved multi-object tracking
- [ ] Traffic density heatmap per lane
- [ ] Night-mode enhancement (CLAHE pre-processing before detection)
- [ ] Export per-vehicle CSV log with timestamps, lane, and class

---

## Tech Stack

| Component | Library |
|---|---|
| Object Detection | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) |
| Image Processing | OpenCV 4.9 |
| Numerical Computing | NumPy |
| Web Interface | Streamlit |
| Data Display | Pandas |

---

## References

1. Jocher et al., *Ultralytics YOLOv8*, 2023
2. Pan et al., *SCNN: Spatial CNN for Lane Detection*, AAAI 2018
3. Bradski & Kaehler, *Learning OpenCV*, O'Reilly Media, 2008
4. Bewley et al., *SORT: Simple Online and Realtime Tracking*, ICIP 2016

---

## License

For educational and research purposes only.
