import cv2
import numpy as np
 
 
# ── Lane assignment ───────────────────────────────────────────────────────────
 
def _x_at_y(boundary, y):
    """
    Interpolate the x position of a lane boundary line at a given y.
    boundary : (x_bottom, y_bottom, x_top, y_top)
    """
    x_bot, y_bot, x_top, y_top = boundary
    if y_bot == y_top:
        return x_bot
    t = (y - y_bot) / (y_top - y_bot)
    return x_bot + t * (x_top - x_bot)
 
 
def assign_lanes(vehicles, lane_boundaries):
    """
    Correctly assign each vehicle to a lane using the actual geometry of
    detected lane lines rather than a fixed midpoint.
 
    vehicles        : list of (x1,y1,x2,y2, track_id, cls_id)
    lane_boundaries : list of (x_bot,y_bot,x_top,y_top) — sorted left→right
                      at bottom of frame by the caller
 
    Returns:
        lane_counts : dict  {lane_label: count}  e.g. {"Lane 1": 2, "Lane 2": 3}
        vehicle_lane: dict  {track_id: lane_label}
    """
    if not lane_boundaries:
        # No lane info — bucket all into one group
        lane_counts  = {"Lane 1": len(vehicles)}
        vehicle_lane = {v[4]: "Lane 1" for v in vehicles}
        return lane_counts, vehicle_lane
 
    # Sort boundaries left→right by their x position at the bottom of frame
    boundaries = sorted(lane_boundaries, key=lambda b: b[0])
    n_zones    = len(boundaries) + 1   # N lines → N+1 zones (but only inner zones are lanes)
 
    lane_counts  = {}
    vehicle_lane = {}
 
    for v in vehicles:
        x1, y1, x2, y2 = v[:4]
        track_id        = v[4]
        # Use vehicle bottom-centre as representative point
        cx = (x1 + x2) // 2
        cy = y2
 
        # Find which zone this centre falls in
        zone = 0
        for b in boundaries:
            bx = _x_at_y(b, cy)
            if cx > bx:
                zone += 1
 
        label = f"Lane {zone + 1}"
        lane_counts[label]  = lane_counts.get(label, 0) + 1
        vehicle_lane[track_id] = label
 
    return lane_counts, vehicle_lane
 
 
# ── Lighting analysis ─────────────────────────────────────────────────────────
 
def lighting_condition(raw_frame):
    """
    Classify lighting from the RAW (un-annotated) frame.
    Returns one of: "Low" | "Normal" | "Bright"
    """
    gray       = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
 
    if brightness < 60:
        return "Low"
    elif brightness < 140:
        return "Normal"
    else:
        return "Bright"
 
 
# ── HUD overlay ───────────────────────────────────────────────────────────────
 
LIGHTING_COLOR = {
    "Low":    (0, 100, 255),   # orange-red
    "Normal": (0, 255, 255),   # yellow
    "Bright": (255, 255, 0),   # cyan
}
 
CLS_LABELS = {2: "Car", 3: "Moto", 5: "Bus", 7: "Truck"}
 
 
def draw_overlay(frame, lane_counts, lighting, vehicles, vehicle_lane):
    """
    Draw a translucent HUD panel with lane counts and lighting status.
    Also labels each vehicle bounding box with its track ID and lane.
 
    vehicles     : list of (x1,y1,x2,y2,track_id,cls_id)
    vehicle_lane : dict {track_id: lane_label}
    """
    # ── Panel dimensions ──────────────────────────────────────────────────────
    panel_h = 50 + max(len(lane_counts), 1) * 32 + 40
    panel_w = 260
 
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (panel_w, panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
 
    # Border
    cv2.rectangle(frame, (10, 10), (panel_w, panel_h), (80, 80, 80), 1)
 
    # Title
    cv2.putText(frame, "TRAFFIC HUD", (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
 
    # Lane counts
    for i, (label, count) in enumerate(sorted(lane_counts.items())):
        y = 70 + i * 32
        bar_w = min(count * 18, 160)
        cv2.rectangle(frame, (20, y - 14), (20 + bar_w, y + 4), (0, 180, 100), -1)
        cv2.putText(frame, f"{label}: {count} vehicle{'s' if count != 1 else ''}",
                    (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
 
    # Lighting
    lcolor = LIGHTING_COLOR.get(lighting, (200, 200, 200))
    cv2.putText(frame, f"Lighting: {lighting}",
                (20, panel_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, lcolor, 2)
 
    # ── Vehicle bounding boxes ────────────────────────────────────────────────
    for v in vehicles:
        x1, y1, x2, y2, track_id, cls_id = v
        lane  = vehicle_lane.get(track_id, "?")
        label = CLS_LABELS.get(cls_id, "Vehicle")
        color = (255, 80, 20)   # blue-ish in BGR
 
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
 
        tag = f"#{track_id} {label} | {lane}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, tag, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
 
    return frame