import cv2
import numpy as np

def _filter_lines(lines):
    """
    Separate raw Hough lines into left-lane, right-lane, and divider
    candidates by slope sign and position.
    Returns (left_pts, right_pts, divider_pts) — each is a list of (x1,y1,x2,y2).
    """
    left_pts, right_pts, divider_pts = [], [], []
 
    if lines is None:
        return left_pts, right_pts, divider_pts
 
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = x2 - x1
        if abs(dx) < 1e-5:          # near-vertical — skip
            continue
        slope = (y2 - y1) / dx
 
        # Ignore nearly-horizontal lines (road markings, shadows, etc.)
        if abs(slope) < 0.3:
            continue
 
        # Steep lines (|slope| > 1.5) are road-divider / barrier candidates
        if abs(slope) > 1.5:
            divider_pts.append((x1, y1, x2, y2))
        elif slope < 0:             # negative slope → left lane boundary
            left_pts.append((x1, y1, x2, y2))
        else:                       # positive slope → right lane boundary
            right_pts.append((x1, y1, x2, y2))
 
    return left_pts, right_pts, divider_pts
 
 
def _fit_line(pts, height):
    """
    Given a list of (x1,y1,x2,y2) segments, compute a single averaged line
    projected to full frame height.  Returns (x_bottom, x_top) or None.
    """
    if not pts:
        return None
 
    xs, ys = [], []
    for (x1, y1, x2, y2) in pts:
        xs += [x1, x2]
        ys += [y1, y2]
 
    # Weighted polyfit (weight by length so longer segments matter more)
    lengths = [np.sqrt((x2-x1)**2 + (y2-y1)**2) for (x1,y1,x2,y2) in pts]
    weights = np.repeat(lengths, 2)          # two points per segment
 
    try:
        coeffs = np.polyfit(ys, xs, 1, w=weights)
    except np.linalg.LinAlgError:
        return None
 
    poly = np.poly1d(coeffs)
    y_bottom = height
    y_top    = int(height * 0.4)
    x_bottom = int(poly(y_bottom))
    x_top    = int(poly(y_top))
    return (x_bottom, x_top, y_bottom, y_top)
 
 
def detect_lanes(frame):
    """
    Detect up to three lane boundaries: left edge, centre divider, right edge.
 
    Returns:
        annotated_frame  : frame with lane lines drawn
        lane_boundaries  : list of (x1,y1,x2,y2) tuples (bottom→top per line)
        n_lanes          : int — number of detected drivable lanes (0-3)
    """
    height, width = frame.shape[:2]
 
    # ── Pre-processing ────────────────────────────────────────────────────────
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
 
    # ── ROI — trapezoidal region from bottom to ~40 % height ─────────────────
    mask = np.zeros_like(edges)
    polygon = np.array([[
        (int(width * 0.05), height),
        (int(width * 0.95), height),
        (int(width * 0.65), int(height * 0.40)),
        (int(width * 0.35), int(height * 0.40)),
    ]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    roi = cv2.bitwise_and(edges, mask)
 
    # ── Hough transform ───────────────────────────────────────────────────────
    lines = cv2.HoughLinesP(
        roi, 1, np.pi / 180,
        threshold=80,
        minLineLength=80,
        maxLineGap=60
    )
 
    left_pts, right_pts, divider_pts = _filter_lines(lines)
 
    # ── Fit averaged lines ────────────────────────────────────────────────────
    left_fit    = _fit_line(left_pts,    height)
    right_fit   = _fit_line(right_pts,   height)
    divider_fit = _fit_line(divider_pts, height)
 
    lane_boundaries = []
 
    def draw_lane_line(fit, color, label):
        if fit is None:
            return
        x_bot, x_top, y_bot, y_top = fit
        # Clip to frame width
        x_bot = max(0, min(width - 1, x_bot))
        x_top = max(0, min(width - 1, x_top))
        cv2.line(frame, (x_bot, y_bot), (x_top, y_top), color, 3)
        cv2.putText(frame, label,
                    (x_top + 5, y_top + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        # Store as (x_bottom, y_bottom, x_top, y_top) for boundary logic
        lane_boundaries.append((x_bot, y_bot, x_top, y_top))
 
    draw_lane_line(left_fit,    (0, 200, 255), "Left")
    draw_lane_line(divider_fit, (0, 255, 0),   "Divider")
    draw_lane_line(right_fit,   (255, 100, 0), "Right")
 
    n_lanes = sum([
        left_fit    is not None,
        divider_fit is not None,
        right_fit   is not None,
    ])
    # At least divider detected → 2 lanes; left+right only → 1 lane region
    if n_lanes == 1 and divider_fit is None:
        n_lanes = 0   # single boundary without divider is ambiguous
 
    return frame, lane_boundaries, n_lanes