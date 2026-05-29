from ultralytics import YOLO
import numpy as np
 
# ── Model ─────────────────────────────────────────────────────────────────────
model = YOLO("yolov8n.pt")
 
# COCO class IDs that correspond to road vehicles
# 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = {2, 3, 5, 7}
 
# Minimum detection confidence — filters false positives
CONFIDENCE_THRESHOLD = 0.40
 
 
# ── Simple IoU-based tracker ──────────────────────────────────────────────────
class VehicleTracker:
    """
    Lightweight centroid / IoU tracker.
    Assigns a persistent ID to each vehicle across frames so the same
    vehicle is not double-counted per frame.
    """
 
    def __init__(self, iou_threshold: float = 0.30, max_missing: int = 10):
        self.iou_threshold = iou_threshold
        self.max_missing   = max_missing
        self.next_id       = 0
        # {id: {"box": (x1,y1,x2,y2), "missing": int, "cls": int}}
        self.tracks: dict  = {}
 
    # ------------------------------------------------------------------
    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1);  iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2);  iy2 = min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter + 1e-6)
 
    # ------------------------------------------------------------------
    def update(self, detections):
        """
        detections : list of (x1, y1, x2, y2, cls_id)
        Returns    : list of (x1, y1, x2, y2, track_id, cls_id)
        """
        if not detections:
            # Age out all tracks
            dead = [tid for tid, t in self.tracks.items()
                    if t["missing"] >= self.max_missing]
            for tid in dead:
                del self.tracks[tid]
            for t in self.tracks.values():
                t["missing"] += 1
            return []
 
        # Match detections to existing tracks by IoU
        track_ids   = list(self.tracks.keys())
        matched_det = set()
        matched_trk = set()
        results     = []
 
        for di, det in enumerate(detections):
            box = det[:4]
            best_iou, best_tid = 0.0, None
            for tid in track_ids:
                if tid in matched_trk:
                    continue
                iou = self._iou(box, self.tracks[tid]["box"])
                if iou > best_iou:
                    best_iou, best_tid = iou, tid
 
            if best_iou >= self.iou_threshold and best_tid is not None:
                self.tracks[best_tid]["box"]    = box
                self.tracks[best_tid]["missing"] = 0
                self.tracks[best_tid]["cls"]    = det[4]
                matched_det.add(di)
                matched_trk.add(best_tid)
                results.append((*box, best_tid, det[4]))
 
        # New detections → spawn new tracks
        for di, det in enumerate(detections):
            if di not in matched_det:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"box": det[:4], "missing": 0, "cls": det[4]}
                results.append((*det[:4], tid, det[4]))
 
        # Age unmatched tracks
        dead = []
        for tid in track_ids:
            if tid not in matched_trk:
                self.tracks[tid]["missing"] += 1
                if self.tracks[tid]["missing"] >= self.max_missing:
                    dead.append(tid)
        for tid in dead:
            del self.tracks[tid]
 
        return results
 
 
# ── Public API ────────────────────────────────────────────────────────────────
_tracker = VehicleTracker()
 
 
def detect_vehicles(frame):
    """
    Run YOLOv8 on `frame` and return tracked vehicle detections.
 
    Returns:
        list of (x1, y1, x2, y2, track_id, cls_id)
    """
    results = model(frame, verbose=False)[0]
    detections = []
 
    for box in results.boxes:
        cls  = int(box.cls[0])
        conf = float(box.conf[0])
        if cls not in VEHICLE_CLASSES or conf < CONFIDENCE_THRESHOLD:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        detections.append((x1, y1, x2, y2, cls))
 
    return _tracker.update(detections)
 
 
def reset_tracker():
    """Call this before processing a new video."""
    global _tracker
    _tracker = VehicleTracker()