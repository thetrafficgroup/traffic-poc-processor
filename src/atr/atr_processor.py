import cv2
import numpy as np
import json
import time
from shapely.geometry import Point, Polygon, LineString, box as shapely_box
from ultralytics import YOLO
from collections import OrderedDict, Counter, defaultdict, deque
from .atr_minute_tracker import ATRMinuteTracker
from .lane_direction import LaneDirection
from .sahi_helper import sliced_predict, derive_lane_region
import sys
import os
import torch
import gc

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.frame_utils import calculate_frame_ranges_from_seconds, validate_trim_periods, compute_img_size
from utils.ffmpeg_writer import FFmpegH264Writer
from utils.background_model import BackgroundProvider, model_wants_background
from utils.axle_count_classifier import format_display_label

# === Centroid Tracker ===
def _iou_matrix(track_bboxes, det_bboxes):
    """NxM IoU matrix between track bboxes (N) and detection bboxes (M).
    bbox format: (x1,y1,x2,y2)."""
    A = np.array(track_bboxes, dtype=np.float32)
    B = np.array(det_bboxes, dtype=np.float32)
    ix1 = np.maximum(A[:, None, 0], B[None, :, 0])
    iy1 = np.maximum(A[:, None, 1], B[None, :, 1])
    ix2 = np.minimum(A[:, None, 2], B[None, :, 2])
    iy2 = np.minimum(A[:, None, 3], B[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    area_b = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0)


class CentroidTracker:
    """Hungarian tracker with three matching modes:
    - 'centroid_dist': original — Euclidean centroid distance, fixed max_distance
    - 'scale_aware':   centroid distance, but max_dist scales with track bbox
                       diagonal (large vehicles allowed to move further)
    - 'iou':           IoU between track bbox and detection bbox; threshold IoU
                       to reject. Naturally scale-invariant.

    Falls back to centroid_dist when bboxes aren't provided.
    """
    def __init__(self, max_disappeared=15, max_distance=150,
                 match_mode='centroid_dist', iou_threshold=0.15,
                 scale_dist_factor=0.0):
        self.nextObjectID = 0
        self.objects = OrderedDict()      # oid -> centroid (cx, cy)
        self.bboxes = OrderedDict()       # oid -> bbox (x1,y1,x2,y2) | None
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.match_mode = match_mode
        self.iou_threshold = iou_threshold
        self.scale_dist_factor = scale_dist_factor

    def register(self, centroid, bbox=None):
        self.objects[self.nextObjectID] = centroid
        self.bboxes[self.nextObjectID] = bbox
        self.disappeared[self.nextObjectID] = 0
        self.nextObjectID += 1

    def deregister(self, objectID):
        del self.objects[objectID]
        self.bboxes.pop(objectID, None)
        del self.disappeared[objectID]

    def update(self, input_centroids, input_bboxes=None):
        if len(input_centroids) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.max_disappeared:
                    self.deregister(objectID)
            return self.objects

        if len(self.objects) == 0:
            for i, centroid in enumerate(input_centroids):
                bb = input_bboxes[i] if input_bboxes is not None else None
                self.register(centroid, bb)
            return self.objects

        from scipy.optimize import linear_sum_assignment
        objectIDs = list(self.objects.keys())
        objectCentroids = list(self.objects.values())
        objectBboxes = [self.bboxes.get(oid) for oid in objectIDs]

        n_tracks = len(objectIDs)
        n_dets = len(input_centroids)

        use_iou = (self.match_mode == 'iou'
                   and input_bboxes is not None
                   and all(bb is not None for bb in objectBboxes))

        used_rows, used_cols = set(), set()

        if use_iou:
            iou_mat = _iou_matrix(objectBboxes, input_bboxes)
            cost = 1.0 - iou_mat
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if iou_mat[r, c] < self.iou_threshold:
                    continue
                oid = objectIDs[r]
                self.objects[oid] = input_centroids[c]
                self.bboxes[oid] = input_bboxes[c]
                self.disappeared[oid] = 0
                used_rows.add(r); used_cols.add(c)
        else:
            D = np.linalg.norm(np.array(objectCentroids)[:, np.newaxis] - input_centroids, axis=2)
            # Stale-centroid penalty: a track that hasn't been matched for N
            # frames competes for new detections with the cost (distance + N*P).
            # Without this, a track that lost its detection 10 frames ago and
            # whose stale centroid is coincidentally close to a new detection
            # can win the Hungarian assignment over a freshly-matched
            # neighboring track (e.g. multi_3 fr 488: stale oid 181 vs fresh
            # oid 186 — the 2-px tiebreaker made 181 hijack the detection,
            # leaving 186 to die and 181 to count the same vehicle a second
            # time as it crossed the finish line).
            disappeared_arr = np.array(
                [self.disappeared.get(oid, 0) for oid in objectIDs],
                dtype=np.float32,
            )
            D = D + disappeared_arr[:, np.newaxis] * 5.0
            row_ind, col_ind = linear_sum_assignment(D)
            for r, c in zip(row_ind, col_ind):
                # Per-row max_dist: optionally scaled by track bbox diagonal
                thresh = self.max_distance
                if (self.scale_dist_factor > 0
                        and objectBboxes[r] is not None):
                    bb = objectBboxes[r]
                    diag = ((bb[2]-bb[0])**2 + (bb[3]-bb[1])**2) ** 0.5
                    thresh = max(self.max_distance, diag * self.scale_dist_factor)
                if D[r, c] > thresh:
                    continue
                oid = objectIDs[r]
                self.objects[oid] = input_centroids[c]
                if input_bboxes is not None:
                    self.bboxes[oid] = input_bboxes[c]
                self.disappeared[oid] = 0
                used_rows.add(r); used_cols.add(c)

        unused_rows = set(range(n_tracks)).difference(used_rows)
        unused_cols = set(range(n_dets)).difference(used_cols)

        for row in unused_rows:
            oid = objectIDs[row]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                self.deregister(oid)

        for col in unused_cols:
            bb = input_bboxes[col] if input_bboxes is not None else None
            self.register(input_centroids[col], bb)

        return self.objects

def get_centroid(box):
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int((y1 + y2) / 2)

_ZENITH_VP = None  # set per-call by _set_zenith_vp_from_lines_data() before processing


def _set_zenith_vp_from_lines_data(lines_data):
    """Read zenith_vp from the per-video lines_data dict (the same payload
    that carries lane polygons + finish_line). Shape: {"zenith_vp": {"x": .., "y": ..}}.

    Absent or malformed → correction disabled (legacy bbox-bottom-center anchor)."""
    global _ZENITH_VP
    _ZENITH_VP = None
    if not isinstance(lines_data, dict):
        return
    vp = lines_data.get("zenith_vp")
    if isinstance(vp, dict) and "x" in vp and "y" in vp:
        try:
            _ZENITH_VP = (float(vp["x"]), float(vp["y"]))
            print(f"📐 zenith VP correction ENABLED at vp=({_ZENITH_VP[0]:.1f}, {_ZENITH_VP[1]:.1f})")
        except Exception:
            _ZENITH_VP = None


def _wheels_anchor_zenith(box, vp):
    """Corrected wheel anchor via the line from zenith VP through bbox-top-center,
    extended to bbox-bottom y. Falls back to naive bbox-bottom-center if degenerate
    (top-y == vp-y, i.e. bbox at the zenith horizon)."""
    x1, y1, x2, y2 = box
    top_cx, top_cy = (x1 + x2) / 2.0, y1
    vp_x, vp_y = vp
    dy = top_cy - vp_y
    if abs(dy) < 1e-6:
        return int(top_cx), int(y2)
    t = (y2 - vp_y) / dy
    return int(vp_x + (top_cx - vp_x) * t), int(y2)


_ANCHOR_KS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)


class _AnchorCalibrator:
    """ATR_ANCHOR_AUTO=1: lane anchor raised k bbox-heights above the bottom edge. On side views the
    bottom-centre lands in the nearer lane. k is picked per video without ground truth: the grid value whose
    anchors sit deepest inside their lanes (distance to the lane edge as a share of the lane's half-width, 0
    outside every lane), re-picked as more boxes arrive."""
    FIRST, EVERY, KEEP = 1500, 3000, 6000
    GUARD_N, GUARD_REL, GUARD_ABS = 5, 0.10, 0.005

    def __init__(self):
        self.on = False
        self.lane_only = False
        self.sink = None

    def register(self, lane_polygons):
        """Per video, with the unbuffered lane polygons; resets state and reads the env switch."""
        self.on = os.environ.get("ATR_ANCHOR_AUTO", "1") == "1"
        # Lane lookup only: the finish-line test, position dedup and track velocity keep the box bottom.
        self.lane_only = self.on and os.environ.get("ATR_ANCHOR_LANE_ONLY", "1") == "1"
        # Raise the anchor only on a clear, lasting signal: the mean scores of the last GUARD_N calibrations must beat
        # the box bottom by GUARD_REL of its score. Without it, cameras with no real side-view lean (MD 43 Test 6)
        # flicker between k values on noise and move vehicles across lanes.
        self.guard = self.on and os.environ.get("ATR_ANCHOR_GUARD", "1") == "1"
        self.history = deque(maxlen=self.GUARD_N)
        self.k = 0.0
        self.seen = 0
        self.boxes = deque(maxlen=self.KEEP)
        self.lanes = [(poly, poly.area / (poly.length / 2) / 2) for _, poly in lane_polygons if poly.length]
        self.sink = None

    def _centring(self, k):
        total = 0.0
        for x1, y1, x2, y2 in self.boxes:
            pt = Point((x1 + x2) / 2, y2 - k * (y2 - y1))
            for poly, half_w in self.lanes:
                if poly.covers(pt):
                    total += min(1.0, poly.exterior.distance(pt) / half_w)
                    break
        return total / max(1, len(self.boxes))

    def _calibrate(self):
        scores = {k: self._centring(k) for k in _ANCHOR_KS}
        self.k = max(_ANCHOR_KS, key=scores.get)
        if self.guard:
            self.history.append(scores)
            mean = {k: sum(h[k] for h in self.history) / len(self.history) for k in _ANCHOR_KS}
            best = max(_ANCHOR_KS, key=mean.get)
            self.k = best if mean[best] - mean[0.0] >= max(self.GUARD_ABS, self.GUARD_REL * mean[0.0]) else 0.0
        if self.sink:
            self.sink(k=self.k, n_boxes=self.seen, scores={f"{k:.2f}": round(v, 4) for k, v in scores.items()})

    def anchor(self, box):
        x1, y1, x2, y2 = (float(v) for v in box)
        self.boxes.append((x1, y1, x2, y2))
        self.seen += 1
        if self.seen >= self.FIRST and (self.seen - self.FIRST) % self.EVERY == 0:
            self._calibrate()
        if self.lane_only:
            return int((x1 + x2) / 2), int(y2)
        return self.lane_point(box)

    def lane_point(self, box):
        x1, y1, x2, y2 = (float(v) for v in box)
        return int((x1 + x2) / 2), int(y2 - self.k * (y2 - y1))


_ANCHOR = _AnchorCalibrator()


def get_wheels_position(box):
    """Get the wheel-anchor point of the bounding box.

    When zenith_vp was provided in lines_data, applies the zenith-VP
    geometric correction that isolates the world-vertical axis of the
    vehicle (so tall vehicles don't get assigned to an outboard lane
    due to the perspective lean of the bbox top corners). Otherwise
    falls back to bbox bottom-center.

    See zenith_vp_demo.html for the geometric intuition."""
    if _ZENITH_VP is not None:
        return _wheels_anchor_zenith(box, _ZENITH_VP)
    if _ANCHOR.on:
        return _ANCHOR.anchor(box)
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int(y2)


def get_wheels_position_naive(box):
    """Always-naive bbox bottom-center. Used by debug overlay for A/B visuals."""
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int(y2)

def find_vehicle_lane(cx, cy, wx, wy, lane_polygons_buffered, bbox=None):
    """
    Find vehicle lane using wheels-priority approach.
    Falls back to centroid, then bottom-band intersection for large bboxes.
    """
    # Priority 1: wheels position
    if wx is not None and wy is not None:
        wheels_point = Point(wx, wy)
        for lane_id, poly in lane_polygons_buffered:
            if poly.covers(wheels_point):
                return lane_id

    # Priority 2: centroid
    centroid_point = Point(cx, cy)
    for lane_id, poly in lane_polygons_buffered:
        if poly.covers(centroid_point):
            return lane_id

    if bbox is not None:
        x1, y1, x2, y2 = bbox

        # Priority 3: bottom-band intersection (bottom 25% of bbox)
        band_top = y2 - (y2 - y1) * 0.25
        bottom_band = shapely_box(x1, band_top, x2, y2)
        best_lane, best_area = None, 0
        for lane_id, poly in lane_polygons_buffered:
            if poly.intersects(bottom_band):
                area = poly.intersection(bottom_band).area
                if area > best_area:
                    best_area = area
                    best_lane = lane_id
        if best_lane is not None:
            return best_lane

        # Priority 4: full bbox intersection (largest overlap wins)
        full_bbox = shapely_box(x1, y1, x2, y2)
        best_lane, best_area = None, 0
        for lane_id, poly in lane_polygons_buffered:
            if poly.intersects(full_bbox):
                area = poly.intersection(full_bbox).area
                if area > best_area:
                    best_area = area
                    best_lane = lane_id
        return best_lane

    return None

def dict_points_to_tuples(points):
    """Convert points from dict format to tuples, ensuring they are integers for OpenCV"""
    result = []
    for pt in points:
        if isinstance(pt, dict):
            x = int(round(pt["x"]))  # Convert float to int and round
            y = int(round(pt["y"]))
            result.append((x, y))
        else:
            x = int(round(pt[0])) if isinstance(pt[0], float) else pt[0]
            y = int(round(pt[1])) if isinstance(pt[1], float) else pt[1]
            result.append((x, y))
    return result


def point_side_of_line(p, a, b):
    """
    Determine which side of line ab point p is on.
    Returns >0 if p is left of ab, <0 if right, 0 if on line
    """
    # Ensure all coordinates are numeric (handle potential float/int mix)
    return (float(b[0]) - float(a[0])) * (float(p[1]) - float(a[1])) - (float(b[1]) - float(a[1])) * (float(p[0]) - float(a[0]))


def _match_track_to_detection(tracker_centroid, detections_map):
    """Pick the geometrically nearest detection within ±20 px (axis-aligned box)
    of the tracker centroid. Returns (detection_data, det_index, distance_px) or
    (None, None, None) when no detection is within the box.

    Replaces the legacy first-hit lookup (which iterated detections_map in
    confidence-descending insertion order and was systematically biased toward
    the highest-confidence detection — the engine of the H9 stale-centroid
    hijack and a cross-binding hazard for two tracks with nearby centroids).
    """
    cx, cy = tracker_centroid
    best = best_idx = best_d2 = None
    for det_idx, ((det_cx, det_cy), detection_data) in enumerate(detections_map.items()):
        if abs(det_cx - cx) >= 20 or abs(det_cy - cy) >= 20:
            continue
        d2 = (det_cx - cx) ** 2 + (det_cy - cy) ** 2
        if best_d2 is None or d2 < best_d2:
            best, best_idx, best_d2 = detection_data, det_idx, d2
    return best, best_idx, (best_d2 ** 0.5 if best_d2 is not None else None)


_CLASS_VOTE_HYSTERESIS = 3


def _update_track_class(objectID, raw_class, conf, class_counts_by_id,
                       class_score_by_id, challenger_run_by_id,
                       articulated_subtype_by_id, hysteresis=_CLASS_VOTE_HYSTERESIS):
    """Cumulative-confidence vote per track with N-frame run-length hysteresis;
    routes raw articulated/multi labels through the cached truck-subtype."""
    canonical = (articulated_subtype_by_id.get(objectID, raw_class)
                 if raw_class in ("articulated_truck", "multi_articulated_truck")
                 else raw_class)
    scores = class_score_by_id.setdefault(objectID, defaultdict(float))
    scores[canonical] += float(conf)
    argmax_class = max(scores, key=scores.get)

    if objectID not in class_counts_by_id:
        class_counts_by_id[objectID] = argmax_class
        challenger_run_by_id[objectID] = (argmax_class, 1)
        return argmax_class

    current = class_counts_by_id[objectID]
    if argmax_class == current:
        challenger_run_by_id[objectID] = (current, 1)
        return current

    challenger, count = challenger_run_by_id.get(objectID, (None, 0))
    count = count + 1 if challenger == argmax_class else 1
    if count >= hysteresis:
        class_counts_by_id[objectID] = argmax_class
        challenger_run_by_id[objectID] = (argmax_class, 1)
        return argmax_class
    challenger_run_by_id[objectID] = (argmax_class, count)
    return current


def _get_display_axle_count(objectID, axle_history_by_id, min_samples=3):
    """Mode of recent axle reads once we have ``min_samples``+; else None."""
    history = axle_history_by_id.get(objectID)
    if not history or len(history) < min_samples:
        return None
    return Counter(history).most_common(1)[0][0]


def find_vehicle_lane_with_source(cx, cy, wx, wy, lane_polygons_buffered, bbox=None):
    """Same priority order as find_vehicle_lane, but returns (lane_id, source).

    source ∈ {'wheels','centroid','bottom_band','full_bbox', None}. Sticky-lane is
    applied by the caller (it lives outside this function), so 'sticky' is never
    returned here.
    """
    if _ANCHOR.lane_only and bbox is not None and wx is not None:
        wx, wy = _ANCHOR.lane_point(bbox)
    if wx is not None and wy is not None:
        wheels_point = Point(wx, wy)
        for lane_id, poly in lane_polygons_buffered:
            if poly.covers(wheels_point):
                return lane_id, 'wheels'

    centroid_point = Point(cx, cy)
    for lane_id, poly in lane_polygons_buffered:
        if poly.covers(centroid_point):
            return lane_id, 'centroid'

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        band_top = y2 - (y2 - y1) * 0.25
        bottom_band = shapely_box(x1, band_top, x2, y2)
        best_lane, best_area = None, 0
        for lane_id, poly in lane_polygons_buffered:
            if poly.intersects(bottom_band):
                area = poly.intersection(bottom_band).area
                if area > best_area:
                    best_area = area
                    best_lane = lane_id
        if best_lane is not None:
            return best_lane, 'bottom_band'

        full_bbox = shapely_box(x1, y1, x2, y2)
        best_lane, best_area = None, 0
        for lane_id, poly in lane_polygons_buffered:
            if poly.intersects(full_bbox):
                area = poly.intersection(full_bbox).area
                if area > best_area:
                    best_area = area
                    best_lane = lane_id
        if best_lane is not None:
            return best_lane, 'full_bbox'

    return None, None


def _atr_json_default(obj):
    """JSON serializer for numpy/shapely types that crop up in our payloads."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, set):
        return list(obj)
    raise TypeError(f"Type {type(obj).__name__} not JSON serializable")


# Dedup layer 3 (re-birth). Layers 1-2 compare a new crossing against where a counted vehicle WAS
# at count time. When the counted track dies and the same vehicle is re-acquired as a new track a
# few frames later, it has already moved off that position and was counted again: 11 of 34 extra
# counts on MD43 12:00, and most double-counted vans/trucks (round 5, 2026-11-04). This layer
# compares against where the counted vehicle is NOW.
REBIRTH_DEDUP_ENABLED = os.environ.get("ATR_REBIRTH_DEDUP", "1") == "1"
REBIRTH_WINDOW_S = 1.5        # larger vehicles re-count up to ~1.5 s after the real count
REBIRTH_OVERLAP_THRESH = 0.5  # of the smaller box
# Unlit roads measure road luma 3-12, streetlit 28-46, day >= 50. On unlit footage the detector
# misses most vehicles and this layer only removed real ones (-62% -> -64%), so it is off there.
REBIRTH_MIN_ROAD_LUMA = 20
# Native imgsz and the late area-weighted class are day-only: on dark road (dawn 1011, MD43 unlit)
# native size lost 7-24% of vehicles, and at streetlit night (MASS 21:00, 22:15) the area vote
# turned headlight-swollen boxes into single-unit trucks (round 2, 2026-11-17).
DAY_MIN_ROAD_LUMA = 50
# Whole-frame brightness for the big-still gate: a shaded road reads 38-46 on a sunny morning (Broening Test8
# 07:30) while the frame reads ~107; IR night (US 301) and unlit or streetlit night read 13-33.
FRAME_BRIGHT_MIN_LUMA = 60
# A long truck crawling or stopped on the finish line gets new track ids as the detector switches
# between cab, container and whole-rig boxes; each new id is born on the line and counts again.
# A track born on the line whose box sits inside a counted track still matched at or after that
# crossing is the same vehicle. No time hold past the last match: any hold merged distinct vehicles
# on free-flowing cameras. 0.85 sits between fragments (>= 0.87) and distinct vehicles (<= 0.72).
SAME_VEHICLE_MERGE_ENABLED = os.environ.get("ATR_SAME_VEHICLE_MERGE", "1") == "1"
SAME_VEHICLE_OVERLAP_THRESH = 0.85  # of the smaller box
# Count gates (round 2026-12-10, rear_training/r1120_train/algo_1210): a line touch is held back, and
# counts on a later frame only if the gate clears while the box still touches the line.
# - Static repeat: a box that never moved, on the spot where 3+ other never-moving tracks touched the line
#   in the last minute, is a phantom (Broening Test7: one empty-road box counted 58 times in 7 min).
# - Frame edge: a box cut by the frame border has no reliable bottom-centre (near-camera trucks, corner phantoms).
# - Big still box: low sun on foliage draws truck-sized boxes that are born on the line, never move, and shift
#   place too often for the static-repeat gate (Broening Test8 07:30: 139 counts for 48 vehicles). A real truck
#   that stops on the line counts once it moves. Only for tracks born on the line, not from the frame border,
#   in a bright frame: holding trucks that arrive from upstream counted them twice later (Broening 1039), and
#   in the dark or on IR the detector finds real trucks late and mid-frame (I-695 dawn, US 301) (round 2026-12-21).
# - Direction: each lane learns its travel direction from its tracks (lane_direction.py); a track whose last
#   second of motion runs against it is oncoming traffic or a track that switched vehicles (I-695 night: far-roadway
#   headlights, +64% -> +2%). The last second, not the whole track, so a switched track is judged on the
#   vehicle now at the line.
STATIC_REPEAT_MIN = int(os.environ.get("ATR_STATIC_REPEAT", "3"))  # 0 = off
STATIC_SPAN_PX = 40
STATIC_WINDOW_S = 60
STATIC_IOU = 0.6
EDGE_DEFER_ENABLED = os.environ.get("ATR_EDGE_DEFER", "1") == "1"
EDGE_MARGIN_PX = 2
DIRECTION_CHECK_ENABLED = os.environ.get("ATR_DIRECTION_CHECK", "1") == "1"
DIRECTION_WINDOW_S = 1.0
DIRECTION_MIN_MOVE_H = 0.5   # box heights of motion before a direction is judged or learned
BIG_STILL_SPAN_H = float(os.environ.get("ATR_BIG_STILL_SPAN", "1.0"))  # box heights of motion before it may count; 0 = off
BIG_STILL_MIN_AREA = 0.10     # of the frame
BIG_STILL_EXEMPT_EDGE = os.environ.get("ATR_BIG_STILL_EXEMPT_EDGE", "1") == "1"
BIG_STILL_LIT_ONLY = os.environ.get("ATR_BIG_STILL_LIT_ONLY", "1") == "1"
BIG_STILL_BORN_ON_LINE = os.environ.get("ATR_BIG_STILL_BORN_ON_LINE", "1") == "1"
BIG_STILL_ALONG_LANE = os.environ.get("ATR_BIG_STILL_MODE", "span") == "lane"  # net travel along the lane instead of max span
# Born hold: a track first seen on the line waits until it moves. A vehicle stopped on the line (queue) is
# re-detected under a new id every few seconds, and each new id used to count.
# Line anchor (per video, lines_data["line_anchor"]): a box that reaches the line only with its far edge waits until
# its bottom-centre comes near it. Off by default: it costs US 301, MD 43 and MASS, where boxes cross the line high.
# Occlusion recovery is off: no scored footage has hidden-at-the-line vehicles.
BORN_HOLD = os.environ.get("ATR_BORN_HOLD", "1") == "1"
BORN_HOLD_SPAN_H = float(os.environ.get("ATR_BORN_HOLD_SPAN", "0.5"))
# Speed instead of distance: MASS re-detects moving cars on the line for 2-5 frames at 10 fps (>= 0.4 box heights/s);
# a stopped vehicle re-detected on the line drifts < 0.4 box heights/s.
BORN_HOLD_SPEED_H = float(os.environ.get("ATR_BORN_HOLD_SPEED", "0.5"))
BORN_HOLD_MIN_SPAN_H = 0.15
LINE_ANCHOR_F = float(os.environ.get("ATR_LINE_ANCHOR", "0"))
OCCL_RECOVER = os.environ.get("ATR_OCCL_RECOVER", "0") == "1"
OCCL_MIN_AREA = 0.02         # of the frame: a car on the line is ~1%, the trucks that hid vehicles 3-25%
OCCL_COVER = 0.5             # share of the lane's line segment the box must cover
OCCL_HOLD_S = 2.0            # a vehicle hidden at the line shows up past it within ~2 s of the cover
OCCL_GUARD_S = 3.0           # a counted vehicle seen this recently near the birth box is the same vehicle
OCCL_MIN_VOTES = 5           # counted tracks per lane before its upstream side is trusted


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def _clipped_by_frame(bbox, frame_shape):
    m = EDGE_MARGIN_PX
    return bbox[0] <= m or bbox[1] <= m or bbox[2] >= frame_shape[1] - m or bbox[3] >= frame_shape[0] - m


def _track_velocity(positions):
    if not positions or len(positions) < 2:
        return (0.0, 0.0)
    k = min(len(positions), 5)
    (x0, y0), (x1, y1) = positions[-k], positions[-1]
    return ((x1 - x0) / (k - 1), (y1 - y0) / (k - 1))


def _rebirth_dominated(bbox, lane_id, frame_count, fps, recent_tracks, tracker, object_id):
    if bbox is None:
        return False
    cur = shapely_box(*bbox)
    for oid, lane, counted_bbox, (vx, vy), counted_at in recent_tracks:
        dt = frame_count - counted_at
        if oid == object_id or counted_bbox is None or lane != lane_id or dt > REBIRTH_WINDOW_S * fps:
            continue
        # Project from the track's last matched box (a few frames old) while the tracker still holds
        # it; extrapolating the count-time box over ~15 frames overshoots under perspective.
        last = tracker.bboxes.get(oid)
        k = tracker.disappeared.get(oid, 0) if last is not None else dt
        base = last if last is not None else counted_bbox
        ref = shapely_box(base[0] + vx * k, base[1] + vy * k, base[2] + vx * k, base[3] + vy * k)
        m = min(cur.area, ref.area)
        if m > 0 and cur.intersection(ref).area / m > REBIRTH_OVERLAP_THRESH:
            return True
    return False


class _RoadLuma:
    """Median road brightness inside the lane polygons over the last 30 s, sampled once a second."""

    def __init__(self, lane_polygons, fps):
        self.polys = [np.array(poly.exterior.coords, dtype=np.int32) for _, poly in lane_polygons]
        self.every = max(1, int(round(fps or 1)))
        self.samples = deque(maxlen=30)
        self.frame_samples = deque(maxlen=30)
        self.mask = None
        self.lit = True
        self.day = True
        self.frame_bright = True

    def update(self, frame, frame_count):
        if self.samples and frame_count % self.every:
            return
        if self.mask is None:
            self.mask = np.zeros(frame.shape[:2], np.uint8)
            cv2.fillPoly(self.mask, self.polys, 255)
        if not self.mask.any():
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.samples.append(cv2.mean(gray, mask=self.mask)[0])
        self.frame_samples.append(cv2.mean(gray)[0])
        self.frame_bright = float(np.median(self.frame_samples)) >= FRAME_BRIGHT_MIN_LUMA
        med = float(np.median(self.samples))
        self.lit = med >= REBIRTH_MIN_ROAD_LUMA
        self.day = med >= DAY_MIN_ROAD_LUMA


class _ATRDebugEmitter:
    """Structured JSONL emitter for overcount diagnosis.

    Off by default. Enable with ATR_COUNT_DEBUG=1. Output is one JSON object per
    line, prefixed with [ATR_COUNT_DEBUG], printed to stdout (which log_capture.py
    tees to S3 — so no new artifact plumbing is needed).

    The five event families (see overcount.md §9):
      D0 run_config       — once at startup
      D1 frame_detections — diagnostic frames only
      D2 track_match      — per track, diagnostic frames only
      D3 count_decision   — every count-eligible decision (always)
      D4 debug_summary    — once at the end of the run
    """

    LOG_PREFIX = "[ATR_COUNT_DEBUG]"

    def __init__(self, video_uuid, fps, finish_linestring):
        self.enabled = os.environ.get("ATR_COUNT_DEBUG", "0") == "1"
        self.video_uuid = video_uuid
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.finish_linestring = finish_linestring
        try:
            self.band_px = float(os.environ.get("ATR_DEBUG_BAND_PX", "250"))
        except (TypeError, ValueError):
            self.band_px = 250.0

        # D4 aggregates
        self.accepted_counts = 0
        self.accepted_by_lane = defaultdict(int)
        self.accepted_by_class = defaultdict(int)
        self.suppressed_by_layer = defaultdict(int)
        self.cross_reason_counts = defaultdict(int)
        self.counts_from_disappeared_tracks = 0
        self.counts_with_bbox_none = 0
        self.max_simultaneous_tracks_near_finish_line = 0
        self.frames_with_multiple_finish_line_detections = 0
        self.object_ids_counted = []  # list of dicts

    def _ts(self, frame_count):
        return round(frame_count / self.fps, 3) if self.fps else None

    def _emit(self, payload):
        if not self.enabled:
            return
        try:
            print(f"{self.LOG_PREFIX} {json.dumps(payload, default=_atr_json_default)}")
        except Exception as e:  # pragma: no cover — diagnostic logging must not break processing
            print(f"{self.LOG_PREFIX} {{\"event\":\"emit_failed\",\"error\":\"{e!r}\"}}")

    # ---------------- D0 ----------------
    def emit_run_config(self, **fields):
        if not self.enabled:
            return
        payload = {"event": "run_config", "video_uuid": self.video_uuid}
        payload.update(fields)
        self._emit(payload)

    def emit_anchor_calibration(self, **fields):
        self._emit({"event": "anchor_calibration", **fields})

    # ---------------- diagnostic-frame trigger ----------------
    def is_diagnostic_frame(self, detections_map, objects_dict):
        """True if any detection bbox intersects the finish line OR any tracked
        centroid is within band_px of it. The 'count decision occurs' trigger is
        implicitly covered: counting requires proximity to the finish line.
        """
        if not self.enabled or self.finish_linestring is None:
            return False
        for (_cx, _cy), data in detections_map.items():
            x1, y1, x2, y2 = data[:4]
            if shapely_box(x1, y1, x2, y2).intersects(self.finish_linestring):
                return True
        for centroid in objects_dict.values():
            cx, cy = centroid
            if Point(float(cx), float(cy)).distance(self.finish_linestring) <= self.band_px:
                return True
        return False

    # ---------------- D1 ----------------
    def emit_frame_detections(self, frame_count, detections_map, lane_polygons_buffered, tracker, objects_dict):
        if not self.enabled:
            return
        # tally derived counters that depend on per-frame state
        finish_line_dets = []
        if self.finish_linestring is not None:
            for (_cx, _cy), data in detections_map.items():
                x1, y1, x2, y2 = data[:4]
                if shapely_box(x1, y1, x2, y2).intersects(self.finish_linestring):
                    finish_line_dets.append(data)
        if len(finish_line_dets) >= 2:
            self.frames_with_multiple_finish_line_detections += 1

        tracks_near_line = 0
        if self.finish_linestring is not None:
            for centroid in objects_dict.values():
                cx, cy = centroid
                if Point(float(cx), float(cy)).distance(self.finish_linestring) <= self.band_px:
                    tracks_near_line += 1
        if tracks_near_line > self.max_simultaneous_tracks_near_finish_line:
            self.max_simultaneous_tracks_near_finish_line = tracks_near_line

        det_payloads = []
        for idx, ((det_cx, det_cy), data) in enumerate(detections_map.items()):
            x1, y1, x2, y2 = data[:4]
            class_name = data[4] if len(data) > 4 else None
            wx = data[5] if len(data) > 6 else None
            wy = data[6] if len(data) > 6 else None
            bbox_tuple = (float(x1), float(y1), float(x2), float(y2))
            intersects_line = (
                self.finish_linestring is not None
                and shapely_box(x1, y1, x2, y2).intersects(self.finish_linestring)
            )

            # All four lane fallbacks, independently — so we can see which path
            # would have selected a different lane (H7 split diagnosis).
            lane_by_wheels = None
            if wx is not None and wy is not None:
                wp = Point(wx, wy)
                for lid, poly in lane_polygons_buffered:
                    if poly.covers(wp):
                        lane_by_wheels = lid
                        break
            lane_by_centroid = None
            cp = Point(float(det_cx), float(det_cy))
            for lid, poly in lane_polygons_buffered:
                if poly.covers(cp):
                    lane_by_centroid = lid
                    break
            lane_by_bottom_band = None
            band_top = y2 - (y2 - y1) * 0.25
            bb_poly = shapely_box(x1, band_top, x2, y2)
            best_lane, best_area = None, 0
            for lid, poly in lane_polygons_buffered:
                if poly.intersects(bb_poly):
                    area = poly.intersection(bb_poly).area
                    if area > best_area:
                        best_area = area
                        best_lane = lid
            lane_by_bottom_band = best_lane
            lane_by_full_bbox = None
            full_poly = shapely_box(x1, y1, x2, y2)
            best_lane, best_area = None, 0
            for lid, poly in lane_polygons_buffered:
                if poly.intersects(full_poly):
                    area = poly.intersection(full_poly).area
                    if area > best_area:
                        best_area = area
                        best_lane = lid
            lane_by_full_bbox = best_lane

            det_payloads.append({
                "det_index": idx,
                "class_name": class_name,
                "bbox": bbox_tuple,
                "centroid": [int(det_cx), int(det_cy)],
                "wheels": [int(wx), int(wy)] if wx is not None and wy is not None else None,
                "bbox_intersects_finish_line": bool(intersects_line),
                "lane_by_wheels": lane_by_wheels,
                "lane_by_centroid": lane_by_centroid,
                "lane_by_bottom_band": lane_by_bottom_band,
                "lane_by_full_bbox": lane_by_full_bbox,
            })

        # Tracker state snapshot — closes the gap between matching-loop binding
        # and what tracker.update() actually decided this frame.
        tracker_state = {
            "active_ids": list(objects_dict.keys()),
            "disappeared_counts": {oid: int(tracker.disappeared.get(oid, 0))
                                    for oid in objects_dict.keys()},
            "next_object_id": int(tracker.nextObjectID),
            "tracks_within_band": tracks_near_line,
        }

        self._emit({
            "event": "frame_detections",
            "video_uuid": self.video_uuid,
            "frame": int(frame_count),
            "timestamp_seconds": self._ts(frame_count),
            "detection_count": len(detections_map),
            "detections": det_payloads,
            "tracker_state": tracker_state,
        })

    # ---------------- D2 ----------------
    def emit_track_match(self, frame_count, object_id, tracker_centroid, disappeared_count,
                         matched_detection_index, match_distance_px, matched_bbox,
                         matched_class, matched_wheels, cached_class, lane_id,
                         lane_source, previous_positions_tail, was_skipped_for_disappeared):
        if not self.enabled:
            return
        self._emit({
            "event": "track_match",
            "video_uuid": self.video_uuid,
            "frame": int(frame_count),
            "timestamp_seconds": self._ts(frame_count),
            "object_id": int(object_id),
            "tracker_centroid": [int(tracker_centroid[0]), int(tracker_centroid[1])],
            "disappeared_count": int(disappeared_count),
            "was_skipped_for_disappeared": bool(was_skipped_for_disappeared),
            "matched_detection_index": matched_detection_index,
            "match_distance_px": (
                round(float(match_distance_px), 2) if match_distance_px is not None else None
            ),
            "match_mode": "first_within_20",
            "match_failed_no_detection_within_20": matched_detection_index is None,
            "matched_bbox": (
                [float(matched_bbox[0]), float(matched_bbox[1]),
                 float(matched_bbox[2]), float(matched_bbox[3])]
                if matched_bbox is not None else None
            ),
            "matched_class": matched_class,
            "matched_wheels": (
                [int(matched_wheels[0]), int(matched_wheels[1])]
                if matched_wheels is not None and matched_wheels[0] is not None else None
            ),
            "cached_class": cached_class,
            "lane_id": lane_id,
            "lane_source": lane_source,
            "previous_positions_tail": [
                [int(p[0]), int(p[1])] for p in (previous_positions_tail or [])[-3:]
            ],
        })

    # ---------------- D3 helpers ----------------
    def compute_nearest_recent_bbox(self, current_bbox, recently_counted_bboxes, frame_count, fps):
        """Return the best dedup candidate (lowest age and highest overlap) for
        diagnosis even when it doesn't dominate."""
        if not self.enabled or current_bbox is None:
            return None
        cur_poly = shapely_box(current_bbox[0], current_bbox[1], current_bbox[2], current_bbox[3])
        cur_area = cur_poly.area
        best = None
        for stored_bbox, counted_at, *rest in recently_counted_bboxes:
            age = frame_count - counted_at
            stored_poly = shapely_box(*stored_bbox)
            if not cur_poly.intersects(stored_poly):
                continue
            inter = cur_poly.intersection(stored_poly).area
            min_area = min(cur_area, stored_poly.area)
            ratio = (inter / min_area) if min_area > 0 else 0.0
            union = cur_area + stored_poly.area - inter
            iou = (inter / union) if union > 0 else 0.0
            if best is None or ratio > best["overlap_min_area_ratio"]:
                best = {
                    "frame_age": int(age),
                    "overlap_min_area_ratio": round(float(ratio), 3),
                    "iou": round(float(iou), 3),
                }
        return best

    def compute_nearest_recent_position(self, lane_id, cx, cy, recently_counted_positions,
                                        frame_count, dist_threshold):
        if not self.enabled:
            return None
        best = None
        for prev_lane, prev_cx, prev_cy, counted_at in recently_counted_positions:
            if prev_lane != lane_id:
                continue
            d = ((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2) ** 0.5
            entry = {
                "frame_age": int(frame_count - counted_at),
                "distance_px": round(float(d), 2),
                "threshold_px": round(float(dist_threshold), 2),
            }
            if best is None or d < best["distance_px"]:
                best = entry
        return best

    # ---------------- D3 ----------------
    def emit_count_decision(self, frame_count, object_id, lane_id, class_name, final_class_name,
                            bbox, centroid, wheels, crossing_point, history_len,
                            already_counted, crossed, cross_reason, dedup_dominated,
                            dedup_layer, accepted_count, lane_count_after, total_count_after,
                            disappeared_count, nearest_recent_bbox, nearest_recent_position):
        if not self.enabled:
            return
        # Maintain D4 counters.
        if accepted_count:
            self.accepted_counts += 1
            self.accepted_by_lane[lane_id] += 1
            self.accepted_by_class[final_class_name or class_name or "unknown"] += 1
            if cross_reason:
                self.cross_reason_counts[cross_reason] += 1
            if disappeared_count and disappeared_count > 0:
                self.counts_from_disappeared_tracks += 1
            if bbox is None:
                self.counts_with_bbox_none += 1
            self.object_ids_counted.append({
                "object_id": int(object_id),
                "frame": int(frame_count),
                "timestamp_seconds": self._ts(frame_count),
                "lane_id": lane_id,
                "class_name": final_class_name or class_name,
                "bbox": [float(b) for b in bbox] if bbox is not None else None,
                "disappeared_count": int(disappeared_count or 0),
            })
        elif dedup_dominated and dedup_layer:
            self.suppressed_by_layer[dedup_layer] += 1

        self._emit({
            "event": "count_decision",
            "video_uuid": self.video_uuid,
            "frame": int(frame_count),
            "timestamp_seconds": self._ts(frame_count),
            "object_id": int(object_id),
            "lane_id": lane_id,
            "class_name": class_name,
            "final_class_name": final_class_name,
            "bbox": [float(b) for b in bbox] if bbox is not None else None,
            "centroid": [int(centroid[0]), int(centroid[1])] if centroid is not None else None,
            "wheels": (
                [int(wheels[0]), int(wheels[1])]
                if wheels is not None and wheels[0] is not None else None
            ),
            "crossing_point": (
                [int(crossing_point[0]), int(crossing_point[1])]
                if crossing_point is not None and crossing_point[0] is not None else None
            ),
            "history_len": int(history_len),
            "already_counted": bool(already_counted),
            "crossed": bool(crossed),
            "cross_reason": cross_reason,
            "dedup_dominated": bool(dedup_dominated),
            "dedup_layer": dedup_layer,
            "accepted_count": bool(accepted_count),
            "lane_count_after": lane_count_after,
            "total_count_after": total_count_after,
            "disappeared_count": int(disappeared_count or 0),
            "nearest_recent_bbox": nearest_recent_bbox,
            "nearest_recent_position_same_lane": nearest_recent_position,
        })

    def emit_period_reset(self, frame_count, period_idx, next_object_id):
        if not self.enabled:
            return
        self._emit({
            "event": "period_reset",
            "video_uuid": self.video_uuid,
            "frame": int(frame_count),
            "timestamp_seconds": self._ts(frame_count),
            "period_index": int(period_idx),
            "next_object_id": int(next_object_id),
        })

    # ---------------- D4 ----------------
    def emit_summary(self, total_frames_processed):
        if not self.enabled:
            return
        self._emit({
            "event": "debug_summary",
            "video_uuid": self.video_uuid,
            "total_frames_processed": int(total_frames_processed),
            "accepted_counts": int(self.accepted_counts),
            "accepted_by_lane": dict(self.accepted_by_lane),
            "accepted_by_class": dict(self.accepted_by_class),
            "suppressed_by_layer": dict(self.suppressed_by_layer),
            "count_decisions_by_cross_reason": dict(self.cross_reason_counts),
            "counts_from_disappeared_tracks": int(self.counts_from_disappeared_tracks),
            "counts_with_bbox_none": int(self.counts_with_bbox_none),
            "max_simultaneous_tracks_near_finish_line": int(self.max_simultaneous_tracks_near_finish_line),
            "frames_with_multiple_finish_line_detections": int(self.frames_with_multiple_finish_line_detections),
            "object_ids_counted": self.object_ids_counted,
        })


def process_video(VIDEO_PATH, LINES_DATA, MODEL_PATH="best.pt", progress_callback=None, generate_video_output=False, output_video_path=None, video_uuid=None, minute_batch_callback=None, trim_periods=None, truck_classifier_model_path=None, rear_model_path=None, axle_detector_model_path=None):
    """
    Process video for ATR (Automatic Traffic Recording) analysis with optional trimming.

    Args:
        VIDEO_PATH: Path to video file
        LINES_DATA: Lane configuration data with lanes and finish_line
        MODEL_PATH: Path to YOLO model
        progress_callback: Optional callback for progress updates
        generate_video_output: Whether to generate annotated output video
        output_video_path: Path for output video (if generate_video_output=True)
        video_uuid: UUID of the video being processed (optional, for minute tracking)
        minute_batch_callback: Optional callback for minute-by-minute batch data
        trim_periods: Optional list of trim periods in seconds [{"start": 3600, "end": 10800}, ...]
        axle_detector_model_path: Optional path to wheel/axle detector model for FHWA classification

    Returns:
        Dictionary with lane counts and total count
    """

    # Validate trim periods if provided
    if trim_periods:
        is_valid, error_msg = validate_trim_periods(trim_periods)
        if not is_valid:
            print(f"⚠️ Invalid trim_periods: {error_msg}")
            print("⚠️ Falling back to processing entire video")
            trim_periods = None

    # Constants. These values were chosen against the multi_3 / multi_4 GT in
    # May 2026 — see geometry/ debugging notes. They displace the original
    # SAHI-based stack (which produced 3-5 bboxes per vehicle and inflated
    # counts via duplicates that the dedup layer only partly caught).
    CONF_THRESHOLD = 0.10                 # was 0.03; lower threshold added noise
                                          # detections that fragmented tracks
    AGNOSTIC_NMS = True                   # cross-class NMS merges same vehicle
                                          # classified as car + pickup + work_van
    DEDUP_BBOX_OVERLAP_THRESH = 0.7       # was 0.5; with cleaner input, the
                                          # aggressive dedup was suppressing
                                          # legitimate counts at 50% overlap

    # Apply per-video zenith VP from lines_data (set on the module-level cache
    # consumed by get_wheels_position).
    _set_zenith_vp_from_lines_data(LINES_DATA)

    # Per-class post-prediction filter — drops false-positive truck/bus/motorcycle
    # detections that the wide CONF_THRESHOLD lets through. Cars/pickups are
    # untouched so far-lane recovery (small bboxes) keeps working.
    _CLASS_FILTER = {
        "articulated_truck":   {"conf": 0.40, "min_h": 100},
        "single_unit_truck":   {"conf": 0.30, "min_h":  60},
        "bus":                 {"conf": 0.30, "min_h":   0},
        "motorcycle":          {"conf": 0.10, "min_h":   0},
    }
    def _filter_predictions(_results, _model_names):
        if _results is None or _results[0].boxes is None or len(_results[0].boxes) == 0:
            return _results
        try:
            import torch as _t
            _boxes = _results[0].boxes
            keep = []
            for _i, _b in enumerate(_boxes):
                _cls = _model_names[int(_b.cls)]
                _rule = _CLASS_FILTER.get(_cls)
                if _rule is None:
                    keep.append(_i); continue
                _cf = float(_b.conf)
                _y1, _y2 = float(_b.xyxy[0][1]), float(_b.xyxy[0][3])
                if _cf >= _rule["conf"] and (_y2 - _y1) >= _rule["min_h"]:
                    keep.append(_i)
            if len(keep) == len(_boxes):
                return _results
            _results[0].boxes = _boxes[_t.tensor(keep, dtype=_t.long, device=_boxes.data.device)] if keep else _boxes[:0]
            return _results
        except Exception as _e:
            print(f"[CLASS_FILTER] err: {_e}")
            return _results

    # Initialize video capture
    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # 1408 was picked on 1080p clips. On 640-wide CountCam video it upscales 2.2x, which caps
    # every box near 218 px, splits long trucks and cost 12-15% volume on unseen and glare
    # cameras (classification round 1, 2026-11-17). Native size, never above the old 1408,
    # leaves HD video exactly as before. ATR_IMGSZ=<int> pins a size (1408 = old behaviour).
    _imgsz_env = os.environ.get("ATR_IMGSZ", "native")
    _ATR_IMGSZ = (min(compute_img_size(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                       int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))), 1408)
                  if _imgsz_env == "native" else int(_imgsz_env))
    _ATR_IMGSZ_DARK = 1408 if _imgsz_env == "native" else _ATR_IMGSZ
    print(f"📐 ATR YOLO imgsz={_ATR_IMGSZ} (dark road: {_ATR_IMGSZ_DARK})")

    # Load optional truck subtype classifier
    truck_classifier = None
    if truck_classifier_model_path:
        from utils.truck_classifier import TruckClassifier
        truck_classifier = TruckClassifier(truck_classifier_model_path)

    # Load optional axle detector for FHWA classification
    axle_classifier = None
    if axle_detector_model_path:
        from utils.axle_count_classifier import AxleCountClassifier
        axle_classifier = AxleCountClassifier(axle_detector_model_path)

    # Process lanes configuration
    lanes = LINES_DATA["lanes"]
    for lane in lanes:
        lane["points"] = dict_points_to_tuples(lane["points"])
    lane_polygons = [(lane["id"], Polygon(lane["points"])) for lane in lanes]
    _ANCHOR.register(lane_polygons)
    line_anchor_f = float(LINES_DATA.get("line_anchor") or LINE_ANCHOR_F)
    lane_counts = {lane_id: 0 for lane_id, _ in lane_polygons}
    # Cache buffered polygons for performance optimization
    lane_polygons_buffered = [(lane_id, polygon.buffer(0)) for lane_id, polygon in lane_polygons]

    # SAHI is OFF: the tile + full-frame fan-out produced 3-5 duplicate
    # bboxes per vehicle in dense traffic (different tile crops returning
    # the same vehicle), which the agnostic NMS at iou=0.3 couldn't always
    # merge. Fragmented tracks downstream caused ID-jitter and undercounts.
    # See geometry/window_debug/ for the comparison frames.
    _use_sahi = False
    _sahi_region = None

    # Process finish line
    finish_line = LINES_DATA.get("finish_line")
    if finish_line and isinstance(finish_line[0], dict):
        finish_line = dict_points_to_tuples(finish_line)
    finish_linestring = LineString(finish_line) if finish_line and len(finish_line) == 2 else None

    # Initialize tracking variables
    counted_ids = set()
    previous_positions = {}
    last_known_lane = {}
    born_on_line_by_id = {}
    born_on_line_at_birth = {}  # kept after the count pops born_on_line_by_id (big-still gate)
    counted_box_by_id = {}  # counted track -> (last matched bbox, frame), for the same-vehicle merge
    motion_by_id = {}       # track -> birth anchor, max span, last frame, last second of anchors (count gates)
    still_box_by_id = {}    # never-moved track -> (box, frame) at its first line touch (static-repeat gate)
    lane_direction = LaneDirection({lane["id"]: lane["points"] for lane in lanes})
    recently_counted_bboxes = []  # [(bbox_tuple, frame_count)] for overlap dedup
    recently_counted_positions = []  # [(lane_id, cx, cy, frame_count)] for position dedup
    recently_counted_tracks = []  # [(object_id, lane_id, bbox, velocity, frame_count)] for re-birth dedup
    road_luma = _RoadLuma(lane_polygons, fps)
    tracker = CentroidTracker(
        max_disappeared=15,
        max_distance=30,          # was 150; tight to prevent hijacking of
                                  # already-counted tracks by nearby new vehicles
        scale_dist_factor=0.5,    # max_dist_per_track = max(30, bbox_diag * 0.5)
                                  # so big foreground vehicles can move further
                                  # without losing their track ID
    )

    # Overcount-diagnosis emitter — gated on ATR_COUNT_DEBUG=1.
    debug_emitter = _ATRDebugEmitter(video_uuid, fps, finish_linestring)
    _ANCHOR.sink = debug_emitter.emit_anchor_calibration
    debug_emitter.emit_run_config(
        fps=float(fps) if fps else None,
        total_frames=int(total_frames),
        trim_periods=trim_periods,
        model_path=MODEL_PATH,
        rear_model_path=rear_model_path,
        truck_classifier_model_path=truck_classifier_model_path,
        axle_detector_model_path=axle_detector_model_path,
        conf_threshold=CONF_THRESHOLD,
        agnostic_nms=AGNOSTIC_NMS,
        iou_threshold_default_ultralytics=0.5,
        imgsz=_ATR_IMGSZ,
        lane_polygon_buffer_px=0,
        tracker={"max_disappeared": tracker.max_disappeared,
                 "max_distance": tracker.max_distance,
                 "match_mode": tracker.match_mode,
                 "scale_dist_factor": tracker.scale_dist_factor},
        dedup={
            "bbox_window_seconds": 1.0,
            "bbox_overlap_min_area_ratio": DEDUP_BBOX_OVERLAP_THRESH,
            "position_window_seconds": 0.5,
            "position_distance_rule": "max(30, bbox_height*0.25)",
        },
        finish_line=[list(map(int, p)) for p in finish_line] if finish_line else None,
        lane_ids=[lane_id for lane_id, _ in lane_polygons],
        debug_band_px=debug_emitter.band_px,
    )

    # Debug counters
    debug_total_detections = 0
    debug_tracked_objects = set()
    detected_classes = {}
    class_counts_by_id = {}
    class_score_by_id = {}
    challenger_run_by_id = {}
    articulated_subtype_by_id = {}
    max_axle_count_by_id = {}  # used for the count's FHWA suffix
    axle_history_by_id = {}    # used for the displayed FHWA suffix (stable mode)
    # Overlay-only state: (fhwa_class, axle_count) remembered at count time so the
    # debug-video caption survives the pop below. Feeds cv2.putText and nothing else.
    overlay_bin_by_id = {}

    # Axle detection statistics for debugging and analysis
    axle_detection_stats = {
        "trucks_detected": 0,           # Total trucks that crossed finish line
        "axle_detection_attempted": 0,  # Number of trucks where axle detection was tried
        "axle_detection_successful": 0, # Number of trucks with successful axle count
        "axle_counts_distribution": {},  # {axle_count: vehicle_count}
        "fhwa_class_distribution": {},   # {fhwa_class: count}
        "detection_by_truck_type": {     # Per truck type stats
            "single_unit_truck": {"attempted": 0, "successful": 0},
            "articulated_truck": {"attempted": 0, "successful": 0},
            "multi_articulated_truck": {"attempted": 0, "successful": 0},
        }
    }

    # Track raw detection labels by lane (use defaultdict pattern)
    from collections import defaultdict
    vehicle_counts_by_lane = defaultdict(lambda: defaultdict(int))

    # Video capture already initialized above for model manager
    frame_count = 0
    last_progress_sent = -1
    start_time = time.time()

    # Progress tracking: frames actually processed (not just video position)
    frames_processed_total = 0

    # Calculate frame ranges from trim periods
    frame_ranges = []
    if trim_periods:
        frame_ranges = calculate_frame_ranges_from_seconds(trim_periods, fps, total_frames)
        if frame_ranges:
            print(f"🎬 ATR Trimming enabled: processing {len(frame_ranges)} period(s)")
            total_processing_frames = sum(r['end_frame'] - r['start_frame'] for r in frame_ranges)
            print(f"   Total frames to process: {total_processing_frames} / {total_frames} ({total_processing_frames/total_frames*100:.1f}%)")
        else:
            print("⚠️ No valid frame ranges, processing entire video")
    else:
        print("📊 ATR: No trimming specified, processing entire video")

    # Calculate total_processing_frames for normal mode too (for unified progress calculation)
    if not frame_ranges:
        total_processing_frames = total_frames

    # ATR uses the rear-view detection model as the primary; if it isn't
    # available (e.g. S3 download failed or the key is missing) fall back to
    # the general-purpose vehicle model so processing still works.
    orientation_result = None
    if rear_model_path:
        model = YOLO(rear_model_path)
        print(f"✅ Rear-view YOLO model loaded (primary): {rear_model_path}")
    else:
        model = YOLO(MODEL_PATH)
        print(f"⚠️ Rear-view model not found, falling back to general model: {MODEL_PATH}")

    # Background-conditioned (4-channel) models get a per-video background model
    # computed in a sampled pre-pass; 3-channel models are unaffected.
    bg_provider = None
    if model_wants_background(model):
        print("🌄 4-channel background-conditioned model detected — building background model")
        bg_provider = BackgroundProvider(VIDEO_PATH, fps, total_frames)

    # Count booking. The count itself happens at the finish line; with ATR_LATE_CLASS_SECS > 0
    # the vehicle is booked (class, FHWA, lane tally, minute row) that many seconds later, so
    # its class can use the larger views just past the line. The class is a vote weighted by
    # confidence x box area: the plain confidence vote at the line is dominated by far, small
    # views (round 1: heavy vehicles 35% -> 58% correct). Bookings are filed against the crossing
    # frame, and the delay is the same for every vehicle so they stay in crossing order: the
    # minute tracker closes a minute as soon as a later one is booked, so a per-vehicle delay
    # would drop late bookings into closed minutes. 0 = old behaviour.
    _late_class_frames = int(round(float(os.environ.get("ATR_LATE_CLASS_SECS", "1.0")) * (fps or 0)))
    # Axle reads come out low (tandems merge, far-side wheels), so a semi read at <=4 axles is
    # usually a 5-axle C9, not a C8: 67 C8 vs 15 on I-695. Only 6+ reliable axles move it to C10.
    _semi_prior9 = os.environ.get("ATR_SEMI_PRIOR9", "1") == "1"
    pending_bookings = deque()
    class_area_score_by_id = {}

    def _fhwa_for(class_name, axle_count):
        if _semi_prior9 and class_name == "articulated_truck":
            return 10 if axle_count is not None and axle_count >= 6 else 9
        return axle_classifier.get_fhwa_class(class_name, axle_count)

    def _add_area_vote(objectID, raw_class, conf, bbox):
        canonical = (articulated_subtype_by_id.get(objectID, raw_class)
                     if raw_class in ("articulated_truck", "multi_articulated_truck") else raw_class)
        area = max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))
        scores = class_area_score_by_id.setdefault(objectID, {})
        scores[canonical] = scores.get(canonical, 0.0) + float(conf) * area

    def _book_count(objectID, lane_id, frame_count, class_name):
        final_class_name = class_name
        # Determine final class name with FHWA-specific label for trucks
        # Track axle detection stats for trucks
        if class_name in ("single_unit_truck", "articulated_truck", "multi_articulated_truck"):
            axle_detection_stats["trucks_detected"] += 1
            axle_detection_stats["detection_by_truck_type"][class_name]["attempted"] += 1
            axle_detection_stats["axle_detection_attempted"] += 1

            if axle_classifier and objectID in max_axle_count_by_id:
                axle_count = max_axle_count_by_id[objectID]
                axle_detection_stats["axle_detection_successful"] += 1
                axle_detection_stats["detection_by_truck_type"][class_name]["successful"] += 1
                axle_detection_stats["axle_counts_distribution"][axle_count] = \
                    axle_detection_stats["axle_counts_distribution"].get(axle_count, 0) + 1

                fhwa_class = _fhwa_for(class_name, axle_count)
                if fhwa_class is not None:
                    final_class_name = f"{class_name}_fhwa{fhwa_class}"
                    # Overlay-only memo (see overlay_bin_by_id); never popped.
                    overlay_bin_by_id[objectID] = (fhwa_class, axle_count)
                    axle_detection_stats["fhwa_class_distribution"][fhwa_class] = \
                        axle_detection_stats["fhwa_class_distribution"].get(fhwa_class, 0) + 1

        # Count detected class only ONCE per unique object ID
        if objectID not in detected_classes:
            detected_classes[objectID] = final_class_name

        # Use detection label (with FHWA suffix when available)
        vehicle_counts_by_lane[final_class_name][lane_id] += 1

        # Track in minute tracker if enabled
        if minute_tracker:
            minute_tracker.process_vehicle_detection(frame_count, objectID, final_class_name, lane_id)

        _drop_track_state(objectID)
        debug_emitter._emit({"event": "count_booked", "object_id": int(objectID), "frame": int(frame_count),
                             "timestamp_seconds": round(frame_count / fps, 3) if fps else None,
                             "lane_id": lane_id, "final_class_name": final_class_name})
        return final_class_name

    def _drop_track_state(objectID):
        max_axle_count_by_id.pop(objectID, None)
        axle_history_by_id.pop(objectID, None)
        class_score_by_id.pop(objectID, None)
        challenger_run_by_id.pop(objectID, None)
        articulated_subtype_by_id.pop(objectID, None)
        class_area_score_by_id.pop(objectID, None)

    def _note_motion(objectID, bbox, frame_count):
        ax, ay = (float(bbox[0]) + float(bbox[2])) / 2, float(bbox[3])
        m = motion_by_id.get(objectID)
        if m is None:
            m = motion_by_id[objectID] = {"birth": (ax, ay), "birth_box": tuple(float(v) for v in bbox), "born": frame_count, "span": 0.0, "last": frame_count, "recent": deque()}
        m["span"] = max(m["span"], ((ax - m["birth"][0]) ** 2 + (ay - m["birth"][1]) ** 2) ** 0.5)
        m["last"] = frame_count
        m["recent"].append((frame_count, ax, ay))
        while m["recent"][0][0] < frame_count - DIRECTION_WINDOW_S * (fps or 10):
            m["recent"].popleft()
        if frame_count % max(1, int(fps or 10)) == 0:
            horizon = frame_count - STATIC_WINDOW_S * (fps or 10)
            for oid in [o for o, v in motion_by_id.items() if v["last"] < horizon]:
                del motion_by_id[oid]
                born_on_line_at_birth.pop(oid, None)
            for oid in [o for o, (_, f) in still_box_by_id.items() if f < horizon]:
                del still_box_by_id[oid]
            lane_direction.forget_before(horizon)

    def _track_span(objectID):
        m = motion_by_id.get(objectID)
        return m["span"] if m else 0.0

    def _is_static_repeat(objectID, bbox, frame_count):
        if _track_span(objectID) >= STATIC_SPAN_PX:
            return False
        b = tuple(float(v) for v in bbox)
        prior = sum(1 for o, (pb, pf) in still_box_by_id.items()
                    if o != objectID and frame_count - pf <= STATIC_WINDOW_S * (fps or 10)
                    and _track_span(o) < STATIC_SPAN_PX and _box_iou(pb, b) > STATIC_IOU)
        still_box_by_id.setdefault(objectID, (b, frame_count))
        return prior >= STATIC_REPEAT_MIN

    def _moving_against_lane(objectID, lane_id, bbox, frame_count):
        m = motion_by_id.get(objectID)
        if not m or len(m["recent"]) < 2:
            return False
        (_, x0, y0), (_, x1, y1) = m["recent"][0], m["recent"][-1]
        dx, dy = x1 - x0, y1 - y0
        n = (dx * dx + dy * dy) ** 0.5
        if n < DIRECTION_MIN_MOVE_H * max(1.0, float(bbox[3]) - float(bbox[1])):
            return False
        return lane_direction.is_against(objectID, lane_id, dx, dy, frame_count, road_luma.day)

    def _is_big_still(objectID, bbox, lane_id, frame_shape):
        w, h = float(bbox[2]) - float(bbox[0]), float(bbox[3]) - float(bbox[1])
        if w * h < BIG_STILL_MIN_AREA * frame_shape[0] * frame_shape[1]:
            return False
        if BIG_STILL_LIT_ONLY and not road_luma.frame_bright:
            return False
        if BIG_STILL_BORN_ON_LINE and not born_on_line_at_birth.get(objectID, False):
            return False
        m = motion_by_id.get(objectID)
        if BIG_STILL_EXEMPT_EDGE and m and _clipped_by_frame(m["birth_box"], frame_shape):
            return False
        if BIG_STILL_ALONG_LANE:
            return not m or lane_direction.travel(lane_id, m["birth"], m["recent"][-1][1:]) < BIG_STILL_SPAN_H * h
        return _track_span(objectID) < BIG_STILL_SPAN_H * h

    def _is_born_still(objectID, bbox, frame_shape):
        if not road_luma.frame_bright or not born_on_line_at_birth.get(objectID, False):
            return False
        m = motion_by_id.get(objectID)
        if m and _clipped_by_frame(m["birth_box"], frame_shape):
            return False
        h = max(1.0, float(bbox[3]) - float(bbox[1]))
        if not BORN_HOLD_SPEED_H:
            return _track_span(objectID) < BORN_HOLD_SPAN_H * h
        age = max((m["last"] - m["born"]) / (fps or 10), 1.0 / (fps or 10)) if m else 1.0
        span = _track_span(objectID) / h
        still = span < BORN_HOLD_MIN_SPAN_H or span / age < BORN_HOLD_SPEED_H
        if still:
            born_held.add(objectID)
        return still

    born_held = set()
    line_normal = None
    if finish_line and len(finish_line) == 2:
        _dx, _dy = finish_line[1][0] - finish_line[0][0], finish_line[1][1] - finish_line[0][1]
        _n = (_dx * _dx + _dy * _dy) ** 0.5 or 1.0
        line_normal = (-_dy / _n, _dx / _n)

    def _anchor_off_line(bbox):
        if finish_linestring is None or line_normal is None:
            return False
        w, h = float(bbox[2]) - float(bbox[0]), float(bbox[3]) - float(bbox[1])
        extent = abs(line_normal[0]) * w + abs(line_normal[1]) * h
        anchor = Point((float(bbox[0]) + float(bbox[2])) / 2, float(bbox[3]))
        return finish_linestring.distance(anchor) > line_anchor_f * extent

    line_segments = {}
    if finish_linestring is not None:
        for _lid, _poly in lane_polygons:
            _seg = _poly.intersection(finish_linestring)
            if not _seg.is_empty and _seg.length > 0:
                line_segments[_lid] = _seg
    line_cover_until = {}
    upstream_votes = defaultdict(int)

    def _note_line_cover(detections_map, frame_shape, frame_count):
        min_area = OCCL_MIN_AREA * frame_shape[0] * frame_shape[1]
        for data in detections_map.values():
            x1, y1, x2, y2 = (float(v) for v in data[:4])
            if (x2 - x1) * (y2 - y1) < min_area:
                continue
            b = shapely_box(x1, y1, x2, y2)
            for lid, seg in line_segments.items():
                if seg.intersection(b).length >= OCCL_COVER * seg.length:
                    line_cover_until[lid] = frame_count + OCCL_HOLD_S * (fps or 10)

    def _side(pt):
        a, b = finish_line
        return point_side_of_line(pt, a, b)

    def _note_upstream(objectID, lane_id):
        m = motion_by_id.get(objectID)
        if OCCL_RECOVER and m and finish_line:
            upstream_votes[lane_id] += 1 if _side(m["birth"]) > 0 else -1

    def _occluded_recovery(objectID, bbox, lane_id, frame_count):
        m = motion_by_id.get(objectID)
        votes = upstream_votes.get(lane_id, 0)
        if (m is None or bbox is None or abs(votes) < OCCL_MIN_VOTES or born_on_line_at_birth.get(objectID, True)
                or line_cover_until.get(lane_id, -1) < m["born"]):
            return False
        downstream = -1 if votes > 0 else 1
        if _side(m["birth"]) * downstream <= 0 or _side(m["recent"][-1][1:]) * downstream <= 0:
            return False
        h = float(bbox[3]) - float(bbox[1])
        away = finish_linestring.distance(Point(*m["recent"][-1][1:])) - finish_linestring.distance(Point(*m["birth"]))
        if away < max(0.5 * h, 6.0) or frame_count - m["born"] < 0.3 * (fps or 10):
            return False
        birth = shapely_box(*m["birth_box"])
        for oid, (box, seen) in counted_box_by_id.items():
            ref = shapely_box(*box)
            mn = min(birth.area, ref.area)
            if frame_count - seen <= OCCL_GUARD_S * (fps or 10) and mn > 0 and birth.intersection(ref).area / mn > 0.3:
                return False
        return not any(_box_iou(pb, m["birth_box"]) > STATIC_IOU for o, (pb, _) in still_box_by_id.items() if o != objectID)

    def _count_gate(objectID, bbox, lane_id, frame_shape, frame_count):
        """Why this line touch must wait (None = it may count). Order matters: the gates learn as they run."""
        if bbox is None:
            return None
        if STATIC_REPEAT_MIN and _is_static_repeat(objectID, bbox, frame_count):
            return "static_repeat"
        if BIG_STILL_SPAN_H and _is_big_still(objectID, bbox, lane_id, frame_shape):
            return "big_still"
        if BORN_HOLD and _is_born_still(objectID, bbox, frame_shape):
            return "born_still"
        if line_anchor_f and _anchor_off_line(bbox):
            return "anchor_off_line"
        if EDGE_DEFER_ENABLED and _clipped_by_frame(bbox, frame_shape):
            return "frame_edge"
        if DIRECTION_CHECK_ENABLED and _moving_against_lane(objectID, lane_id, bbox, frame_count):
            return "against_lane"
        return None

    def _note_track_box(objectID, bbox, frame_count):
        _note_motion(objectID, bbox, frame_count)
        if objectID in counted_box_by_id:
            counted_box_by_id[objectID] = (tuple(bbox), frame_count)
        elif objectID not in born_on_line_by_id and finish_linestring is not None:
            born_on_line_by_id[objectID] = shapely_box(*bbox).intersects(finish_linestring)
            born_on_line_at_birth[objectID] = born_on_line_by_id[objectID]

    def _register_count(objectID, bbox, frame_count):
        """Counted tracks this new count may duplicate. Whether one of them is still matched at or
        after this crossing is only known later, so the merge is decided at booking."""
        candidates = ()
        if born_on_line_by_id.pop(objectID, False) and SAME_VEHICLE_MERGE_ENABLED and bbox is not None:
            cur = shapely_box(*bbox)
            for oid, (box, _) in counted_box_by_id.items():
                ref = shapely_box(*box)
                m = min(cur.area, ref.area)
                if m > 0 and cur.intersection(ref).area / m >= SAME_VEHICLE_OVERLAP_THRESH:
                    candidates += (oid,)
        if bbox is not None:
            counted_box_by_id[objectID] = (tuple(bbox), frame_count)
        # The tracker drops a track after 15 missed frames, so these can no longer be matched again.
        for oid in [o for o, (_, f) in counted_box_by_id.items() if frame_count - f > _late_class_frames + 5 * fps]:
            del counted_box_by_id[oid]
        return candidates

    def _same_vehicle_live(candidates, cross_frame):
        return any(counted_box_by_id.get(oid, (None, -1))[1] >= cross_frame for oid in candidates)

    def _merge_count(objectID, lane_id, frame_count):
        lane_counts[lane_id] -= 1
        _drop_track_state(objectID)
        debug_emitter._emit({"event": "count_merged_same_vehicle", "object_id": int(objectID),
                             "frame": int(frame_count), "lane_id": lane_id})

    def _flush_bookings(now_frame):
        while pending_bookings and (now_frame is None or pending_bookings[0][0] <= now_frame):
            _, oid, lane, cross_frame, cls_at_line, day, same_vehicle = pending_bookings.popleft()
            if _same_vehicle_live(same_vehicle, cross_frame):
                _merge_count(oid, lane, cross_frame)
                continue
            scores = class_area_score_by_id.get(oid) if day else None
            _book_count(oid, lane, cross_frame, max(scores, key=scores.get) if scores else cls_at_line)

    # Initialize minute tracker if callback provided
    minute_tracker = None
    if video_uuid and minute_batch_callback:
        # Set verbose=False in production for better performance
        minute_tracker = ATRMinuteTracker(fps, video_uuid, minute_batch_callback, verbose=False)
        print(f"🔄 ATR MinuteTracker enabled for video {video_uuid}")
    
    # Initialize video writer if output video is requested.
    # opencv-python-headless cannot open an H.264 encoder in this image (its bundled
    # ffmpeg lacks libx264), so cv2.VideoWriter('H264') silently falls back to the
    # unplayable MPEG-4 Part 2 (mp4v). We instead encode H.264 directly via the
    # system ffmpeg CLI (libx264) using FFmpegH264Writer -> a browser-playable file
    # with no giant mp4v intermediate and no post-transcode.
    video_writer = None
    if generate_video_output and output_video_path:
        orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Reduce output resolution if too large, for smaller files.
        width, height = orig_width, orig_height
        if width > 1920 or height > 1080:
            scale_factor = min(1920 / width, 1080 / height)
            width = int(width * scale_factor)
            height = int(height * scale_factor)
            print(f"📉 Scaling ATR output resolution to {width}x{height} for compression")

        video_writer = FFmpegH264Writer(output_video_path, fps, width, height,
                                        crf=26, preset="veryfast", max_fps=15)
        if not video_writer.isOpened():
            print("❌ Could not initialize ATR H.264 video writer (ffmpeg/libx264 unavailable)")
            video_writer = None
            generate_video_output = False

    # Helper function to send seeking progress
    def send_seeking_progress():
        """
        Send progress during seeking phase.
        For trimming mode: Always send 0% to avoid oscillation when processing starts.
        For normal mode: Send actual position (backward compatible).
        """
        if progress_callback:
            elapsed_time = time.time() - start_time
            # For trimming: don't show seeking progress to avoid oscillation
            # Seeking is fast and doesn't count as actual work
            if frame_ranges:
                seek_progress = 0  # Always 0% during seeking in trimming mode
            else:
                seek_progress = int((frame_count / total_frames) * 100)

            progress_callback({
                "progress": seek_progress,
                "estimatedTimeRemaining": 0,
                "status": "seeking"
            })
            # Only log at major seeking milestones to reduce log noise
            if frame_ranges:
                # For trimming: calculate seeking progress for logging
                start_frame = frame_ranges[0]["start_frame"]
                seek_pct = int((frame_count / start_frame) * 100) if start_frame > 0 else 0
                if seek_pct in [25, 50, 75] or frame_count >= start_frame - 1000:
                    print(f"⏩ SEEKING: Frame {frame_count}/{total_frames} ({seek_pct}% of seeking phase)")
            else:
                # For normal mode: log every 25%
                if seek_progress % 25 == 0 and seek_progress > 0:
                    print(f"⏩ SEEKING: Frame {frame_count}/{total_frames} (showing {seek_progress}% to user)")

    # Helper function to reset tracker state
    def reset_centroid_tracker():
        """Reset CentroidTracker to start fresh tracking for new period"""
        nonlocal tracker
        next_id = tracker.nextObjectID
        tracker = CentroidTracker(
        max_disappeared=15,
        max_distance=30,          # was 150; tight to prevent hijacking of
                                  # already-counted tracks by nearby new vehicles
        scale_dist_factor=0.5,    # max_dist_per_track = max(30, bbox_diag * 0.5)
                                  # so big foreground vehicles can move further
                                  # without losing their track ID
    )
        tracker.nextObjectID = next_id
        print(f"🔄 ATR CentroidTracker reset (nextObjectID={next_id}) - previous tracking state cleared")

    # Helper function for progress calculation
    def calculate_and_send_progress():
        """
        Calculate progress based on actual frames processed (trimming-aware).

        For trimmed videos:
            progress = frames_processed_total / total_processing_frames
        For normal videos:
            progress = frame_count / total_frames (backward compatible)

        Ensures progress never decreases and respects 5% threshold.
        """
        nonlocal last_progress_sent

        if not progress_callback or total_frames == 0:
            return

        # Calculate progress based on mode
        if frame_ranges:
            # TRIMMING MODE: Use frames actually processed
            if total_processing_frames > 0:
                progress = int((frames_processed_total / total_processing_frames) * 100)
            else:
                progress = 0
        else:
            # NORMAL MODE: Use video position (backward compatible)
            progress = int((frame_count / total_frames) * 100)

        # Ensure progress never exceeds 100% or decreases
        progress = min(100, max(0, progress))

        # CRITICAL: Prevent progress from going backwards
        if progress < last_progress_sent:
            print(f"⚠️  PROGRESS BACKWARDS PREVENTED: {progress}% < {last_progress_sent}% (frames_processed={frames_processed_total}, frame_count={frame_count})")
            return  # Don't send backwards progress

        # Send progress every 1%
        if progress >= last_progress_sent + 1 and progress < 100:
            elapsed_time = time.time() - start_time

            # Calculate time estimate
            if progress > 0:
                if frame_ranges and total_processing_frames > 0:
                    # TRIMMING MODE: Estimate based on frames processed, not video position
                    estimated_total_time = elapsed_time / (frames_processed_total / total_processing_frames)
                else:
                    # NORMAL MODE: Use progress percentage
                    estimated_total_time = elapsed_time / (progress / 100)

                estimated_remaining_time = int(estimated_total_time - elapsed_time)
            else:
                estimated_remaining_time = 0

            # Debug logging
            mode = "TRIM" if frame_ranges else "NORMAL"
            print(f"📊 PROGRESS UPDATE [{mode}]: {progress}% | Elapsed: {elapsed_time:.1f}s | ETA: {estimated_remaining_time}s ({estimated_remaining_time/60:.1f} min)")
            if frame_ranges:
                print(f"   └─ Frames: {frames_processed_total}/{total_processing_frames} processed | Current position: {frame_count}/{total_frames}")
            else:
                print(f"   └─ Frames: {frame_count}/{total_frames}")

            progress_callback({
                "progress": progress,
                "estimatedTimeRemaining": max(0, estimated_remaining_time)
            })
            last_progress_sent = progress

    # Main processing logic with frame-skipping support
    if frame_ranges:
        # TRIMMING MODE: Process only specified periods with frame-skipping
        print("🎬 Starting trimmed ATR video processing")
        print(f"📊 PROGRESS TRACKING CONFIG:")
        print(f"   └─ Total video frames: {total_frames}")
        print(f"   └─ Frames to process: {total_processing_frames}")
        print(f"   └─ Trim coverage: {total_processing_frames/total_frames*100:.1f}%")
        print(f"   └─ Progress calculation: frames_processed_total / {total_processing_frames}")

        for period_idx, period in enumerate(frame_ranges):
            start_frame = period["start_frame"]
            end_frame = period["end_frame"]
            period_duration = (period["end_seconds"] - period["start_seconds"]) / 60  # minutes

            print(f"\n📍 ATR Period {period_idx + 1}/{len(frame_ranges)}")
            print(f"   Frames: {start_frame} - {end_frame} ({end_frame - start_frame} frames)")
            print(f"   Time: {period['start_seconds']:.1f}s - {period['end_seconds']:.1f}s ({period_duration:.1f} min)")

            # CRITICAL: Reset tracker at start of each period
            reset_centroid_tracker()

            # Clear per-track state to prevent cross-period tracking
            previous_positions.clear()
            last_known_lane.clear()
            print("🧹 Per-track state cleared for new period")
            debug_emitter.emit_period_reset(frame_count, period_idx, tracker.nextObjectID)

            # Skip frames until we reach the start of this period (frame-skipping)
            ret = True  # Initialize to True - if no seeking needed, we're already at the right position
            while frame_count < start_frame:
                ret, _ = cap.read()  # Read but don't process
                if not ret:
                    print(f"⚠️ Video ended at frame {frame_count} while seeking to {start_frame}")
                    break

                frame_count += 1

                # Progress update every 1000 frames during seeking
                if frame_count % 1000 == 0:
                    send_seeking_progress()
                    print(f"⏩ Seeking: {frame_count}/{start_frame} frames ({frame_count/start_frame*100:.1f}%)")

            if not ret:
                print(f"⚠️ Could not reach period {period_idx + 1}, skipping")
                continue

            print(f"✅ Reached start of period {period_idx + 1} at frame {frame_count}")

            # Process frames in this period
            while frame_count < end_frame:
                ret, frame = cap.read()
                if not ret:
                    print(f"⚠️ Video ended at frame {frame_count} during period {period_idx + 1}")
                    break
                road_luma.update(frame, frame_count)

                # YOLO detection
                if _use_sahi:
                    if _sahi_region is None:
                        _sahi_region = derive_lane_region(
                            lane_polygons_buffered, frame.shape[1], frame.shape[0],
                        )
                    results = sliced_predict(
                        model, frame, conf_thresh=CONF_THRESHOLD,
                        lane_aware_only=_sahi_region,
                        nms_iou=0.3,
                    )
                else:
                    results = model.predict(bg_provider.stack(frame, frame_count) if bg_provider else frame, conf=CONF_THRESHOLD, agnostic_nms=AGNOSTIC_NMS, iou=0.5, verbose=False, imgsz=_ATR_IMGSZ if road_luma.day else _ATR_IMGSZ_DARK)
                results = _filter_predictions(results, model.names)
                _flush_bookings(frame_count)
                boxes = results[0].boxes

                input_centroids = []
                input_bboxes = []
                detections_map = {}

                # Only process if there are detections
                if boxes is not None and len(boxes) > 0:
                    for i, box in enumerate(boxes):
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        class_name = model.names[class_id]
                        conf = float(box.conf[0].cpu().numpy())
                        cx, cy = get_centroid((x1, y1, x2, y2))
                        wx, wy = get_wheels_position((x1, y1, x2, y2))
                        input_centroids.append(np.array([cx, cy]))
                        input_bboxes.append((float(x1), float(y1), float(x2), float(y2)))
                        detections_map[(cx, cy)] = (x1, y1, x2, y2, class_name, wx, wy, conf)
                        debug_total_detections += 1

                # Update tracker
                objects = tracker.update(np.array(input_centroids), input_bboxes if input_bboxes else None)
                if OCCL_RECOVER:
                    _note_line_cover(detections_map, frame.shape, frame_count)

                # Diagnostic-frame trigger for D1/D2 emission
                is_diag_frame = debug_emitter.is_diagnostic_frame(detections_map, objects)
                if is_diag_frame:
                    debug_emitter.emit_frame_detections(
                        frame_count, detections_map, lane_polygons_buffered, tracker, objects,
                    )

                # Process tracked objects
                for objectID, centroid in objects.items():
                    # F7: skip tracks that didn't match this frame. Their stale centroid
                    # would otherwise hijack a foreign detection in the matching loop
                    # (overcount.md H9). The track is preserved in tracker.objects until
                    # it either re-acquires a detection or hits max_disappeared.
                    if tracker.disappeared.get(objectID, 0) > 0:
                        if is_diag_frame:
                            debug_emitter.emit_track_match(
                                frame_count=frame_count,
                                object_id=objectID,
                                tracker_centroid=centroid,
                                disappeared_count=tracker.disappeared.get(objectID, 0),
                                matched_detection_index=None,
                                match_distance_px=None,
                                matched_bbox=None,
                                matched_class=None,
                                matched_wheels=None,
                                cached_class=class_counts_by_id.get(objectID),
                                lane_id=last_known_lane.get(objectID),
                                lane_source=None,
                                previous_positions_tail=previous_positions.get(objectID),
                                was_skipped_for_disappeared=True,
                            )
                        continue

                    debug_tracked_objects.add(objectID)
                    cx, cy = centroid

                    # Match track to nearest detection within ±20 px (F8 — order-independent).
                    matched_detection, matched_detection_index, match_distance_px = (
                        _match_track_to_detection(centroid, detections_map)
                    )
                    raw_class = matched_detection[4] if matched_detection else "unknown"
                    raw_conf = matched_detection[7] if matched_detection else 0.0

                    if matched_detection and objectID not in articulated_subtype_by_id:
                        if raw_class == "articulated_truck" and truck_classifier:
                            articulated_subtype_by_id[objectID] = truck_classifier.classify(
                                frame, matched_detection[:4])
                        elif raw_class == "multi_articulated_truck":
                            articulated_subtype_by_id[objectID] = raw_class

                    cached_class = class_counts_by_id.get(objectID)
                    if matched_detection:
                        class_name = _update_track_class(
                            objectID, raw_class, raw_conf, class_counts_by_id,
                            class_score_by_id, challenger_run_by_id,
                            articulated_subtype_by_id)
                        _add_area_vote(objectID, raw_class, raw_conf, matched_detection[:4])
                    else:
                        class_name = class_counts_by_id.get(objectID, raw_class)

                    # Extract wheels and bbox from matched detection
                    wheels_x, wheels_y = None, None
                    bbox = None
                    if matched_detection:
                        bbox = matched_detection[:4]
                        if len(matched_detection) > 6:
                            wheels_x, wheels_y = matched_detection[5], matched_detection[6]
                        _note_track_box(objectID, bbox, frame_count)

                    # Detect axles for trucks (accumulate max across frames)
                    # Sample every 5 frames to reduce computation while maintaining accuracy
                    # Note: We do NOT store FHWA suffix in class_counts_by_id here to avoid breaking
                    # subsequent axle detection checks. FHWA is computed on-demand for visualization/output.
                    if axle_classifier and bbox is not None and frame_count % 5 == 0 and class_name in ("single_unit_truck", "articulated_truck", "multi_articulated_truck"):
                        axle_count = axle_classifier.detect_axles(frame, bbox)
                        if axle_count is not None:
                            current_max = max_axle_count_by_id.get(objectID, 0)
                            max_axle_count_by_id[objectID] = max(current_max, axle_count)
                            history = axle_history_by_id.setdefault(objectID, [])
                            history.append(axle_count)
                            if len(history) > 20:
                                del history[0]

                    # Find lane (wheels → centroid → bottom-band → full-bbox fallback)
                    lane_id, lane_source = find_vehicle_lane_with_source(
                        cx, cy, wheels_x, wheels_y, lane_polygons_buffered, bbox=bbox,
                    )

                    # Sticky lane: remember last known lane, use as fallback
                    if lane_id is not None:
                        last_known_lane[objectID] = lane_id
                    elif objectID in last_known_lane:
                        lane_id = last_known_lane[objectID]
                        lane_source = 'sticky'

                    # Initialize position history with bounded size to prevent memory accumulation
                    # CRITICAL: Limit to last 10 positions - we only need recent history for line crossing
                    if objectID not in previous_positions:
                        previous_positions[objectID] = []

                    # Use wheels (bottom-center) for finish line crossing, consistent with lane detection
                    crossing_point = (wheels_x, wheels_y) if wheels_x is not None else (cx, cy)
                    previous_positions[objectID].append(crossing_point)
                    # Keep only last 10 positions to prevent unbounded memory growth
                    if len(previous_positions[objectID]) > 10:
                        previous_positions[objectID] = previous_positions[objectID][-10:]

                    disappeared_count = tracker.disappeared.get(objectID, 0)

                    if is_diag_frame:
                        debug_emitter.emit_track_match(
                            frame_count=frame_count,
                            object_id=objectID,
                            tracker_centroid=(cx, cy),
                            disappeared_count=disappeared_count,
                            matched_detection_index=matched_detection_index,
                            match_distance_px=match_distance_px,
                            matched_bbox=bbox,
                            matched_class=(matched_detection[4] if matched_detection and len(matched_detection) > 4 else None),
                            matched_wheels=((wheels_x, wheels_y) if wheels_x is not None else None),
                            cached_class=cached_class,
                            lane_id=lane_id,
                            lane_source=lane_source,
                            previous_positions_tail=previous_positions.get(objectID),
                            was_skipped_for_disappeared=False,
                        )

                    # Check finish line crossing
                    if objectID not in counted_ids and lane_id is not None and finish_line is not None:
                        crossed = False
                        cross_reason = None

                        # Primary: bbox intersects finish line (require min 2 frames tracked)
                        if bbox is not None and finish_linestring is not None and len(previous_positions[objectID]) >= 2:
                            bbox_poly = shapely_box(bbox[0], bbox[1], bbox[2], bbox[3])
                            if bbox_poly.intersects(finish_linestring):
                                crossed = True
                                cross_reason = "bbox_intersects_finish_line"

                        # Fallback: point sign-change (when no bbox available)
                        if not crossed and len(previous_positions[objectID]) >= 2:
                            a, b = finish_line
                            prev = previous_positions[objectID][-2]
                            curr = previous_positions[objectID][-1]
                            side_prev = point_side_of_line(prev, a, b)
                            side_curr = point_side_of_line(curr, a, b)
                            if side_prev * side_curr < 0:
                                crossed = True
                                cross_reason = "point_sign_change"

                        if (not crossed and BORN_HOLD and BORN_HOLD_SPEED_H and objectID in born_held and bbox is not None
                                and not _is_born_still(objectID, bbox, frame.shape)):
                            crossed = True
                            cross_reason = "born_moved"

                        if not crossed and OCCL_RECOVER and _occluded_recovery(objectID, bbox, lane_id, frame_count):
                            crossed = True
                            cross_reason = "occluded_recovery"

                        # Pre-compute nearest dedup state for D3 (independent of dominance).
                        nearest_bbox_diag = debug_emitter.compute_nearest_recent_bbox(
                            bbox, recently_counted_bboxes, frame_count, fps,
                        )
                        if bbox is not None:
                            _bbox_h_for_diag = bbox[3] - bbox[1]
                            _dist_threshold_for_diag = max(30, _bbox_h_for_diag * 0.25)
                        else:
                            _dist_threshold_for_diag = 50
                        nearest_pos_diag = debug_emitter.compute_nearest_recent_position(
                            lane_id, cx, cy, recently_counted_positions, frame_count, _dist_threshold_for_diag,
                        )

                        accepted_count = False
                        dedup_dominated = False
                        dedup_layer = None
                        final_class_name = class_name

                        if crossed:
                            gate = _count_gate(objectID, bbox, lane_id, frame.shape, frame_count)
                            if gate:
                                crossed = False
                                cross_reason = f"held_{gate}"

                        if crossed:
                            # Dedup layer 1: bbox overlap (when bbox available)
                            if bbox is not None:
                                current_poly = shapely_box(bbox[0], bbox[1], bbox[2], bbox[3])
                                current_area = current_poly.area
                                for counted_bbox, counted_at in recently_counted_bboxes:
                                    if frame_count - counted_at > fps:
                                        continue
                                    counted_poly = shapely_box(*counted_bbox)
                                    if current_poly.intersects(counted_poly):
                                        overlap = current_poly.intersection(counted_poly).area
                                        min_area = min(current_area, counted_poly.area)
                                        if min_area > 0 and overlap / min_area > DEDUP_BBOX_OVERLAP_THRESH:
                                            dedup_dominated = True
                                            dedup_layer = "bbox_overlap"
                                            break

                            # Dedup layer 2: position-based (same lane only, short window).
                            # Compares the wheels-based crossing_point — same reference
                            # point used by the cross test — instead of the mid-bbox
                            # tracker centroid (overcount.md H4(c)).
                            if not dedup_dominated:
                                time_window = int(fps * 0.5)  # 0.5 second window
                                if bbox is not None:
                                    bbox_height = bbox[3] - bbox[1]
                                    dist_threshold = max(30, bbox_height * 0.25)
                                else:
                                    dist_threshold = 50
                                ref_x, ref_y = crossing_point
                                for prev_lane, prev_cx, prev_cy, counted_at in recently_counted_positions:
                                    if frame_count - counted_at > time_window:
                                        continue
                                    if prev_lane != lane_id:
                                        continue
                                    dist = ((ref_x - prev_cx)**2 + (ref_y - prev_cy)**2) ** 0.5
                                    if dist < dist_threshold:
                                        dedup_dominated = True
                                        dedup_layer = "position"
                                        break

                            if (not dedup_dominated and REBIRTH_DEDUP_ENABLED and road_luma.lit
                                    and _rebirth_dominated(bbox, lane_id, frame_count, fps,
                                                           recently_counted_tracks, tracker, objectID)):
                                dedup_dominated = True
                                dedup_layer = "rebirth"
                                counted_ids.add(objectID)  # the vehicle just counted; it must not count later either

                            if not dedup_dominated:
                                accepted_count = True
                                counted_ids.add(objectID)
                                recently_counted_tracks.append((
                                    objectID, lane_id, tuple(bbox) if bbox is not None else None,
                                    _track_velocity(previous_positions.get(objectID)), frame_count))
                                lane_counts[lane_id] += 1
                                if bbox is not None:
                                    recently_counted_bboxes.append((tuple(bbox), frame_count))
                                recently_counted_positions.append(
                                    (lane_id, int(crossing_point[0]), int(crossing_point[1]), frame_count)
                                )

                                same_vehicle = _register_count(objectID, bbox, frame_count)

                                _note_upstream(objectID, lane_id)
                                if _late_class_frames > 0:
                                    pending_bookings.append((frame_count + _late_class_frames, objectID, lane_id, frame_count, class_name, road_luma.day, same_vehicle))
                                elif _same_vehicle_live(same_vehicle, frame_count):
                                    _merge_count(objectID, lane_id, frame_count)
                                else:
                                    final_class_name = _book_count(objectID, lane_id, frame_count, class_name)
                                del previous_positions[objectID]
                                last_known_lane.pop(objectID, None)

                        debug_emitter.emit_count_decision(
                            frame_count=frame_count,
                            object_id=objectID,
                            lane_id=lane_id,
                            class_name=class_name,
                            final_class_name=final_class_name if accepted_count else class_name,
                            bbox=bbox,
                            centroid=(cx, cy),
                            wheels=((wheels_x, wheels_y) if wheels_x is not None else None),
                            crossing_point=crossing_point,
                            history_len=len(previous_positions.get(objectID, [])),
                            already_counted=False,
                            crossed=crossed,
                            cross_reason=cross_reason,
                            dedup_dominated=dedup_dominated,
                            dedup_layer=dedup_layer,
                            accepted_count=accepted_count,
                            lane_count_after=lane_counts.get(lane_id),
                            total_count_after=sum(lane_counts.values()),
                            disappeared_count=disappeared_count,
                            nearest_recent_bbox=nearest_bbox_diag,
                            nearest_recent_position=nearest_pos_diag,
                        )

                # Prune dedup lists
                recently_counted_bboxes = [(b, f) for b, f in recently_counted_bboxes if frame_count - f <= fps]
                recently_counted_positions = [(l, x, y, f) for l, x, y, f in recently_counted_positions if frame_count - f <= int(fps * 0.5)]
                recently_counted_tracks = [t for t in recently_counted_tracks if frame_count - t[4] <= 2 * fps]

                # Add visualizations if generating output video
                if generate_video_output and video_writer:
                    # Draw detections and tracking
                    for objectID, centroid in objects.items():
                        cx, cy = int(centroid[0]), int(centroid[1])

                        # Find lane for visualization (nearest detection within ±20 px).
                        matched_detection_viz, _, _ = _match_track_to_detection(
                            (cx, cy), detections_map,
                        )
                        bbox = matched_detection_viz[:4] if matched_detection_viz else None
                        wheels_x = wheels_y = None
                        if matched_detection_viz and len(matched_detection_viz) > 6:
                            wheels_x, wheels_y = matched_detection_viz[5], matched_detection_viz[6]
                        lane_id = find_vehicle_lane(cx, cy, wheels_x, wheels_y, lane_polygons_buffered, bbox=bbox)

                        # Draw bounding box and label only when detection is available
                        if (cx, cy) in detections_map:
                            detection_data = detections_map[(cx, cy)]
                            x1, y1, x2, y2 = detection_data[:4]
                            class_name_viz = class_counts_by_id.get(objectID, detection_data[4] if len(detection_data) > 4 else None)
                            # Overlay-only caption: prefer the bin memorised at count time, else
                            # the count's own live axle dict (same source and guard the count
                            # uses, so the video agrees with the report). Feeds cv2.putText only.
                            fhwa_viz, axles_viz = overlay_bin_by_id.get(objectID, (None, None))
                            if fhwa_viz is None and axle_classifier and objectID in max_axle_count_by_id:
                                axles_viz = max_axle_count_by_id[objectID]
                                fhwa_viz = axle_classifier.get_fhwa_class(class_name_viz, axles_viz)
                            class_name_viz = format_display_label(class_name_viz, fhwa_viz, axles_viz)
                            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

                            # Wheel-anchor overlay: red = naive bbox-bottom-center,
                            # cyan = zenith-VP-corrected (only differs when ATR_ZENITH_VP set).
                            if len(detection_data) > 6:
                                wx, wy = detection_data[5], detection_data[6]  # used for lane assignment
                                nx, ny = get_wheels_position_naive((x1, y1, x2, y2))
                                if (nx, ny) != (wx, wy):
                                    cv2.line(frame, (int(nx), int(ny)), (int(wx), int(wy)), (180, 180, 180), 1)
                                    cv2.circle(frame, (int(nx), int(ny)), 4, (0, 0, 255), -1)  # red: naive
                                    cv2.circle(frame, (int(wx), int(wy)), 4, (255, 220, 0), -1)  # cyan: corrected
                                else:
                                    cv2.circle(frame, (int(wx), int(wy)), 3, (255, 0, 0), -1)  # blue: only naive (vp off)

                            label = f'ID {objectID} | L{lane_id}'
                            if class_name_viz:
                                label = f'{class_name_viz} {label}'
                            cv2.putText(frame, label, (int(x1), int(y1) - 10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                    # Draw finish line
                    if finish_line is not None and len(finish_line) == 2:
                        pt1 = tuple(map(int, finish_line[0]))
                        pt2 = tuple(map(int, finish_line[1]))
                        cv2.line(frame, pt1, pt2, (255, 0, 255), 3)

                    # Draw lanes and counts
                    for lane in lanes:
                        pts = np.array(lane["points"], np.int32).reshape((-1, 1, 2))
                        cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 255), thickness=2)
                        cv2.putText(frame, f'L{lane["id"]}: {lane_counts[lane["id"]]}',
                                   (pts[0][0][0], pts[0][0][1] - 8),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                    # Draw total count + algo tag (so the two A/B videos are visually distinguishable)
                    total_count_current = sum(lane_counts.values())
                    cv2.putText(frame, f'Total: {total_count_current}', (20, 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
                    _vp_tag = _ZENITH_VP
                    _algo_tag = f"zenithVP@({int(_vp_tag[0])},{int(_vp_tag[1])})" if _vp_tag else "baseline"
                    cv2.putText(frame, _algo_tag, (20, 70),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 0) if _vp_tag else (0, 0, 255), 2)

                    # Resize frame if needed for compression
                    if width != orig_width or height != orig_height:
                        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

                    # Write frame to output video
                    video_writer.write(frame)

                # Progress tracking (after successful processing)
                frame_count += 1
                frames_processed_total += 1  # Track actual frames processed
                calculate_and_send_progress()

                # Small delay to stabilize tracking (similar to cv2.waitKey in example.py)
                time.sleep(0.001)  # 1ms delay to prevent too rapid processing

            print(f"✅ Completed period {period_idx + 1}/{len(frame_ranges)}")

        print("\n✅ All ATR trim periods processed")

    else:
        # NORMAL MODE: Process entire video (existing logic)
        print("📊 Processing entire ATR video (no trimming)")
        print(f"📊 PROGRESS TRACKING CONFIG:")
        print(f"   └─ Total frames: {total_frames}")
        print(f"   └─ Progress calculation: frame_count / {total_frames}")

        # Process video frames
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            road_luma.update(frame, frame_count)

            # YOLO detection
            if _use_sahi:
                if _sahi_region is None:
                    _sahi_region = derive_lane_region(
                        lane_polygons_buffered, frame.shape[1], frame.shape[0],
                    )
                results = sliced_predict(
                    model, frame, conf_thresh=CONF_THRESHOLD,
                    lane_aware_only=_sahi_region,
                    nms_iou=0.3,
                )
            else:
                results = model.predict(bg_provider.stack(frame, frame_count) if bg_provider else frame, conf=CONF_THRESHOLD, agnostic_nms=AGNOSTIC_NMS, iou=0.5, verbose=False, imgsz=_ATR_IMGSZ if road_luma.day else _ATR_IMGSZ_DARK)
            results = _filter_predictions(results, model.names)
            _flush_bookings(frame_count)
            boxes = results[0].boxes

            input_centroids = []
            input_bboxes = []
            detections_map = {}

            # Only process if there are detections
            if boxes is not None and len(boxes) > 0:
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = model.names[class_id]
                    conf = float(box.conf[0].cpu().numpy())
                    cx, cy = get_centroid((x1, y1, x2, y2))
                    wx, wy = get_wheels_position((x1, y1, x2, y2))
                    input_centroids.append(np.array([cx, cy]))
                    input_bboxes.append((float(x1), float(y1), float(x2), float(y2)))
                    detections_map[(cx, cy)] = (x1, y1, x2, y2, class_name, wx, wy, conf)
                    debug_total_detections += 1

            # Update tracker
            objects = tracker.update(np.array(input_centroids), input_bboxes if input_bboxes else None)
            if OCCL_RECOVER:
                _note_line_cover(detections_map, frame.shape, frame_count)

            # Diagnostic-frame trigger for D1/D2 emission
            is_diag_frame = debug_emitter.is_diagnostic_frame(detections_map, objects)
            if is_diag_frame:
                debug_emitter.emit_frame_detections(
                    frame_count, detections_map, lane_polygons_buffered, tracker, objects,
                )

            # Process tracked objects
            for objectID, centroid in objects.items():
                # F7: skip tracks that didn't match this frame. See trim-mode for full rationale.
                if tracker.disappeared.get(objectID, 0) > 0:
                    if is_diag_frame:
                        debug_emitter.emit_track_match(
                            frame_count=frame_count,
                            object_id=objectID,
                            tracker_centroid=centroid,
                            disappeared_count=tracker.disappeared.get(objectID, 0),
                            matched_detection_index=None,
                            match_distance_px=None,
                            matched_bbox=None,
                            matched_class=None,
                            matched_wheels=None,
                            cached_class=class_counts_by_id.get(objectID),
                            lane_id=last_known_lane.get(objectID),
                            lane_source=None,
                            previous_positions_tail=previous_positions.get(objectID),
                            was_skipped_for_disappeared=True,
                        )
                    continue

                debug_tracked_objects.add(objectID)
                cx, cy = centroid

                # Match track to nearest detection within ±20 px (F8 — order-independent).
                matched_detection, matched_detection_index, match_distance_px = (
                    _match_track_to_detection(centroid, detections_map)
                )
                raw_class = matched_detection[4] if matched_detection else "unknown"
                raw_conf = matched_detection[7] if matched_detection else 0.0

                if matched_detection and objectID not in articulated_subtype_by_id:
                    if raw_class == "articulated_truck" and truck_classifier:
                        articulated_subtype_by_id[objectID] = truck_classifier.classify(
                            frame, matched_detection[:4])
                    elif raw_class == "multi_articulated_truck":
                        articulated_subtype_by_id[objectID] = raw_class

                cached_class = class_counts_by_id.get(objectID)
                if matched_detection:
                    class_name = _update_track_class(
                        objectID, raw_class, raw_conf, class_counts_by_id,
                        class_score_by_id, challenger_run_by_id,
                        articulated_subtype_by_id)
                    _add_area_vote(objectID, raw_class, raw_conf, matched_detection[:4])
                else:
                    class_name = class_counts_by_id.get(objectID, raw_class)

                # Extract wheels and bbox from matched detection
                wheels_x, wheels_y = None, None
                bbox = None
                if matched_detection:
                    bbox = matched_detection[:4]
                    if len(matched_detection) > 6:
                        wheels_x, wheels_y = matched_detection[5], matched_detection[6]
                    _note_track_box(objectID, bbox, frame_count)

                # Detect axles for trucks (accumulate max across frames) - normal mode
                # Sample every 5 frames to reduce computation while maintaining accuracy
                # Note: We do NOT store FHWA suffix in class_counts_by_id here to avoid breaking
                # subsequent axle detection checks. FHWA is computed on-demand for visualization/output.
                if axle_classifier and bbox is not None and frame_count % 5 == 0 and class_name in ("single_unit_truck", "articulated_truck", "multi_articulated_truck"):
                    axle_count = axle_classifier.detect_axles(frame, bbox)
                    if axle_count is not None:
                        current_max = max_axle_count_by_id.get(objectID, 0)
                        max_axle_count_by_id[objectID] = max(current_max, axle_count)
                        history = axle_history_by_id.setdefault(objectID, [])
                        history.append(axle_count)
                        if len(history) > 20:
                            del history[0]

                # Find lane (wheels → centroid → bottom-band → full-bbox fallback)
                lane_id, lane_source = find_vehicle_lane_with_source(
                    cx, cy, wheels_x, wheels_y, lane_polygons_buffered, bbox=bbox,
                )

                # Sticky lane: remember last known lane, use as fallback
                if lane_id is not None:
                    last_known_lane[objectID] = lane_id
                elif objectID in last_known_lane:
                    lane_id = last_known_lane[objectID]
                    lane_source = 'sticky'

                # Initialize position history with bounded size to prevent memory accumulation
                # CRITICAL: Limit to last 10 positions - we only need recent history for line crossing
                if objectID not in previous_positions:
                    previous_positions[objectID] = []

                # Use wheels (bottom-center) for finish line crossing, consistent with lane detection
                crossing_point = (wheels_x, wheels_y) if wheels_x is not None else (cx, cy)
                previous_positions[objectID].append(crossing_point)
                # Keep only last 10 positions to prevent unbounded memory growth
                if len(previous_positions[objectID]) > 10:
                    previous_positions[objectID] = previous_positions[objectID][-10:]

                disappeared_count = tracker.disappeared.get(objectID, 0)

                if is_diag_frame:
                    debug_emitter.emit_track_match(
                        frame_count=frame_count,
                        object_id=objectID,
                        tracker_centroid=(cx, cy),
                        disappeared_count=disappeared_count,
                        matched_detection_index=matched_detection_index,
                        match_distance_px=match_distance_px,
                        matched_bbox=bbox,
                        matched_class=(matched_detection[4] if matched_detection and len(matched_detection) > 4 else None),
                        matched_wheels=((wheels_x, wheels_y) if wheels_x is not None else None),
                        cached_class=cached_class,
                        lane_id=lane_id,
                        lane_source=lane_source,
                        previous_positions_tail=previous_positions.get(objectID),
                        was_skipped_for_disappeared=False,
                    )

                # Check finish line crossing
                if objectID not in counted_ids and lane_id is not None and finish_line is not None:
                    crossed = False
                    cross_reason = None

                    # Primary: bbox intersects finish line (require min 2 frames tracked)
                    if bbox is not None and finish_linestring is not None and len(previous_positions[objectID]) >= 2:
                        bbox_poly = shapely_box(bbox[0], bbox[1], bbox[2], bbox[3])
                        if bbox_poly.intersects(finish_linestring):
                            crossed = True
                            cross_reason = "bbox_intersects_finish_line"

                    # Fallback: point sign-change (when no bbox available)
                    if not crossed and len(previous_positions[objectID]) >= 2:
                        a, b = finish_line
                        prev = previous_positions[objectID][-2]
                        curr = previous_positions[objectID][-1]
                        side_prev = point_side_of_line(prev, a, b)
                        side_curr = point_side_of_line(curr, a, b)
                        if side_prev * side_curr < 0:
                            crossed = True
                            cross_reason = "point_sign_change"

                    if (not crossed and BORN_HOLD and BORN_HOLD_SPEED_H and objectID in born_held and bbox is not None
                            and not _is_born_still(objectID, bbox, frame.shape)):
                        crossed = True
                        cross_reason = "born_moved"

                    if not crossed and OCCL_RECOVER and _occluded_recovery(objectID, bbox, lane_id, frame_count):
                        crossed = True
                        cross_reason = "occluded_recovery"

                    # Pre-compute nearest dedup state for D3 (independent of dominance).
                    nearest_bbox_diag = debug_emitter.compute_nearest_recent_bbox(
                        bbox, recently_counted_bboxes, frame_count, fps,
                    )
                    if bbox is not None:
                        _bbox_h_for_diag = bbox[3] - bbox[1]
                        _dist_threshold_for_diag = max(30, _bbox_h_for_diag * 0.25)
                    else:
                        _dist_threshold_for_diag = 50
                    nearest_pos_diag = debug_emitter.compute_nearest_recent_position(
                        lane_id, cx, cy, recently_counted_positions, frame_count, _dist_threshold_for_diag,
                    )

                    accepted_count = False
                    dedup_dominated = False
                    dedup_layer = None
                    final_class_name = class_name

                    if crossed:
                        gate = _count_gate(objectID, bbox, lane_id, frame.shape, frame_count)
                        if gate:
                            crossed = False
                            cross_reason = f"held_{gate}"

                    if crossed:
                        # Dedup layer 1: bbox overlap (when bbox available)
                        if bbox is not None:
                            current_poly = shapely_box(bbox[0], bbox[1], bbox[2], bbox[3])
                            current_area = current_poly.area
                            for counted_bbox, counted_at in recently_counted_bboxes:
                                if frame_count - counted_at > fps:
                                    continue
                                counted_poly = shapely_box(*counted_bbox)
                                if current_poly.intersects(counted_poly):
                                    overlap = current_poly.intersection(counted_poly).area
                                    min_area = min(current_area, counted_poly.area)
                                    if min_area > 0 and overlap / min_area > 0.5:
                                        dedup_dominated = True
                                        dedup_layer = "bbox_overlap"
                                        break

                        # Dedup layer 2: position-based (same lane only, short window).
                        # Compares the wheels-based crossing_point — same reference
                        # point used by the cross test — instead of the mid-bbox
                        # tracker centroid (overcount.md H4(c)).
                        if not dedup_dominated:
                            time_window = int(fps * 0.5)  # 0.5 second window
                            if bbox is not None:
                                bbox_height = bbox[3] - bbox[1]
                                dist_threshold = max(30, bbox_height * 0.25)
                            else:
                                dist_threshold = 50
                            ref_x, ref_y = crossing_point
                            for prev_lane, prev_cx, prev_cy, counted_at in recently_counted_positions:
                                if frame_count - counted_at > time_window:
                                    continue
                                if prev_lane != lane_id:
                                    continue
                                dist = ((ref_x - prev_cx)**2 + (ref_y - prev_cy)**2) ** 0.5
                                if dist < dist_threshold:
                                    dedup_dominated = True
                                    dedup_layer = "position"
                                    break

                        if (not dedup_dominated and REBIRTH_DEDUP_ENABLED and road_luma.lit
                                and _rebirth_dominated(bbox, lane_id, frame_count, fps,
                                                       recently_counted_tracks, tracker, objectID)):
                            dedup_dominated = True
                            dedup_layer = "rebirth"
                            counted_ids.add(objectID)  # the vehicle just counted; it must not count later either

                        if not dedup_dominated:
                            accepted_count = True
                            counted_ids.add(objectID)
                            recently_counted_tracks.append((
                                objectID, lane_id, tuple(bbox) if bbox is not None else None,
                                _track_velocity(previous_positions.get(objectID)), frame_count))
                            lane_counts[lane_id] += 1
                            if bbox is not None:
                                recently_counted_bboxes.append((tuple(bbox), frame_count))
                            recently_counted_positions.append(
                                (lane_id, int(crossing_point[0]), int(crossing_point[1]), frame_count)
                            )

                            same_vehicle = _register_count(objectID, bbox, frame_count)

                            _note_upstream(objectID, lane_id)
                            if _late_class_frames > 0:
                                pending_bookings.append((frame_count + _late_class_frames, objectID, lane_id, frame_count, class_name, road_luma.day, same_vehicle))
                            elif _same_vehicle_live(same_vehicle, frame_count):
                                _merge_count(objectID, lane_id, frame_count)
                            else:
                                final_class_name = _book_count(objectID, lane_id, frame_count, class_name)
                            del previous_positions[objectID]
                            last_known_lane.pop(objectID, None)

                    debug_emitter.emit_count_decision(
                        frame_count=frame_count,
                        object_id=objectID,
                        lane_id=lane_id,
                        class_name=class_name,
                        final_class_name=final_class_name if accepted_count else class_name,
                        bbox=bbox,
                        centroid=(cx, cy),
                        wheels=((wheels_x, wheels_y) if wheels_x is not None else None),
                        crossing_point=crossing_point,
                        history_len=len(previous_positions.get(objectID, [])),
                        already_counted=False,
                        crossed=crossed,
                        cross_reason=cross_reason,
                        dedup_dominated=dedup_dominated,
                        dedup_layer=dedup_layer,
                        accepted_count=accepted_count,
                        lane_count_after=lane_counts.get(lane_id),
                        total_count_after=sum(lane_counts.values()),
                        disappeared_count=disappeared_count,
                        nearest_recent_bbox=nearest_bbox_diag,
                        nearest_recent_position=nearest_pos_diag,
                    )

            # Prune dedup lists
            recently_counted_bboxes = [(b, f) for b, f in recently_counted_bboxes if frame_count - f <= fps]
            recently_counted_positions = [(l, x, y, f) for l, x, y, f in recently_counted_positions if frame_count - f <= int(fps * 0.5)]
            recently_counted_tracks = [t for t in recently_counted_tracks if frame_count - t[4] <= 2 * fps]

            # Add visualizations if generating output video
            if generate_video_output and video_writer:
                # Draw detections and tracking
                for objectID, centroid in objects.items():
                    cx, cy = int(centroid[0]), int(centroid[1])

                    # Find lane for visualization (nearest detection within ±20 px).
                    matched_detection_viz, _, _ = _match_track_to_detection(
                        (cx, cy), detections_map,
                    )
                    bbox = matched_detection_viz[:4] if matched_detection_viz else None
                    wheels_x = wheels_y = None
                    if matched_detection_viz and len(matched_detection_viz) > 6:
                        wheels_x, wheels_y = matched_detection_viz[5], matched_detection_viz[6]
                    lane_id = find_vehicle_lane(cx, cy, wheels_x, wheels_y, lane_polygons_buffered, bbox=bbox)

                    # Draw bounding box and label only when detection is available
                    if (cx, cy) in detections_map:
                        detection_data = detections_map[(cx, cy)]
                        x1, y1, x2, y2 = detection_data[:4]
                        class_name_viz = class_counts_by_id.get(objectID, detection_data[4] if len(detection_data) > 4 else None)
                        # Overlay-only caption: prefer the bin memorised at count time, else
                        # the count's own live axle dict (same source and guard the count
                        # uses, so the video agrees with the report). Feeds cv2.putText only.
                        fhwa_viz, axles_viz = overlay_bin_by_id.get(objectID, (None, None))
                        if fhwa_viz is None and axle_classifier and objectID in max_axle_count_by_id:
                            axles_viz = max_axle_count_by_id[objectID]
                            fhwa_viz = axle_classifier.get_fhwa_class(class_name_viz, axles_viz)
                        class_name_viz = format_display_label(class_name_viz, fhwa_viz, axles_viz)
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

                        # Wheel-anchor overlay: red = naive, cyan = zenith-VP-corrected.
                        if len(detection_data) > 6:
                            wx, wy = detection_data[5], detection_data[6]
                            nx, ny = get_wheels_position_naive((x1, y1, x2, y2))
                            if (nx, ny) != (wx, wy):
                                cv2.line(frame, (int(nx), int(ny)), (int(wx), int(wy)), (180, 180, 180), 1)
                                cv2.circle(frame, (int(nx), int(ny)), 4, (0, 0, 255), -1)
                                cv2.circle(frame, (int(wx), int(wy)), 4, (255, 220, 0), -1)
                            else:
                                cv2.circle(frame, (int(wx), int(wy)), 3, (255, 0, 0), -1)

                        label = f'ID {objectID} | L{lane_id}'
                        if class_name_viz:
                            label = f'{class_name_viz} {label}'
                        cv2.putText(frame, label, (int(x1), int(y1) - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                # Draw finish line
                if finish_line is not None and len(finish_line) == 2:
                    pt1 = tuple(map(int, finish_line[0]))
                    pt2 = tuple(map(int, finish_line[1]))
                    cv2.line(frame, pt1, pt2, (255, 0, 255), 3)

                # Draw lanes and counts
                for lane in lanes:
                    pts = np.array(lane["points"], np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 255), thickness=2)
                    cv2.putText(frame, f'L{lane["id"]}: {lane_counts[lane["id"]]}',
                               (pts[0][0][0], pts[0][0][1] - 8),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # Draw total count + algo tag
                total_count_current = sum(lane_counts.values())
                cv2.putText(frame, f'Total: {total_count_current}', (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
                _vp_tag = _ZENITH_VP
                _algo_tag = f"zenithVP@({int(_vp_tag[0])},{int(_vp_tag[1])})" if _vp_tag else "baseline"
                cv2.putText(frame, _algo_tag, (20, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 0) if _vp_tag else (0, 0, 255), 2)

                # Resize frame if needed for compression
                if width != orig_width or height != orig_height:
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

                # Write frame to output video
                video_writer.write(frame)

            # Progress tracking (after successful processing)
            frame_count += 1
            frames_processed_total += 1  # Track actual frames processed (same as frame_count in normal mode)
            calculate_and_send_progress()

            # Small delay to stabilize tracking (similar to cv2.waitKey in example.py)
            time.sleep(0.001)  # 1ms delay to prevent too rapid processing

    # Send final 100% progress
    if progress_callback:
        progress_callback({
            "progress": 100,
            "estimatedTimeRemaining": 0
        })
        print(f"✅ ATR Processing complete: {frames_processed_total} frames processed")

    cap.release()
    if video_writer:
        video_writer.release()

    # CRITICAL: Release YOLO model and GPU memory to prevent accumulation
    # RunPod workers are reused, so memory accumulates if not released
    print("🧹 Releasing YOLO model and GPU memory...")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("✅ GPU memory cache cleared")

    _flush_bookings(None)

    # Finalize minute tracking if enabled
    total_duration = None
    if minute_tracker:
        total_duration = minute_tracker.finalize_processing()
    
    # Return results
    total_count = sum(lane_counts.values())
    
    # Debug output
    print(f"[ATR DEBUG] Total detections: {debug_total_detections}")
    print(f"[ATR DEBUG] Unique tracked objects: {len(debug_tracked_objects)}")
    print(f"[ATR DEBUG] Objects counted: {len(counted_ids)}")
    print(f"[ATR DEBUG] Final lane counts: {lane_counts}")
    print(f"[ATR DEBUG] Total count: {total_count}")

    # Overcount-diagnosis summary (gated on ATR_COUNT_DEBUG=1)
    debug_emitter.emit_summary(frames_processed_total)

    # Convert detected_classes from {obj_id: class_name} to {class_name: count}
    class_summary = Counter(detected_classes.values())

    # Convert vehicle_counts_by_lane from defaultdict to regular dict for JSON serialization
    # Structure: {detection_label: {lane_id: count}}
    vehicles_by_class = {class_name: dict(lane_data) for class_name, lane_data in vehicle_counts_by_lane.items()}

    # Create detected_classes summary from raw detection labels
    detected_classes_summary = {}
    for class_name, lane_data in vehicle_counts_by_lane.items():
        detected_classes_summary[class_name] = sum(lane_data.values())

    # Calculate axle detection success rate
    if axle_detection_stats["axle_detection_attempted"] > 0:
        axle_detection_stats["success_rate"] = round(
            axle_detection_stats["axle_detection_successful"] /
            axle_detection_stats["axle_detection_attempted"] * 100, 1
        )
    else:
        axle_detection_stats["success_rate"] = None

    result = {
        "lane_counts": lane_counts,
        "total_count": total_count,
        "study_type": "ATR",
        "detected_classes": detected_classes_summary,  # Raw detection labels with counts
        "vehicles": vehicles_by_class,  # Raw detection labels by lane: {class_name: {lane_id: count}}
        "axle_detection_stats": axle_detection_stats if axle_classifier else None
    }

    if orientation_result:
        result["orientation"] = orientation_result["orientation"]
        result["orientation_confidence"] = orientation_result["confidence"]
        result["orientation_model_used"] = "rear" if orientation_result["orientation"] == "rear" else "front"

    return result