"""Movements the line logic saw only half of, recovered once the whole video has been counted.

Round 2026-12-12 (proc-iter-tmc/r1212, variant C8). A track that entered and was never attributed a
movement is usually a vehicle whose other half the detector lost: sun glare, dawn, unlit night. Three
steps, in this order, on the minute rows before they are sent:

1. Birth recovery: an outbound one-line track born mid-scene (>= 1.5 s long, moving) is carried back
   one second along its own heading; the entry line that path crosses is its origin.
2. Fragment pairing: an inbound one-line track that dies is joined to an outbound one-line track born
   within 2.5 s near its extrapolated position.
3. Estimate: every remaining long, parentless, non-duplicate one-line track is spread over its leg's
   observed movement split.

Steps 1 and 3 run only where the video's own numbers say detection collapsed: births >= 2% and
estimable fragments >= 3% of filed vehicles. On clean daytime video both stay near 0-2.5%, so nothing
changes there. Measured on 35 hand-counted site-hours (turn accuracy per 15-min bin): design
90.51 -> 91.63, held out 92.81 -> 94.72, unlit night 60.9 -> 82.1, worst single site -0.1.

A birth-recovered track is not withheld from steps 2-3. Withholding it was measured too: the glare and
dawn hours lose 5 points (DE 26 1043 71.0 -> 65.3), so the overlap offsets what those videos still miss.
"""
import bisect
import math
from collections import Counter, deque

from utils.minute_tracker import recompute_totals

LEGS = ("NORTH", "SOUTH", "EAST", "WEST")
_EMPTY_TURNS = ("left", "right", "straight", "u-turn")

BIRTH_GATE = 0.02
ESTIMATE_GATE = 0.03
MIN_DUR_S = 1.5
BIRTH_REACH_S = 1.0
BIRTH_MIN_SPEED_PX = 1.0
PAIR_GAP_S = 2.5
PAIR_RADIUS_PX = 100.0
DUP_SECS = 1.5
DUP_PX = 80.0
PARENT_SECS = 2.0
PARENT_PX = 100.0
DIRECTION_DEADBAND_PX = 3.0


class _Track:
    __slots__ = ("first", "head", "n", "ring", "last", "tail", "cross", "inb")

    def __init__(self, ring_len):
        self.n = 0
        self.ring = deque(maxlen=ring_len)
        self.cross = []
        self.inb = None
        self.tail = None


class TrackHistory:
    """Per-track summary of every process_single_detection call, bounded in memory.

    Keeps exactly what the recovery reads: the first point and the end of the first velocity segment
    (births), the last point and the start of the last velocity segment (pairing), the point at each
    crossing, and the two points that decide whether the first crossing was inbound.
    """

    def __init__(self, fps):
        self.fps = fps or 15.0
        self.seg = max(2, int(0.4 * self.fps))
        self.win = max(3, int(0.6 * self.fps))
        self._ring_len = max(self.seg, self.win + 1)
        self._live = {}
        self._done = {}
        self._ends = {}

    def observe(self, tid, frame, cx, cy, wx, wy, w, h):
        t = self._live.get(tid)
        if t is None:
            t = self._done.pop(tid, None) or _Track(self._ring_len)
            if t.ring is None:
                t.ring = deque(maxlen=self._ring_len)
            self._live[tid] = t
        if t.n == 0:
            t.first = (frame, cx, cy, wx, wy)
        t.n += 1
        if t.n <= self.seg:
            t.head = (frame, wx, wy)
        t.ring.append((frame, cx, cy))
        t.last = (frame, cx, cy, w, h)
        if t.inb is not None and t.inb[0] <= frame <= t.inb[0] + self.win:
            t.inb[2] = (cx, cy)

    def crossed(self, tid, frame, cx, cy):
        """The call at `frame` added a crossing; the lab records one frame per such call."""
        t = self._live[tid]
        t.cross.append((frame, cx, cy))
        if t.inb is None:
            before = next(p for p in t.ring if p[0] >= frame - self.win)
            t.inb = [frame, (before[1], before[2]), (cx, cy)]

    def settle(self, frame):
        """Freeze tracks unseen for long enough that the tracker cannot revive them."""
        horizon = frame - max(300, int(6 * self.fps))
        for tid in [t for t, tr in self._live.items() if tr.last[0] < horizon]:
            tr = self._live.pop(tid)
            self._freeze(tid, tr)

    def _freeze(self, tid, tr):
        self._ends[tid] = tr.last[:3]
        if tr.cross:
            k = min(self.seg, len(tr.ring))
            tr.tail = tr.ring[len(tr.ring) - k]
            tr.ring = None
            self._done[tid] = tr

    def finish(self):
        for tid, tr in list(self._live.items()):
            self._freeze(tid, tr)
        self._live.clear()

    def track(self, tid):
        return self._done.get(tid)

    def ends(self):
        return sorted(((f, x, y, tid) for tid, (f, x, y) in self._ends.items()), key=lambda e: e[:3])

    def inbound(self, tid, center):
        """+1 moving toward the intersection centre at its first crossing, -1 away, 0 unknown."""
        t = self._done.get(tid)
        if t is None or t.inb is None or center is None:
            return 0
        _f, (x0, y0), (x1, y1) = t.inb
        d0 = math.hypot(x0 - center[0], y0 - center[1])
        d1 = math.hypot(x1 - center[0], y1 - center[1])
        if abs(d1 - d0) < DIRECTION_DEADBAND_PX:
            return 0
        return 1 if d1 < d0 else -1


class _Scene:
    """What the three steps share: observed splits, filed crossings, and the one-line tracks."""

    def __init__(self, history, turn_types_by_id, crossing_timestamps, entry_counted_ids, filed,
                 classify_turn, center):
        self.h = history
        self.fps = history.fps
        self.center = center
        self._classify = classify_turn
        self.by_origin, self.by_dest = {}, {}
        for _frame, _vid, _cls, origin, turn in filed:
            self.by_origin.setdefault(origin, Counter())[turn] += 1
            dest = self.dest_of(origin, turn)
            if dest:
                self.by_dest.setdefault(dest, Counter())[origin] += 1
        self._filed_cross = {}
        for vid in turn_types_by_id:
            t = history.track(vid)
            for (line, _ts), (fr, x, y) in zip(crossing_timestamps.get(vid, ()), t.cross if t else ()):
                self._filed_cross.setdefault(line.upper(), []).append((fr, x, y))
        for pts in self._filed_cross.values():
            pts.sort()
        self.unattributed = []
        for vid in entry_counted_ids:
            if vid in turn_types_by_id:
                continue
            ts = crossing_timestamps.get(vid) or []
            t = history.track(vid)
            if ts and t and t.cross:
                self.unattributed.append((vid, [c[0].upper() for c in ts], t))

    def turn_of(self, origin, dest):
        turn = self._classify([(origin, 0.0), (dest, 1.0)])
        return turn if turn in _EMPTY_TURNS else None

    def dest_of(self, origin, turn):
        for leg in LEGS:
            if leg != origin and self.turn_of(origin, leg) == turn:
                return leg
        return origin if turn == "u-turn" else None

    def near_filed_crossing(self, line, frame, x, y):
        pts = self._filed_cross.get(line, ())
        lim = DUP_SECS * self.fps
        lo = bisect.bisect_left(pts, (frame - lim, -math.inf, -math.inf))
        for fr, fx, fy in pts[lo:]:
            if fr > frame + lim:
                break
            if (fx - x) ** 2 + (fy - y) ** 2 <= DUP_PX * DUP_PX:
                return True
        return False


def _class_of(vid, detected_classes, class_counts_by_id):
    return detected_classes.get(vid) or class_counts_by_id.get(vid, "car")


def _births(scene, lines, polyline_crosses, detected_classes, class_counts_by_id):
    fps = scene.fps
    out = []
    for vid, legs, t in scene.unattributed:
        if len(legs) != 1 or scene.h.inbound(vid, scene.center) >= 0:
            continue
        if (t.last[0] - t.first[0]) / fps < MIN_DUR_S:
            continue
        df = max(1, t.head[0] - t.first[0])
        vx, vy = (t.head[1] - t.first[3]) / df, (t.head[2] - t.first[4]) / df
        if math.hypot(vx, vy) < BIRTH_MIN_SPEED_PX:
            continue
        start = (t.first[3], t.first[4])
        tail = (start[0] - vx * BIRTH_REACH_S * fps, start[1] - vy * BIRTH_REACH_S * fps)
        exit_line = legs[0]
        frame, x, y = t.cross[0]
        for line in lines:
            if line["name"] == exit_line or not polyline_crosses(tail, start, line["segments"]):
                continue
            turn = scene.turn_of(line["name"], exit_line)
            if turn is None or scene.near_filed_crossing(exit_line, frame, x, y):
                break
            out.append((frame, vid, _class_of(vid, detected_classes, class_counts_by_id), line["name"], turn))
            break
    return out


def _singles(scene):
    out = []
    for vid, legs, t in scene.unattributed:
        if len(legs) != 1:
            continue
        frame, x, y = t.cross[0]
        out.append(dict(vid=vid, line=legs[0], fr=frame, t=t,
                        dir=scene.h.inbound(vid, scene.center),
                        dup=scene.near_filed_crossing(legs[0], frame, x, y)))
    return out


def _pairs(scene, singles, detected_classes, class_counts_by_id):
    fps = scene.fps
    ins = [s for s in singles if s["dir"] > 0 and not s["dup"]]
    outs = sorted([s for s in singles if s["dir"] < 0 and not s["dup"]], key=lambda s: s["t"].first[0])
    out_start = [s["t"].first[0] for s in outs]
    cand = []
    for a in ins:
        e, s0 = a["t"].last, a["t"].tail
        df = max(1, e[0] - s0[0])
        vx, vy = (e[1] - s0[1]) / df, (e[2] - s0[2]) / df
        size = max(30.0, math.hypot(e[3], e[4])) if e[3] else 60.0
        lo = bisect.bisect_left(out_start, e[0] - int(0.3 * fps))
        hi = bisect.bisect_right(out_start, e[0] + PAIR_GAP_S * fps)
        for b in outs[lo:hi]:
            if b["line"] == a["line"] or scene.turn_of(a["line"], b["line"]) is None:
                continue
            b0 = b["t"].first
            dt = max(b0[0] - e[0], 0)
            d = math.hypot(b0[1] - (e[1] + vx * dt), b0[2] - (e[2] + vy * dt))
            if d <= max(PAIR_RADIUS_PX, 1.2 * size):
                cand.append((d, a, b))
    cand.sort(key=lambda c: c[0])
    used, adds = set(), []
    for _d, a, b in cand:
        if a["vid"] in used or b["vid"] in used:
            continue
        used.update((a["vid"], b["vid"]))
        adds.append((b["fr"], _class_of(a["vid"], detected_classes, class_counts_by_id),
                     a["line"], scene.turn_of(a["line"], b["line"]), 1.0))
    return adds, used


def _estimate(scene, singles, used, detected_classes, class_counts_by_id):
    fps = scene.fps
    ends = scene.h.ends()
    end_frames = [e[0] for e in ends]
    adds = []
    for s in singles:
        if s["vid"] in used or s["dup"] or s["dir"] == 0:
            continue
        t = s["t"]
        if (t.last[0] - t.first[0]) / fps < MIN_DUR_S:
            continue
        b0 = t.first
        lo = bisect.bisect_left(end_frames, b0[0] - PARENT_SECS * fps)
        hi = bisect.bisect_right(end_frames, b0[0])
        if any(tid != s["vid"] and math.hypot(x - b0[1], y - b0[2]) < PARENT_PX for _f, x, y, tid in ends[lo:hi]):
            continue
        cls = _class_of(s["vid"], detected_classes, class_counts_by_id)
        leg = s["line"]
        if s["dir"] > 0:
            split = scene.by_origin.get(leg) or {}
            total = sum(split.values())
            adds.extend((s["fr"], cls, leg, turn, n / total) for turn, n in split.items())
        else:
            split = scene.by_dest.get(leg) or {}
            total = sum(split.values())
            adds.extend((s["fr"], cls, origin, scene.turn_of(origin, leg), n / total) for origin, n in split.items())
    return adds


def _place(minute_tracker, adds):
    """Weighted movements -> whole vehicles in minute rows (largest remainder over the global total).

    Returns {(class, origin, turn): vehicles placed}.
    """
    acc = Counter()
    for frame, cls, origin, turn, weight in adds:
        if weight > 0 and turn:
            acc[(minute_tracker.calculate_minute_from_frame(frame), cls, origin, turn)] += weight
    target = int(round(sum(acc.values())))
    placed = Counter()
    if target <= 0:
        return placed
    keys = sorted(acc)
    whole = {k: int(acc[k]) for k in keys}
    for k in sorted(keys, key=lambda k: -(acc[k] - whole[k]))[:max(0, target - sum(whole.values()))]:
        whole[k] += 1
    for (minute, cls, origin, turn), n in whole.items():
        if n <= 0:
            continue
        row = minute_tracker.minute_data.setdefault(minute, {"vehicles": {}, "frame_range": {"start": 0, "end": 0}})
        vehicles = row.setdefault("vehicles", {})
        legs = vehicles.setdefault(cls, {leg: dict.fromkeys(_EMPTY_TURNS, 0) for leg in LEGS})
        legs.setdefault(origin, dict.fromkeys(_EMPTY_TURNS, 0))
        legs[origin][turn] = legs[origin].get(turn, 0) + n
        recompute_totals(vehicles)
        placed[(cls, origin, turn)] += n
    return placed


def recover_unattributed(history, minute_tracker, entry_counted_ids, turn_types_by_id, crossing_timestamps,
                         detected_classes, class_counts_by_id, lines, filed, classify_turn, polyline_crosses,
                         center):
    """Apply the three steps to `minute_tracker`'s buffered rows. `filed` lists every vehicle the
    minute tracker received as (frame, id, class, origin, turn). Returns the placements for the
    video-level view and the counts the results payload reports."""
    history.finish()
    scene = _Scene(history, turn_types_by_id, crossing_timestamps, entry_counted_ids, filed,
                   classify_turn, center)
    placed = Counter()
    births = _births(scene, lines, polyline_crosses, detected_classes, class_counts_by_id)
    filed_total = minute_tracker.observed_total()
    birth_ratio = len(births) / filed_total if filed_total else 0.0
    if birth_ratio >= BIRTH_GATE:
        for frame, vid, cls, origin, turn in births:
            minute_tracker.process_vehicle_detection(frame, vid, cls, origin, turn)
            placed[(cls, origin, turn)] += 1
    observed = minute_tracker.observed_total()
    singles = _singles(scene)
    pair_adds, used = _pairs(scene, singles, detected_classes, class_counts_by_id)
    estimate_adds = _estimate(scene, singles, used, detected_classes, class_counts_by_id)
    eligible = int(round(sum(a[-1] for a in pair_adds + estimate_adds))) - len(pair_adds)
    estimate_ratio = eligible / observed if observed else 0.0
    estimate_on = estimate_ratio >= ESTIMATE_GATE
    step3 = _place(minute_tracker, pair_adds + (estimate_adds if estimate_on else []))
    placed.update(step3)
    stats = {
        "birth_recoveries": len(births) if birth_ratio >= BIRTH_GATE else 0,
        "birth_ratio": round(birth_ratio, 4),
        "paired_fragments": len(pair_adds),
        "estimate_ratio": round(estimate_ratio, 4),
        "estimated_vehicles": sum(step3.values()) - len(pair_adds) if estimate_on else 0,
        "estimate_applied": estimate_on,
    }
    print(f"🧩 Unattributed recovery: births {len(births)} ({birth_ratio:.1%}, "
          f"{'applied' if birth_ratio >= BIRTH_GATE else f'below {BIRTH_GATE:.0%}'}), "
          f"pairs {len(pair_adds)}, estimate {eligible} eligible ({estimate_ratio:.1%}, "
          f"{'applied' if estimate_on else f'below {ESTIMATE_GATE:.0%}'})")
    return placed, stats
