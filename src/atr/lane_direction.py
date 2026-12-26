"""Travel direction per lane for the ATR direction gate."""
from collections import deque

VOTE_WINDOW = 200      # tracks
VOTE_MIN = 5
VOTE_MARGIN = 1 / 3    # net share of votes one way before the lane has a direction
VOTE_MIN_COS = 0.7     # motion within ~45 degrees of the lane axis


def lane_axis(points):
    """Unit vector along the lane polygon's longest edge."""
    best, axis = 0.0, None
    for (x0, y0), (x1, y1) in zip(points, list(points[1:]) + [points[0]]):
        n = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        if n > best:
            best, axis = n, ((x1 - x0) / n, (y1 - y0) / n)
    return axis


class LaneDirection:
    """Which way traffic runs along each lane, by majority of tracks.

    Every track votes once, including the ones held as oncoming. Learning only from tracks the gate
    let through made an error permanent: on Test 8 a night queue reversed one lane at 18:11 and the
    gate held most of its traffic for the next 15 h (round 2026-12-20).

    Daylight votes decide. After dark, headlights from the far roadway can outnumber a lane's own
    traffic (I-695 1015: 31 of 33 votes right by day, about 5 of 42 at dusk), so a lane that has
    learned by day keeps that direction all night; only a lane with no daylight votes learns at night.
    """

    def __init__(self, lane_points):
        self._axis = {lane: lane_axis(points) for lane, points in lane_points.items()}
        self._votes = {lane: deque(maxlen=VOTE_WINDOW) for lane in lane_points}
        self._voted = {}  # track -> last frame seen
        self._by_day = set()  # lanes whose votes are daylight votes

    def sign(self, lane_id):
        """+1 / -1 along the lane axis, 0 while the lane has no clear direction."""
        votes = self._votes.get(lane_id, ())
        if len(votes) < VOTE_MIN:
            return 0
        share = sum(votes) / len(votes)
        return 0 if abs(share) < VOTE_MARGIN else (1 if share > 0 else -1)

    def is_against(self, object_id, lane_id, dx, dy, frame, day=True):
        """Judge this motion against the lane's direction, then let the track vote if it has not yet."""
        axis = self._axis.get(lane_id)
        n = (dx * dx + dy * dy) ** 0.5
        if axis is None or n == 0:
            return False
        along = (dx * axis[0] + dy * axis[1]) / n
        against = along * self.sign(lane_id) < 0
        if object_id not in self._voted and abs(along) >= VOTE_MIN_COS:
            self._vote(lane_id, 1 if along > 0 else -1, day)
            self._voted[object_id] = frame
        elif object_id in self._voted:
            self._voted[object_id] = frame
        return against

    def travel(self, lane_id, start, end):
        """Distance from start to end along the lane axis, either way."""
        axis = self._axis.get(lane_id)
        if axis is None:
            return float("inf")
        return abs((end[0] - start[0]) * axis[0] + (end[1] - start[1]) * axis[1])

    def _vote(self, lane_id, way, day):
        if day and lane_id not in self._by_day:
            self._by_day.add(lane_id)
            self._votes[lane_id].clear()
        if day or lane_id not in self._by_day:
            self._votes[lane_id].append(way)

    def forget_before(self, frame):
        for oid in [o for o, f in self._voted.items() if f < frame]:
            del self._voted[oid]
