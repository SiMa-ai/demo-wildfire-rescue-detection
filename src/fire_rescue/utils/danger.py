"""Decides, per frame, which people and animals are in or near fire.

Frames are held back `lookahead` frames so each decision can use what happens next in the shot.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np

SCALE = 4
MIN_FLAME_PX = 6
MIN_BLOB_PX = 6
FIRE_WINDOW = 12
VOTE_FRAMES = 18
MIN_SHOWN = 3
FULL_FRAME = 0.9
FULL_FRAME_SCORE = 0.7
WIDE = 2.0
WIDE_SCORE = 0.4
EDGE_PX = 8
RELEASE = 12
BACKFILL = 6
GROUP_GAP = 0.25
RECENT_FIRE_S = 3.0
GLOW = 0.01
CUT_DISTANCE = 0.35
CUT_PIXEL_DIFF = 35
CLOSEUP = 0.45
SCENE_FIRE = 0.003
BURNING = 0.004
DILATE = np.ones((5, 5), np.uint8)


@dataclass(frozen=True)
class Verdict:
    track_id: int
    label: str
    box: tuple[float, float, float, float]
    in_fire: bool


@dataclass
class Decided:
    index: int
    frame: object
    pts_ns: int
    beings: list[Verdict]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_gap(a, b) -> float:
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return (dx * dx + dy * dy) ** 0.5


def plausible(box: dict, label: str, width: int, height: int) -> bool:
    """Rejects low-score look-alikes: smoke filling the frame as an animal, a parachute as a wide person."""
    w, h = box["x2"] - box["x1"], box["y2"] - box["y1"]
    if label != "person" and box["score"] < FULL_FRAME_SCORE and w >= FULL_FRAME * width and h >= FULL_FRAME * height:
        return False
    cut = (box["x1"] <= EDGE_PX or box["y1"] <= EDGE_PX
           or box["x2"] >= width - EDGE_PX or box["y2"] >= height - EDGE_PX)
    return not (w >= WIDE * h and box["score"] < WIDE_SCORE and not cut)


def flame_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red_minus_blue = cv2.subtract(cv2.extractChannel(bgr, 2), cv2.extractChannel(bgr, 0))
    orange = cv2.bitwise_and(cv2.inRange(hsv, (0, 90, 190), (35, 255, 255)), cv2.inRange(red_minus_blue, 90, 255))
    core = cv2.bitwise_and(cv2.inRange(hsv, (0, 0, 245), (180, 80, 255)), cv2.dilate(orange, DILATE))
    return cv2.bitwise_or(orange, core)


def glow_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red_minus_blue = cv2.subtract(cv2.extractChannel(bgr, 2), cv2.extractChannel(bgr, 0))
    return cv2.bitwise_and(cv2.inRange(hsv, (8, 80, 150), (30, 255, 255)), cv2.inRange(red_minus_blue, 60, 255))


def blank_boxes(mask, boxes) -> None:
    for b in boxes:
        cv2.rectangle(mask, (int(b["x1"]) // SCALE, int(b["y1"]) // SCALE),
                      (int(b["x2"]) // SCALE, int(b["y2"]) // SCALE), 0, cv2.FILLED)


class SceneCuts:
    def __init__(self) -> None:
        self.hist = None
        self.gray = None

    def __call__(self, frame) -> bool:
        small = cv2.resize(frame, (160, 90))
        hist = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        gray = cv2.resize(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (64, 36))
        prev_hist, prev_gray, self.hist, self.gray = self.hist, self.gray, hist, gray
        if prev_hist is None:
            return False
        return (cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > CUT_DISTANCE
                or cv2.mean(cv2.absdiff(prev_gray, gray))[0] > CUT_PIXEL_DIFF)


class DangerJudge:
    def __init__(self, fps: float, height: int, near_distance: float, lookahead_s: float) -> None:
        self.height = height
        self.near_distance = near_distance
        self.recent_frames = max(1, round(RECENT_FIRE_S * fps))
        self.lookahead = max(VOTE_FRAMES, round(lookahead_s * fps))
        self.shot = 0
        self.fire_seen: deque[bool] = deque(maxlen=FIRE_WINDOW)
        self.pending: deque[dict] = deque()
        self.info: dict[int, dict] = {}
        self.near_log: dict[tuple[int, int], dict[int, tuple[bool, bool]]] = {}
        self.backfilled: Counter = Counter()
        self.held: dict[tuple[int, int], tuple[bool, int]] = {}

    def new_shot(self) -> None:
        self.shot += 1
        self.fire_seen.clear()

    def flames(self, frame, living, fire_boxes):
        """Flame pixels at 1/SCALE size outside people, and whether a fire box really holds flames."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (w // SCALE, h // SCALE), interpolation=cv2.INTER_NEAREST)
        flames = flame_mask(small)
        blank_boxes(flames, living)
        confirmed = False
        for b in fire_boxes:
            roi = flames[int(b["y1"]) // SCALE:-(-int(b["y2"]) // SCALE), int(b["x1"]) // SCALE:-(-int(b["x2"]) // SCALE)]
            if roi.size and cv2.countNonZero(roi) >= max(4, 0.02 * roi.size):
                confirmed = True
                break
        self.fire_seen.append(confirmed)
        glow = glow_mask(small)
        outside = np.full(glow.shape, 255, np.uint8)
        blank_boxes(outside, living)
        free = cv2.countNonZero(outside)
        glow_share = cv2.countNonZero(cv2.bitwise_and(glow, outside)) / free if free > glow.size * 0.03 else None
        if not any(self.fire_seen):
            return None, confirmed, glow_share
        count, labels, stats, _ = cv2.connectedComponentsWithStats(flames, connectivity=8)
        tiny = np.nonzero(stats[1:, cv2.CC_STAT_AREA] < MIN_BLOB_PX)[0] + 1
        if len(tiny):
            flames[np.isin(labels, tiny)] = 0
        return flames, confirmed, glow_share

    def near_flames(self, box, flames) -> bool:
        if flames is None:
            return False
        h, w = flames.shape
        margin = self.near_distance * (box[3] - box[1])
        x1, x2 = max(0, int((box[0] - margin) / SCALE)), min(w, int((box[2] + margin) / SCALE) + 1)
        y1, y2 = max(0, int((box[1] - margin) / SCALE)), min(h, int((box[3] + margin) / SCALE) + 1)
        return y2 > y1 and x2 > x1 and cv2.countNonZero(flames[y1:y2, x1:x2]) >= MIN_FLAME_PX

    def add(self, index: int, frame, pts_ns: int, living: list[dict], fire_boxes: list[dict],
            tracks: list[tuple[int, str, tuple]], detections: list[tuple]) -> list[Decided]:
        """tracks: (track_id, label, box) from the tracker; detections: every box, confirmed or not."""
        flames, confirmed, glow = self.flames(frame, living, fire_boxes)
        scene_fire = cv2.countNonZero(flames) / flames.size if flames is not None else 0.0
        self.info[index] = {"shot": self.shot, "confirmed": confirmed, "scene_fire": scene_fire, "glow": glow}
        for track_id, _label, box in tracks:
            closeup = box[3] - box[1] >= CLOSEUP * self.height
            self.near_log.setdefault((self.shot, track_id), {})[index] = (self.near_flames(box, flames), closeup)
        self.pending.append({"index": index, "shot": self.shot, "frame": frame, "pts_ns": pts_ns,
                             "beings": list(tracks), "detections": detections, "backfilled": False})
        if len(self.pending) > BACKFILL:
            entry = self.pending[-BACKFILL - 1]
            self.backfill(entry, list(self.pending)[-BACKFILL:])
        out = []
        while len(self.pending) > self.lookahead:
            out.append(self.decide(self.pending.popleft()))
        self.forget(index)
        return out

    def flush(self) -> list[Decided]:
        out = []
        while self.pending:
            out.append(self.decide(self.pending.popleft()))
        return out

    def backfill(self, entry: dict, later: list[dict]) -> None:
        """Draws a shot's first detections as the track they become a few frames later."""
        entry["backfilled"] = True
        known = [b for _t, _l, b in entry["beings"]]
        for box in entry["detections"]:
            if any(iou(box, k) > 0.5 for k in known):
                continue
            for other in later:
                if other["shot"] != entry["shot"]:
                    break
                match = next((t for t in other["beings"] if iou(box, t[2]) > 0.5), None)
                if match:
                    entry["beings"].append((match[0], match[1], box))
                    self.backfilled[(entry["shot"], match[0])] += 1
                    known.append(box)
                    break

    def fire_between(self, lo: int, hi: int, shot: int | None) -> bool:
        return any(self.info[i]["confirmed"] for i in range(lo, hi + 1)
                   if i in self.info and (shot is None or self.info[i]["shot"] == shot))

    def vote(self, local: bool, closeup: bool, info: dict, fire_now: bool, recent_fire: bool) -> bool:
        if local or info["scene_fire"] >= BURNING:
            return True
        if not closeup:
            return False
        glow = info["glow"]
        return info["scene_fire"] >= SCENE_FIRE or fire_now or (recent_fire and (glow is None or glow >= GLOW))

    def decide(self, entry: dict) -> Decided:
        if not entry["backfilled"]:
            self.backfill(entry, list(self.pending)[:BACKFILL])
        index, shot = entry["index"], entry["shot"]
        beings = [b for b in entry["beings"]
                  if len(self.near_log.get((shot, b[0]), ())) + self.backfilled[(shot, b[0])] >= MIN_SHOWN]
        shot_fire = self.fire_between(index - 4 * self.recent_frames, index + self.lookahead, shot)
        # Close-ups cut in from a fire scene: only when their own shot shows no fire.
        recent_fire = not shot_fire and self.fire_between(index - self.recent_frames, index + VOTE_FRAMES, None)
        fire_now: dict[int, bool] = {}
        red = []
        for track_id, _label, _box in beings:
            log = self.near_log.get((shot, track_id), {})
            votes = []
            for i, (local, closeup) in log.items():
                if abs(i - index) > VOTE_FRAMES:
                    continue
                if closeup and i not in fire_now:
                    fire_now[i] = self.fire_between(i - VOTE_FRAMES, i + VOTE_FRAMES, shot)
                votes.append(self.vote(local, closeup, self.info[i], closeup and fire_now[i], recent_fire))
            red.append(sum(votes) * 2 > len(votes))
        changed = True
        while changed:
            changed = False
            for a, (_ta, _la, box_a) in enumerate(beings):
                if red[a]:
                    continue
                for b, (_tb, _lb, box_b) in enumerate(beings):
                    gap = GROUP_GAP * min(box_a[3] - box_a[1], box_b[3] - box_b[1])
                    if red[b] and box_gap(box_a, box_b) <= gap:
                        red[a] = changed = True
                        break
        verdicts = []
        for (track_id, label, box), is_red in zip(beings, red):
            key = (shot, track_id)
            was_red, green_run = self.held.get(key, (False, 0))
            if is_red:
                self.held[key] = (True, 0)
            elif was_red and green_run + 1 < RELEASE:
                self.held[key] = (True, green_run + 1)
                is_red = True
            else:
                self.held[key] = (False, 0)
            verdicts.append(Verdict(track_id, label, tuple(box), is_red))
        return Decided(index, entry["frame"], entry["pts_ns"], verdicts)

    def forget(self, index: int) -> None:
        oldest_shot = self.pending[0]["shot"] if self.pending else self.shot
        for table in (self.near_log, self.held, self.backfilled):
            for key in [k for k in table if k[0] < oldest_shot]:
                del table[key]
        for key in [k for k in self.info if k < index - self.lookahead - 5 * self.recent_frames]:
            del self.info[key]
