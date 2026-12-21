"""Unit tests for the wildfire rescue detector (Python). Host-only: no model, device or network.

Needs numpy, opencv-python and PyYAML; pyneat is not required (main.py imports it lazily).
"""

from __future__ import annotations

import importlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("yaml")

from tests.utils.config_cases import load_example_main, write_config  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MAIN_PY = REPO_ROOT / "src" / "fire_rescue" / "main.py"
CONFIG = REPO_ROOT / "configs" / "config.yaml"
COMMON = REPO_ROOT / "models"  # label files live next to the compiled models

main_module = load_example_main(MAIN_PY.parent, "yolo26_fire_rescue_main")
danger = importlib.import_module("utils.danger")
cv2 = importlib.import_module("cv2")
main_module.cv2 = cv2

pytestmark = pytest.mark.unit

BASE = {
    "models": {
        "life": {"path": "models/life_mpk.tar.gz", "labels": str(COMMON / "coco_labels.txt"),
                 "classes": ["person", "dog", "horse"]},
        "hazard": {"path": "models/hazard_mpk.tar.gz", "labels": str(COMMON / "dfire_labels.txt")},
    },
    "source": {"type": "video_file", "video_path": "assets/clip.mp4", "loop": False,
               "rtsp": {"url": "", "codec": "h264", "tcp": True, "latency_ms": 200}},
    "detection": {"life_score_threshold": 0.3, "hazard_score_threshold": 0.15, "nms_iou": 0.6, "max_detections": 100},
    "tracking": {"high_score_threshold": 0.4, "match_iou_threshold": 0.2, "max_center_distance": 1.5,
                 "max_missing_frames": 15, "min_confirmed_hits": 3},
    "danger": {"near_distance": 0.75, "lookahead_s": 3.0},
    "output": {"dir": "output/unit-test", "save_every": 0,
               "insight": {"host": "127.0.0.1", "channel": 0, "video_port": 9000, "metadata_port": 9100,
                           "bitrate_kbps": 4000}},
    "runtime": {"frames": 0, "realtime": True, "profile": False},
}

WIDTH, HEIGHT = 640, 360
FLAME = (330, 200, 350, 220)
NEAR = (270, 200, 300, 260)
GROUPED = (230, 200, 265, 260)
FAR = (20, 40, 50, 100)


def load(tmp_path: Path, *overrides):
    return main_module.load_app_config(write_config(tmp_path, BASE, overrides))


def run_main(*args):
    return subprocess.run([sys.executable, str(MAIN_PY), *args], capture_output=True, text=True, timeout=60,
                          check=False)


def scene(flames: bool):
    frame = np.full((HEIGHT, WIDTH, 3), 80, np.uint8)
    if flames:
        x1, y1, x2, y2 = FLAME
        frame[y1:y2, x1:x2] = (0, 140, 255)
    return frame


def box(b, score=0.8, class_id=0):
    return {"x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3]), "score": score,
            "class_id": class_id}


def judge_run(frames: int, flames_until: int, tracks_for) -> dict[int, dict[int, bool]]:
    """Feeds synthetic frames and returns {frame: {track_id: in_fire}}."""
    judge = danger.DangerJudge(fps=10.0, height=HEIGHT, near_distance=0.75, lookahead_s=1.0)
    decided = []
    for index in range(frames):
        flames = index < flames_until
        tracks = tracks_for(index)
        living = [box(t[2]) for t in tracks]
        fire_boxes = [box(FLAME, 0.9, 1)] if flames else []
        decided += judge.add(index, scene(flames), index, living, fire_boxes, tracks, [t[2] for t in tracks])
    decided += judge.flush()
    assert [d.index for d in decided] == list(range(frames))
    return {d.index: {v.track_id: v.in_fire for v in d.beings} for d in decided}


def test_packaged_config_names_the_documented_models_and_clip():
    import yaml

    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert raw["models"]["life"]["path"] == "models/yolo26m_w8a8_mpk.tar.gz"
    assert raw["models"]["hazard"]["path"] == "models/yolo26n_dfire_w8a8_mpk.tar.gz"
    assert raw["source"]["video_path"] == "assets/samples/demo_wildfire_rescue_detection_input.mp4"
    for key in ("path", "labels"):
        assert (REPO_ROOT / raw["models"]["life"][key]).is_file()
        assert (REPO_ROOT / raw["models"]["hazard"][key]).is_file()
    assert (REPO_ROOT / raw["source"]["video_path"]).is_file()
    with pytest.raises(ValueError, match="output.insight.host"):
        main_module.load_app_config(CONFIG)


def test_packaged_labels_name_the_classes_the_app_uses():
    import yaml

    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    labels = main_module.load_labels(COMMON / "coco_labels.txt")
    ids = main_module.class_ids(labels, raw["models"]["life"]["classes"], "models.life.classes")
    assert labels.index("person") in ids and len(ids) == 11
    assert main_module.class_ids(main_module.load_labels(COMMON / "dfire_labels.txt"), ("fire",), "x") == {1}


def test_valid_config_loads(tmp_path):
    cfg = load(tmp_path)
    assert cfg.life_classes == ("person", "dog", "horse")
    assert cfg.near_distance == 0.75 and cfg.lookahead_s == 3.0 and cfg.realtime and not cfg.loop


def test_rtsp_source_needs_a_url(tmp_path):
    with pytest.raises(ValueError, match="source.rtsp.url"):
        load(tmp_path, (("source", "type"), "rtsp"))
    cfg = load(tmp_path, (("source", "type"), "rtsp"), (("source", "rtsp", "url"), "rtsp://10.0.0.2:8554/drone"),
               (("source", "rtsp", "codec"), "H265"))
    assert cfg.rtsp_codec == "h265"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (((("models", "life", "classes"), []),), "models.life.classes"),
        (((("models", "life", "classes"), "person"),), "models.life.classes"),
        (((("models", "hazard", "path"), ""),), "models.hazard.path"),
        (((("source", "type"), "camera"),), "source.type"),
        (((("source", "loop"), "yes"),), "source.loop"),
        (((("source", "rtsp", "codec"), "mjpeg"),), "source.rtsp.codec"),
        (((("detection", "hazard_score_threshold"), 1.5),), "detection.hazard_score_threshold"),
        (((("tracking", "high_score_threshold"), 0.1),), "tracking.high_score_threshold"),
        (((("tracking", "min_confirmed_hits"), 0),), "tracking.min_confirmed_hits"),
        (((("danger", "near_distance"), -1.0),), "danger.near_distance"),
        (((("danger", "lookahead_s"), 0.5),), "danger.lookahead_s"),
        (((("output", "insight", "host"), "<insight-host-ip>"),), "output.insight.host"),
        (((("output", "insight", "metadata_port"), 9000),), "must differ"),
        (((("runtime", "frames"), -1),), "runtime.frames"),
        (((("runtime", "realtime"), 1),), "runtime.realtime"),
    ],
)
def test_invalid_settings_are_rejected(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        load(tmp_path, *overrides)


def test_unknown_class_is_named():
    with pytest.raises(ValueError, match="unicorn"):
        main_module.class_ids(["person", "dog"], ["person", "unicorn"], "models.life.classes")


def box_payload(*boxes, count=None):
    body = b"".join(struct.pack("<iiiifi", *b) for b in boxes)
    return struct.pack("<I", len(boxes) if count is None else count) + body


def test_parse_boxes_clamps_to_the_frame_and_drops_unknown_classes():
    payload = box_payload((-5, 10, 20, 30, 0.9, 0), (630, 500, 40, 40, 0.5, 1), (1, 1, 5, 5, 0.7, 9))
    assert main_module.parse_boxes(payload, 640, 512, 2) == [
        {"x1": 0.0, "y1": 10.0, "x2": 15.0, "y2": 40.0, "score": pytest.approx(0.9), "class_id": 0},
        {"x1": 630.0, "y1": 500.0, "x2": 640.0, "y2": 512.0, "score": pytest.approx(0.5), "class_id": 1},
    ]
    with pytest.raises(RuntimeError, match="exceeds"):
        main_module.parse_boxes(box_payload((0, 0, 1, 1, 0.9, 0), count=2), 640, 512, 2)


def test_overlapping_boxes_of_different_classes_merge_into_one_being():
    person = box((10, 10, 60, 160), 0.8, 0)
    horse = box((12, 12, 62, 158), 0.5, 17)
    dog = box((300, 100, 360, 150), 0.6, 16)
    assert main_module.merge_overlaps([horse, person, dog], 0.6) == [person, dog]


def test_a_person_briefly_read_as_an_animal_stays_one_person():
    tracker_module = sys.modules["utils.tracker"]
    tracker = tracker_module.ObjectTracker(tracker_module.TrackerConfig(
        high_score_threshold=0.4, new_track_threshold=0.4, min_confirmed_hits=1))
    votes = main_module.LabelVotes()
    labels = []
    for frame, (class_id, score) in enumerate([(0, 0.9), (0, 0.8), (20, 0.6), (20, 0.5), (0, 0.7)]):
        shifted = box((100 + frame, 50 + frame, 150 + frame, 200 + frame), score, class_id)
        tracks = main_module.track_beings(tracker, votes, [shifted], frame)
        assert len(tracks) == 1 and tracks[0].track_id == 1
        labels.append(tracks[0].class_id)
    assert labels == [0, 0, 0, 0, 0]


@pytest.mark.parametrize(
    ("b", "label", "expected"),
    [
        ((0, 5, 640, 360, 0.5), "cat", False),
        ((0, 5, 640, 360, 0.5), "person", True),
        ((0, 5, 640, 360, 0.8), "cat", True),
        ((100, 100, 400, 200, 0.3), "person", False),
        ((0, 100, 300, 200, 0.3), "person", True),
        ((100, 100, 400, 200, 0.5), "person", True),
    ],
)
def test_look_alikes_are_rejected(b, label, expected):
    assert danger.plausible(box(b[:4], b[4]), label, WIDTH, HEIGHT) is expected


def test_flame_mask_finds_bright_orange_only():
    mask = danger.flame_mask(scene(True))
    assert mask[210, 340] == 255 and mask[100, 100] == 0
    assert cv2.countNonZero(danger.flame_mask(scene(False))) == 0


def test_scene_cuts():
    cuts = danger.SceneCuts()
    assert not cuts(scene(False))
    assert not cuts(scene(False))
    assert cuts(np.full((HEIGHT, WIDTH, 3), (200, 40, 40), np.uint8))


def test_near_flames_is_red_far_is_green_and_neighbours_share_it():
    result = judge_run(40, 40, lambda i: [(1, "person", NEAR), (2, "person", GROUPED), (3, "dog", FAR)])
    assert all(result[i] == {1: True, 2: True, 3: False} for i in range(40))


def test_red_turns_green_only_after_the_fire_is_gone():
    result = judge_run(80, 30, lambda i: [(1, "person", NEAR)])
    assert all(result[i][1] for i in range(30))
    assert not result[79][1]
    first_green = min(i for i in range(80) if not result[i][1])
    assert first_green >= 30 + danger.RELEASE - 1


def test_a_track_seen_on_too_few_frames_is_not_drawn():
    result = judge_run(30, 0, lambda i: [(1, "person", FAR)] + ([(5, "person", NEAR)] if i in (10, 11) else []))
    assert all(5 not in result[i] for i in range(30))
    assert all(result[i] == {1: False} for i in range(30))


def test_drawing_colours_and_tags():
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    beings = [danger.Verdict(1, "person", (100.0, 100.0, 160.0, 220.0), True),
              danger.Verdict(2, "dog", (300.0, 100.0, 360.0, 220.0), False)]
    main_module.draw_frame(frame, beings)
    assert frame[160, 100].tolist() == list(main_module.RED)
    assert frame[160, 300].tolist() == list(main_module.GREEN)


def test_labels_of_side_by_side_beings_do_not_overlap():
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    placed: list = []
    # Two narrow neighbouring boxes whose "person IN FIRE" labels are wider than the boxes.
    for box in [(100, 100, 140, 220), (145, 100, 185, 220), (190, 100, 230, 220)]:
        main_module.draw_tag(frame, "person IN FIRE", box, main_module.RED, placed)
    assert len(placed) == 3
    for i in range(len(placed)):
        for k in range(i + 1, len(placed)):
            assert not main_module._overlaps(placed[i], placed[k]), (placed[i], placed[k])
    assert all(0 <= r[1] and r[3] <= HEIGHT for r in placed)


def test_metadata_carries_each_being_and_the_in_fire_count():
    beings = [danger.Verdict(1, "person", (10.0, 20.0, 40.0, 80.0), True),
              danger.Verdict(2, "dog", (100.0, 20.0, 130.0, 50.0), False)]
    data = json.loads(main_module.frame_metadata(beings))
    assert data == {"beings": [{"id": 1, "label": "person", "in_fire": True, "bbox": [10.0, 20.0, 30.0, 60.0]},
                               {"id": 2, "label": "dog", "in_fire": False, "bbox": [100.0, 20.0, 30.0, 30.0]}],
                    "in_fire": 1}


def test_cli_exit_codes(tmp_path):
    valid = run_main("--config", str(write_config(tmp_path, BASE)), "--validate-config-only")
    assert valid.returncode == 0 and "Config validated" in valid.stdout, valid.stderr
    missing = run_main("--config", str(tmp_path / "none.yaml"))
    assert missing.returncode == 2 and "config file not found" in missing.stderr
    invalid = run_main("--config", str(write_config(tmp_path, BASE, [(("source", "type"), "camera")])),
                       "--validate-config-only")
    assert invalid.returncode == 1 and "source.type" in invalid.stderr
