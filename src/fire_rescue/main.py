"""Fire-rescue spotter: boxes people and animals green when away from fire and red when in or near it.

Two YOLO26 models run on every frame: one finds people and animals, the other finds fire. The annotated
video and per-frame results stream to Insight.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import yaml
from utils.tracker import ObjectTracker, TrackedDetection, TrackerConfig

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
LETTERBOX_PAD = 114
PULL_TIMEOUT_MS = 5000
GREEN = (20, 255, 57)
RED = (0, 0, 255)
METADATA_TYPE = "fire-rescue"

cv2 = None
np = None
pyneat = None
danger = None
FrameReader = None


@dataclass(frozen=True)
class AppConfig:
    life_model_path: str
    life_labels_path: str
    life_classes: tuple[str, ...]
    hazard_model_path: str
    hazard_labels_path: str
    source_type: str = "video_file"
    video_path: str = ""
    loop: bool = False
    rtsp_url: str = ""
    rtsp_codec: str = "h264"
    rtsp_tcp: bool = True
    rtsp_latency_ms: int = 200
    life_score_threshold: float = 0.20
    hazard_score_threshold: float = 0.15
    nms_iou: float = 0.60
    max_detections: int = 100
    high_score_threshold: float = 0.40
    match_iou_threshold: float = 0.20
    max_center_distance: float = 1.5
    max_missing_frames: int = 15
    min_confirmed_hits: int = 3
    near_distance: float = 0.75
    lookahead_s: float = 3.0
    output_dir: str = "output"
    save_every: int = 0
    insight_host: str = ""
    insight_channel: int = 0
    insight_video_port: int = 9000
    insight_metadata_port: int = 9100
    insight_bitrate_kbps: int = 4000
    frames: int = 0
    realtime: bool = True
    profile: bool = False


class LabelVotes:
    """Keeps each track's most-voted class, so a person briefly read as an animal stays a person."""

    def __init__(self) -> None:
        self.votes: dict[int, dict[int, float]] = {}

    def vote(self, track_id: int, class_id: int, score: float) -> int:
        votes = self.votes.setdefault(track_id, {})
        votes[class_id] = votes.get(class_id, 0.0) + score
        return max(votes, key=lambda c: (votes[c], -c))


def box_iou(a: dict, b: dict) -> float:
    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = ix * iy
    union = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / union if union > 0 else 0.0


def merge_overlaps(boxes: list[dict], iou_threshold: float) -> list[dict]:
    kept: list[dict] = []
    for box in sorted(boxes, key=lambda b: -b["score"]):
        if all(box_iou(box, other) <= iou_threshold for other in kept):
            kept.append(box)
    return kept


def track_beings(tracker, votes: LabelVotes, living: list[dict], frame_index: int) -> list[TrackedDetection]:
    raw = {(b["x1"], b["y1"], b["x2"], b["y2"]): b["class_id"] for b in living}
    tracks = tracker.update([dict(b, class_id=0) for b in living], frame_index)
    return [replace(t, class_id=votes.vote(t.track_id, raw[(t.x1, t.y1, t.x2, t.y2)], t.score)) for t in tracks]


def new_tracker(cfg: AppConfig) -> ObjectTracker:
    return ObjectTracker(TrackerConfig(
        high_score_threshold=cfg.high_score_threshold,
        new_track_threshold=cfg.high_score_threshold,
        match_iou_threshold=cfg.match_iou_threshold,
        max_center_distance=cfg.max_center_distance,
        max_missing_frames=cfg.max_missing_frames,
        min_confirmed_hits=cfg.min_confirmed_hits,
        center_distance_enabled=True,
    ))


class Profile:
    def __init__(self, enabled: bool, interval: int = 100) -> None:
        self.enabled = enabled
        self.interval = interval
        self.reset()

    def reset(self) -> None:
        self.frames = 0
        self.start_ms = time_ms()
        self.totals = {"read": 0.0, "models": 0.0, "judge": 0.0, "publish": 0.0}

    def add(self, **stage_ms: float) -> None:
        if not self.enabled:
            return
        self.frames += 1
        for name, value in stage_ms.items():
            self.totals[name] += value
        if self.frames >= self.interval:
            self.flush()

    def flush(self) -> None:
        if not self.enabled or self.frames == 0:
            return
        elapsed = time_ms() - self.start_ms
        fps = self.frames * 1000.0 / elapsed if elapsed > 0 else 0.0
        stages = " ".join(f"avg_{name}_ms={value / self.frames:.2f}" for name, value in self.totals.items())
        print(f"[profile] frames={self.frames} fps={fps:.1f} {stages}", flush=True)
        self.reset()


def load_runtime_dependencies() -> None:
    global cv2, np, pyneat, danger, FrameReader
    if pyneat is not None:
        return
    for path in glob.glob("/usr/lib/python3*/dist-packages"):
        if path not in sys.path:
            sys.path.insert(0, path)
    import cv2 as cv2_module
    import numpy as np_module
    import pyneat as pyneat_module
    from utils import danger as danger_module
    from utils.frame_reader import FrameReader as reader_class

    cv2, np, pyneat, danger, FrameReader = cv2_module, np_module, pyneat_module, danger_module, reader_class


def time_ms() -> float:
    return time.perf_counter() * 1000.0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO26 fire-rescue spotter: people and animals in or near fire")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-config-only", action="store_true")
    return parser.parse_args(argv)


def section(raw: dict, key: str) -> dict:
    value = raw.get(key) or {}
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def typed(raw: dict, key: str, kind, default, name: str):
    value = raw.get(key, default)
    if value is None:
        return default
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if kind is int and isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if not isinstance(value, kind):
        raise ValueError(f"{name} must be {kind.__name__}")
    return value


def load_app_config(config_path: Path) -> AppConfig:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    models = section(raw, "models")
    life = section(models, "life")
    hazard = section(models, "hazard")
    source = section(raw, "source")
    rtsp = section(source, "rtsp")
    detection = section(raw, "detection")
    tracking = section(raw, "tracking")
    fire = section(raw, "danger")
    output = section(raw, "output")
    insight = section(output, "insight")
    runtime = section(raw, "runtime")

    classes = life.get("classes", [])
    if not isinstance(classes, list) or not all(isinstance(item, str) and item.strip() for item in classes):
        raise ValueError("models.life.classes must be a list of label names")

    cfg = AppConfig(
        life_model_path=typed(life, "path", str, "", "models.life.path"),
        life_labels_path=typed(life, "labels", str, "", "models.life.labels"),
        life_classes=tuple(item.strip() for item in classes),
        hazard_model_path=typed(hazard, "path", str, "", "models.hazard.path"),
        hazard_labels_path=typed(hazard, "labels", str, "", "models.hazard.labels"),
        source_type=typed(source, "type", str, "video_file", "source.type"),
        video_path=typed(source, "video_path", str, "", "source.video_path"),
        loop=typed(source, "loop", bool, False, "source.loop"),
        rtsp_url=typed(rtsp, "url", str, "", "source.rtsp.url"),
        rtsp_codec=typed(rtsp, "codec", str, "h264", "source.rtsp.codec").lower(),
        rtsp_tcp=typed(rtsp, "tcp", bool, True, "source.rtsp.tcp"),
        rtsp_latency_ms=typed(rtsp, "latency_ms", int, 200, "source.rtsp.latency_ms"),
        life_score_threshold=typed(detection, "life_score_threshold", float, 0.20, "detection.life_score_threshold"),
        hazard_score_threshold=typed(detection, "hazard_score_threshold", float, 0.15,
                                     "detection.hazard_score_threshold"),
        nms_iou=typed(detection, "nms_iou", float, 0.60, "detection.nms_iou"),
        max_detections=typed(detection, "max_detections", int, 100, "detection.max_detections"),
        high_score_threshold=typed(tracking, "high_score_threshold", float, 0.40, "tracking.high_score_threshold"),
        match_iou_threshold=typed(tracking, "match_iou_threshold", float, 0.20, "tracking.match_iou_threshold"),
        max_center_distance=typed(tracking, "max_center_distance", float, 1.5, "tracking.max_center_distance"),
        max_missing_frames=typed(tracking, "max_missing_frames", int, 15, "tracking.max_missing_frames"),
        min_confirmed_hits=typed(tracking, "min_confirmed_hits", int, 3, "tracking.min_confirmed_hits"),
        near_distance=typed(fire, "near_distance", float, 0.75, "danger.near_distance"),
        lookahead_s=typed(fire, "lookahead_s", float, 3.0, "danger.lookahead_s"),
        output_dir=typed(output, "dir", str, "output", "output.dir"),
        save_every=typed(output, "save_every", int, 0, "output.save_every"),
        insight_host=typed(insight, "host", str, "", "output.insight.host"),
        insight_channel=typed(insight, "channel", int, 0, "output.insight.channel"),
        insight_video_port=typed(insight, "video_port", int, 9000, "output.insight.video_port"),
        insight_metadata_port=typed(insight, "metadata_port", int, 9100, "output.insight.metadata_port"),
        insight_bitrate_kbps=typed(insight, "bitrate_kbps", int, 4000, "output.insight.bitrate_kbps"),
        frames=typed(runtime, "frames", int, 0, "runtime.frames"),
        realtime=typed(runtime, "realtime", bool, True, "runtime.realtime"),
        profile=typed(runtime, "profile", bool, False, "runtime.profile"),
    )
    validate_config(cfg)
    return cfg


def validate_config(cfg: AppConfig) -> None:
    for name, value in (
        ("models.life.path", cfg.life_model_path),
        ("models.life.labels", cfg.life_labels_path),
        ("models.hazard.path", cfg.hazard_model_path),
        ("models.hazard.labels", cfg.hazard_labels_path),
    ):
        if not value:
            raise ValueError(f"{name} must be set")
    if not cfg.life_classes:
        raise ValueError("models.life.classes must name at least one label")
    if cfg.source_type not in {"video_file", "rtsp"}:
        raise ValueError("source.type must be video_file or rtsp")
    if cfg.source_type == "video_file" and not cfg.video_path:
        raise ValueError("source.video_path must be set when source.type is video_file")
    if cfg.source_type == "rtsp" and not cfg.rtsp_url:
        raise ValueError("source.rtsp.url must be set when source.type is rtsp")
    if cfg.rtsp_codec not in {"h264", "h265"}:
        raise ValueError("source.rtsp.codec must be h264 or h265")
    if cfg.rtsp_latency_ms < 0:
        raise ValueError("source.rtsp.latency_ms must be >= 0")
    for name, value in (
        ("detection.life_score_threshold", cfg.life_score_threshold),
        ("detection.hazard_score_threshold", cfg.hazard_score_threshold),
        ("detection.nms_iou", cfg.nms_iou),
        ("tracking.match_iou_threshold", cfg.match_iou_threshold),
    ):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")
    if (not math.isfinite(cfg.high_score_threshold)
            or not cfg.life_score_threshold <= cfg.high_score_threshold <= 1.0):
        raise ValueError("tracking.high_score_threshold must be in [detection.life_score_threshold, 1]")
    if cfg.max_detections < 1:
        raise ValueError("detection.max_detections must be >= 1")
    if not math.isfinite(cfg.max_center_distance) or cfg.max_center_distance < 0.0:
        raise ValueError("tracking.max_center_distance must be >= 0")
    if cfg.max_missing_frames < 0:
        raise ValueError("tracking.max_missing_frames must be >= 0")
    if cfg.min_confirmed_hits < 1:
        raise ValueError("tracking.min_confirmed_hits must be >= 1")
    if not math.isfinite(cfg.near_distance) or cfg.near_distance < 0.0:
        raise ValueError("danger.near_distance must be >= 0")
    if not math.isfinite(cfg.lookahead_s) or not 1.0 <= cfg.lookahead_s <= 10.0:
        raise ValueError("danger.lookahead_s must be between 1 and 10")
    if not cfg.output_dir:
        raise ValueError("output.dir must be set")
    if cfg.save_every < 0:
        raise ValueError("output.save_every must be >= 0")
    if not cfg.insight_host or cfg.insight_host.startswith("<"):
        raise ValueError("output.insight.host must be set to the Insight host address")
    if cfg.insight_channel < 0:
        raise ValueError("output.insight.channel must be >= 0")
    for name, port in (("video_port", cfg.insight_video_port), ("metadata_port", cfg.insight_metadata_port)):
        if not 1 <= port + cfg.insight_channel <= 65535:
            raise ValueError(f"output.insight.{name} plus channel must be a UDP port between 1 and 65535")
    if cfg.insight_video_port == cfg.insight_metadata_port:
        raise ValueError("output.insight.video_port and metadata_port must differ")
    if cfg.insight_bitrate_kbps < 1:
        raise ValueError("output.insight.bitrate_kbps must be >= 1")
    if cfg.frames < 0:
        raise ValueError("runtime.frames must be >= 0")


def load_labels(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"labels file does not exist: {path}")
    labels = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not labels:
        raise ValueError(f"labels file is empty: {path}")
    return labels


def class_ids(labels: list[str], names, setting: str) -> set[int]:
    missing = [name for name in names if name not in labels]
    if missing:
        raise ValueError(f"{setting} names labels the model does not have: {', '.join(missing)}")
    return {labels.index(name) for name in names}


def parse_boxes(payload: bytes, img_w: int, img_h: int, num_classes: int) -> list[dict]:
    """BoxDecode payload: uint32 count, then count x (int32 x, y, w, h, float32 score, int32 class)."""
    if len(payload) < 4:
        raise RuntimeError("bbox payload too small")
    count = struct.unpack_from("<I", payload, 0)[0]
    if count > (len(payload) - 4) // 24:
        raise RuntimeError("bbox payload count exceeds its size")
    boxes = []
    for index in range(count):
        x, y, w, h, score, class_id = struct.unpack_from("<iiiifi", payload, 4 + 24 * index)
        x1, y1 = max(0.0, min(float(x), img_w)), max(0.0, min(float(y), img_h))
        x2, y2 = max(0.0, min(float(x + w), img_w)), max(0.0, min(float(y + h), img_h))
        if x2 <= x1 or y2 <= y1 or not 0 <= class_id < num_classes:
            continue
        boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": float(score), "class_id": int(class_id)})
    return boxes


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def draw_tag(frame, text: str, box: tuple[int, int, int, int], color,
             placed: list[tuple[int, int, int, int]] | None = None) -> tuple[int, int, int, int]:
    """Draw a label for `box` above it, or inside its top, or below it: the first spot that
    stays in the frame and does not cover a label already in `placed`. Returns the label rect."""
    x1, y1, _x2, y2 = box
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    h = th + base + 6
    rows = [y1 - h, y1, y2]
    rows = [top for top in rows if 0 <= top and top + h <= frame.shape[0]] or [max(0, y1)]
    placed = placed if placed is not None else []
    top = next((t for t in rows if not any(_overlaps((x1, t, x1 + tw + 8, t + h), p) for p in placed)), rows[0])
    rect = (x1, top, x1 + tw + 8, top + h)
    cv2.rectangle(frame, rect[:2], rect[2:], color, cv2.FILLED)
    cv2.putText(frame, text, (x1 + 4, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    placed.append(rect)
    return rect


def draw_frame(frame, beings) -> None:
    placed: list[tuple[int, int, int, int]] = []
    for being in beings:
        x1, y1, x2, y2 = (int(v) for v in being.box)
        color = RED if being.in_fire else GREEN
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
    for being in beings:
        box = tuple(int(v) for v in being.box)
        draw_tag(frame, f"{being.label} IN FIRE" if being.in_fire else being.label, box,
                 RED if being.in_fire else GREEN, placed)


def frame_metadata(beings) -> str:
    """Per-frame results. The type is the app's own, so Insight shows the drawn video."""
    return json.dumps({
        "beings": [{"id": b.track_id, "label": b.label, "in_fire": b.in_fire,
                    "bbox": [round(b.box[0], 1), round(b.box[1], 1),
                             round(b.box[2] - b.box[0], 1), round(b.box[3] - b.box[1], 1)]}
                   for b in beings],
        "in_fire": sum(b.in_fire for b in beings),
    }, separators=(",", ":"))


def build_model(model_path: str, num_classes: int, score_threshold: float, cfg: AppConfig):
    """YOLO26 with on-device letterbox, normalization, and box decode. Input frames are BGR."""
    opt = pyneat.ModelOptions()
    opt.preprocess.kind = pyneat.InputKind.Image
    opt.preprocess.enable = pyneat.AutoFlag.On
    opt.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.BGR
    opt.preprocess.resize.enable = pyneat.AutoFlag.On
    opt.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
    opt.preprocess.resize.pad_value = LETTERBOX_PAD
    opt.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
    opt.decode_type = pyneat.BoxDecodeType.YoloV26
    opt.num_classes = num_classes
    opt.score_threshold = score_threshold
    opt.nms_iou_threshold = cfg.nms_iou
    opt.top_k = cfg.max_detections
    return pyneat.Model(model_path, opt)


def bgr_tensor(frame):
    return pyneat.Tensor.from_numpy(frame, copy=False, image_format=pyneat.PixelFormat.BGR,
                                    memory=pyneat.TensorMemory.EV74)


class VideoFileSource:
    """Decodes in a separate process so decoding overlaps inference."""

    def __init__(self, cfg: AppConfig) -> None:
        path = cfg.video_path
        if not Path(path).is_file():
            raise FileNotFoundError(f"source video does not exist: {path}")
        capture = cv2.VideoCapture(path)
        ok, first = capture.read()
        fps = capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        if not ok:
            raise RuntimeError(f"failed to read source video: {path}")
        self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        self.reader = FrameReader(path, first.shape, cfg.loop)
        self.realtime = cfg.realtime
        self.start = time.monotonic()
        self.index = 0
        self.description = f"video_file={path}"

    def read(self):
        frame = self.reader.read()
        if frame is None:
            return None, -1
        if self.realtime:
            wait = self.start + self.index / self.fps - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        pts_ns = round(self.index * 1e9 / self.fps)
        self.index += 1
        return frame, pts_ns

    def close(self) -> None:
        self.reader.close()


class RtspSource:
    """Decodes the stream in a Neat graph; the host takes the newest frame each time."""

    def __init__(self, cfg: AppConfig) -> None:
        self.url = cfg.rtsp_url
        width, height, fps = self.probe(cfg)
        opt = pyneat.RtspDecodedInputOptions()
        opt.url = cfg.rtsp_url
        opt.tcp = cfg.rtsp_tcp
        opt.latency_ms = cfg.rtsp_latency_ms
        opt.insert_queue = True
        opt.decoder_raw_output = True
        opt.codec = pyneat.RtspCodec.H265 if cfg.rtsp_codec == "h265" else pyneat.RtspCodec.H264
        opt.source_fps = fps
        opt.auto_caps_from_stream = cfg.rtsp_codec == "h264"
        opt.dec_width, opt.dec_height = width, height
        opt.fallback_h264_width, opt.fallback_h264_height = width, height
        opt.output_caps.enable = True
        opt.output_caps.format = pyneat.Format.NV12
        opt.output_caps.width, opt.output_caps.height, opt.output_caps.fps = width, height, fps
        self.graph = pyneat.Graph("rtsp_source")
        self.graph.add(pyneat.groups.rtsp_decoded_input(opt))
        self.graph.add(pyneat.nodes.output("frame", pyneat.OutputOptions.latest()))
        run_options = pyneat.RunOptions()
        run_options.preset = pyneat.RunPreset.Realtime
        run_options.overflow_policy = pyneat.OverflowPolicy.KeepLatest
        self.run = self.graph.build(run_options)
        self.fps = float(fps)
        self.description = f"rtsp={cfg.rtsp_url} {width}x{height}@{fps}"

    @staticmethod
    def probe(cfg: AppConfig) -> tuple[int, int, int]:
        key = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
        previous = os.environ.get(key)
        os.environ[key] = f"rtsp_transport;{'tcp' if cfg.rtsp_tcp else 'udp'}"
        try:
            capture = cv2.VideoCapture(cfg.rtsp_url, cv2.CAP_FFMPEG)
        finally:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        if not capture.isOpened():
            raise RuntimeError(f"failed to open RTSP source: {cfg.rtsp_url}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = int(round(capture.get(cv2.CAP_PROP_FPS) or 0))
        capture.release()
        if width <= 0 or height <= 0 or fps <= 0:
            raise RuntimeError(f"failed to probe RTSP frame size and rate: {cfg.rtsp_url}")
        return width, height, fps

    def read(self):
        sample = self.run.pull("frame", PULL_TIMEOUT_MS)
        if sample is None:
            raise RuntimeError(f"timed out waiting for an RTSP frame from {self.url}")
        tensor = first_tensor(sample)
        if tensor is None or not tensor.is_nv12():
            raise RuntimeError("RTSP source returned a frame that is not NV12")
        return nv12_to_bgr(tensor), int(sample.pts_ns)

    def close(self) -> None:
        self.run.close()


def first_tensor(sample):
    if sample.kind == pyneat.SampleKind.Tensor and sample.tensor is not None:
        return sample.tensor
    if sample.kind == pyneat.SampleKind.TensorSet and sample.tensors:
        return sample.tensors[0]
    for child in getattr(sample, "fields", []):
        tensor = first_tensor(child)
        if tensor is not None:
            return tensor
    return None


def nv12_to_bgr(tensor):
    width = int(tensor.width() if callable(tensor.width) else tensor.width)
    height = int(tensor.height() if callable(tensor.height) else tensor.height)
    payload = tensor.contiguous().copy_payload_bytes()
    planes = np.frombuffer(payload, dtype=np.uint8)[: width * height * 3 // 2]
    return cv2.cvtColor(planes.reshape(height * 3 // 2, width), cv2.COLOR_YUV2BGR_NV12)


def build_video_sender(cfg: AppConfig, fps: float, width: int, height: int):
    """Encodes the frames the host pushes and sends them to Insight."""
    output_fps = max(1, round(fps))
    input_options = pyneat.InputOptions()
    input_options.payload_type = pyneat.PayloadType.Image
    input_options.format = pyneat.Format.BGR
    input_options.width, input_options.height, input_options.depth = width, height, 3
    input_options.fps_n, input_options.fps_d = output_fps, 1
    input_options.do_timestamp = False  # Keep each frame's source timestamp for Insight's metadata pairing.
    encode = pyneat.SimaEncodeOptions()
    encode.fps = output_fps
    sender = pyneat.VideoSenderOptions.from_raw(encode)
    sender.host = cfg.insight_host
    sender.channel = cfg.insight_channel
    sender.video_port_base = cfg.insight_video_port
    sender.encoder.bitrate_kbps = cfg.insight_bitrate_kbps
    graph = pyneat.Graph("insight_video")
    graph.add(pyneat.nodes.input(input_options))
    graph.add(pyneat.groups.video_sender(sender))
    seed = pyneat.Tensor.from_numpy(np.zeros((height, width, 3), np.uint8), copy=True,
                                    image_format=pyneat.PixelFormat.BGR, memory=pyneat.TensorMemory.CPU)
    return graph, graph.build([seed]), sender.video_port


def push_frame(run, frame, pts_ns: int, frame_id: int) -> None:
    tensor = pyneat.Tensor.from_numpy(frame, copy=True, image_format=pyneat.PixelFormat.BGR,
                                      memory=pyneat.TensorMemory.CPU)
    sample = pyneat.make_tensor_sample("", tensor)
    sample.payload_type = pyneat.PayloadType.Image
    sample.media_type = "video/x-raw"
    sample.format = sample.payload_tag = "BGR"
    sample.pts_ns = pts_ns
    sample.frame_id = frame_id
    if not run.push([sample]):
        raise RuntimeError("Insight video push failed")


def run_app(cfg: AppConfig) -> int:
    life_labels = load_labels(Path(cfg.life_labels_path))
    life_ids = class_ids(life_labels, cfg.life_classes, "models.life.classes")
    hazard_labels = load_labels(Path(cfg.hazard_labels_path))
    fire_id = min(class_ids(hazard_labels, ("fire",), "models.hazard.labels"))
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("frame_*.jpg"):
        stale.unlink()

    with contextlib.ExitStack() as cleanup:
        source = VideoFileSource(cfg) if cfg.source_type == "video_file" else RtspSource(cfg)
        cleanup.callback(source.close)
        frame, pts_ns = source.read()
        if frame is None:
            raise RuntimeError("source returned no frames")
        return stream(cfg, cleanup, source, frame, pts_ns, life_labels, life_ids, hazard_labels, fire_id, output_dir)


def stream(cfg: AppConfig, cleanup, source, frame, pts_ns, life_labels, life_ids, hazard_labels, fire_id,
           output_dir: Path) -> int:
    height, width = frame.shape[:2]

    # Models: two YOLO26 detectors, each with on-device preprocessing and box decode.
    life_model = build_model(cfg.life_model_path, len(life_labels), cfg.life_score_threshold, cfg)
    hazard_model = build_model(cfg.hazard_model_path, len(hazard_labels), cfg.hazard_score_threshold, cfg)
    route, run_options = pyneat.ModelRouteOptions(), pyneat.RunOptions()
    life_detector = life_model.build([bgr_tensor(frame)], route_options=route, run_options=run_options)
    cleanup.callback(life_detector.close)
    hazard_detector = hazard_model.build([bgr_tensor(frame)], route_options=route, run_options=run_options)
    cleanup.callback(hazard_detector.close)
    _video_graph, video_run, video_port = build_video_sender(cfg, source.fps, width, height)
    cleanup.callback(video_run.close)
    metadata_options = pyneat.MetadataSenderOptions()
    metadata_options.host = cfg.insight_host
    metadata_options.channel = cfg.insight_channel
    metadata_options.metadata_port_base = cfg.insight_metadata_port
    metadata_sender = pyneat.MetadataSender(metadata_options)
    print(f"source: {source.description} frame={width}x{height}@{source.fps:g}")
    print(f"streaming to Insight: {cfg.insight_host} video={video_port} "
          f"metadata={metadata_sender.metadata_port()}", flush=True)

    tracker, votes, cuts = new_tracker(cfg), LabelVotes(), danger.SceneCuts()
    judge = danger.DangerJudge(source.fps, height, cfg.near_distance, cfg.lookahead_s)
    profile = Profile(cfg.profile)
    read_ms, index, published, in_fire_frames = 0.0, 0, 0, 0

    def publish(decided) -> None:
        nonlocal published, in_fire_frames
        draw_frame(decided.frame, decided.beings)
        push_frame(video_run, decided.frame, decided.pts_ns, decided.index)
        metadata_sender.send_metadata(METADATA_TYPE, frame_metadata(decided.beings),
                                      decided.pts_ns // 1_000_000, str(decided.index))
        in_fire_frames += any(b.in_fire for b in decided.beings)
        published += 1
        if cfg.save_every > 0 and decided.index % cfg.save_every == 0:
            saved = output_dir / f"frame_{decided.index:06d}.jpg"
            if not cv2.imwrite(str(saved), decided.frame):
                raise RuntimeError(f"failed to write frame: {saved}")

    try:
        while frame is not None:
            models_start = time_ms()
            tensor = bgr_tensor(frame)
            life_out = life_detector.run([tensor])
            hazard_out = hazard_detector.run([tensor])
            if not life_out or not hazard_out:
                raise RuntimeError("a model returned no output")
            judge_start = time_ms()
            living = [b for b in parse_boxes(life_out[0].copy_payload_bytes(), width, height, len(life_labels))
                      if b["class_id"] in life_ids and danger.plausible(b, life_labels[b["class_id"]], width, height)]
            fire_boxes = [b for b in parse_boxes(hazard_out[0].copy_payload_bytes(), width, height,
                                                 len(hazard_labels)) if b["class_id"] == fire_id]
            if cuts(frame):
                tracker, votes = new_tracker(cfg), LabelVotes()
                judge.new_shot()
            merged = merge_overlaps(living, cfg.nms_iou)
            tracks = [(t.track_id, life_labels[t.class_id], (t.x1, t.y1, t.x2, t.y2))
                      for t in track_beings(tracker, votes, merged, index)]
            detections = [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in merged]
            decided = judge.add(index, frame, pts_ns, living, fire_boxes, tracks, detections)
            publish_start = time_ms()
            for item in decided:
                publish(item)
            index += 1
            done_ms = time_ms()
            profile.add(read=read_ms, models=judge_start - models_start, judge=publish_start - judge_start,
                        publish=done_ms - publish_start)
            if cfg.frames > 0 and index >= cfg.frames:
                break
            frame, pts_ns = source.read()
            read_ms = time_ms() - done_ms
        for item in judge.flush():
            publish(item)
    finally:
        profile.flush()

    print(f"Done: {published} frames, {in_fire_frames} with a person or animal in fire")
    return 0 if published > 0 else 3


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        if not args.config.is_file():
            print(f"Error: config file not found: {args.config}", file=sys.stderr)
            return 2
        cfg = load_app_config(args.config)
        if args.validate_config_only:
            print(f"Config validated: {args.config} (source={cfg.source_type})")
            return 0
        load_runtime_dependencies()
        return run_app(cfg)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"[ERR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
