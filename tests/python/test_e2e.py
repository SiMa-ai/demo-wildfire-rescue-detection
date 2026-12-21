"""End-to-end test on a Modalix DevKit: the packaged clip must box people both in and away from fire.

Runs the Python app, and the C++ app when FIRE_RESCUE_CPP_BINARY points to a built binary, on
assets/samples/demo_wildfire_rescue_detection_input.mp4 with both compiled models, and checks the per-frame metadata each
run sends to a local UDP listener against the thresholds in configs/config.yaml (testing.e2e).

Skipped on hosts without pyneat or without the models and clip.

Environment:
  FIRE_RESCUE_MODELS_DIR   Directory holding both *_mpk.tar.gz files (default: models/)
  FIRE_RESCUE_CPP_BINARY   Path to the built C++ binary; the C++ case is skipped when unset
  FIRE_RESCUE_METADATA_PORT, FIRE_RESCUE_VIDEO_PORT   Local UDP ports (default 9100, 9000)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from tests.utils.metadata_json_listener import MetadataJsonListener  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MAIN_PY = REPO_ROOT / "src" / "fire_rescue" / "main.py"
CONFIG = REPO_ROOT / "configs" / "config.yaml"
CLIP = REPO_ROOT / "assets" / "samples" / "demo_wildfire_rescue_detection_input.mp4"
LIFE_MODEL = "yolo26m_w8a8_mpk.tar.gz"
HAZARD_MODEL = "yolo26n_dfire_w8a8_mpk.tar.gz"
INSIGHT_HOST = "127.0.0.1"
SAVE_EVERY = 25
TIMEOUT_S = 900


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _command(kind: str, config_path: Path) -> list[str]:
    if kind == "python":
        pytest.importorskip("pyneat")
        pytest.importorskip("cv2")
        pytest.importorskip("numpy")
        return [sys.executable, str(MAIN_PY), "--config", str(config_path)]
    binary = os.environ.get("FIRE_RESCUE_CPP_BINARY", "").strip()
    if not binary or not Path(binary).is_file():
        pytest.skip("FIRE_RESCUE_CPP_BINARY is not set to a built C++ binary")
    return [binary, "--config", str(config_path)]


@pytest.mark.e2e
@pytest.mark.parametrize("kind", ["python", "cpp"])
def test_clip_boxes_people_in_and_away_from_fire(kind, tmp_path):
    command_config = tmp_path / "config.yaml"
    command = _command(kind, command_config)

    models_dir = Path(os.environ.get("FIRE_RESCUE_MODELS_DIR", REPO_ROOT / "models"))
    life_model, hazard_model = models_dir / LIFE_MODEL, models_dir / HAZARD_MODEL
    missing = [str(p) for p in (life_model, hazard_model, CLIP) if not p.is_file() or p.stat().st_size < 1024]
    if missing:
        pytest.skip(f"models or clip not found: {', '.join(missing)}")

    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    expected = raw["testing"]["e2e"]
    frames = int(expected["frames"])
    metadata_port = _env_int("FIRE_RESCUE_METADATA_PORT", 9100)
    output_dir = tmp_path / "out"

    raw["models"]["life"].update(path=str(life_model), labels=str(REPO_ROOT / raw["models"]["life"]["labels"]))
    raw["models"]["hazard"].update(path=str(hazard_model),
                                   labels=str(REPO_ROOT / raw["models"]["hazard"]["labels"]))
    raw["source"].update(type="video_file", video_path=str(CLIP), loop=False)
    raw["output"].update(dir=str(output_dir), save_every=SAVE_EVERY)
    raw["output"]["insight"].update(host=INSIGHT_HOST, channel=0, metadata_port=metadata_port,
                                    video_port=_env_int("FIRE_RESCUE_VIDEO_PORT", 9000))
    raw["runtime"].update(frames=frames, realtime=False)
    command_config.write_text(yaml.safe_dump(raw), encoding="utf-8")

    messages = []
    with MetadataJsonListener(INSIGHT_HOST, metadata_port, num_ports=1, metadata_type="fire-rescue",
                              data_array_key="beings") as listener:
        proc = subprocess.Popen(command, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True)
        deadline = time.monotonic() + TIMEOUT_S
        while proc.poll() is None and time.monotonic() < deadline:
            messages.extend(listener.drain_pending().messages)
            time.sleep(0.01)
        if proc.poll() is None:
            proc.kill()
        stdout, stderr = proc.communicate()
        time.sleep(0.5)
        messages.extend(listener.drain_pending().messages)

    assert proc.returncode == 0, f"stdout:\n{stdout}\nstderr:\n{stderr}"
    assert f"Done: {frames} frames" in stdout
    assert len(list(output_dir.glob("frame_*.jpg"))) == -(-frames // SAVE_EVERY)

    assert messages, "no frame metadata was received"
    payloads = [json.loads(message.payload)["data"] for message in messages]
    with_beings = [p for p in payloads if p["beings"]]
    in_fire = [p for p in with_beings if p["in_fire"] > 0]
    safe = [p for p in with_beings if p["in_fire"] == 0]
    assert all(p["in_fire"] == sum(b["in_fire"] for b in p["beings"]) for p in payloads)
    assert len(with_beings) >= int(expected["min_being_frames"]), f"{len(with_beings)} frames with beings"
    assert len(in_fire) >= int(expected["min_in_fire_frames"]), f"{len(in_fire)} frames with beings in fire"
    assert len(safe) >= int(expected["min_safe_frames"]), f"{len(safe)} frames with beings away from fire"
