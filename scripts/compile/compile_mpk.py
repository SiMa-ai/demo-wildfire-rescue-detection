"""Compile the fine-tuned 2-class (smoke, fire) YOLO26n into one Modalix MPK.

Cuts the ONNX at its raw heads (surgery.py), quantizes and compiles it with the SiMa model compiler.
w8a8: 50 calibration images, histogram-MSE, asymmetric per-tensor activations, per-channel weights.
Any other precision value compiles bf16 with no calibration.

Usage (inside the Neat SDK container, after `source scripts/compile/compile_env.sh`):
    python scripts/compile/compile_mpk.py <model.onnx> <calib_image_dir> <out_dir> w8a8

<calib_image_dir> is a folder of D-Fire *.jpg images (for example the train images); 50 are drawn
with a fixed seed. The output is <out_dir>/yolo26n_dfire_w8a8_mpk.tar.gz.
"""
import logging, random, shutil, sys, tempfile
from pathlib import Path
import cv2, numpy as np
from afe.apis.defines import (BiasCorrectionType, HistogramMSEMethod, InputName, QuantizationParams,
                              SkipCalibration, bfloat16_scheme, gen2_target, quantization_scheme)
from afe.apis.loaded_net import load_model
from afe.apis.model import L2CachingMode
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from sima_utils.data.data_generator import DataGenerator
from surgery import INPUT, INPUT_SHAPE, prepare_model

onnx_path, image_dir, out_dir, precision = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
name = f"yolo26n_dfire_{precision}"

def letterbox(path):
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB); h, w = img.shape[:2]
    g = min(640 / h, 640 / w); nw, nh = round(w * g), round(h * g)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    px, py = (640 - nw) / 2, (640 - nh) / 2
    img = cv2.copyMakeBorder(img, round(py - .1), round(py + .1), round(px - .1), round(px + .1),
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img.astype(np.float32) / 255

if precision == "w8a8":
    images = sorted(image_dir.glob("*.jpg")); random.Random(20261123).shuffle(images)
    calib = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): np.stack([letterbox(p) for p in images[:50]])}))
    q = QuantizationParams(calibration_method=HistogramMSEMethod(2048),
                           activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
                           weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
                           biascorr_type=BiasCorrectionType.REGULAR)
else:
    calib = None
    q = QuantizationParams(calibration_method=SkipCalibration(), activation_quantization_scheme=bfloat16_scheme(),
                           weight_quantization_scheme=bfloat16_scheme())
logging.basicConfig(level=logging.INFO)
with tempfile.TemporaryDirectory() as tmp:
    graph = prepare_model(onnx_path, Path(tmp) / "graphs")
    loaded = load_model(onnx_source(str(graph), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NCHW",
                                    flexible_batch_size=True), target=gen2_target)
    quantized = loaded.quantize(calibration_data=calib, quantization_config=q, model_name=name, log_level=logging.INFO)
    quantized.compile(output_path=str(Path(tmp) / "mpk"), batch_size=1, compress=True, log_level=logging.INFO,
                      tessellate_parameters=None, l2_caching_mode=L2CachingMode.NONE, deployable=True)
    archive = next((Path(tmp) / "mpk").glob("*_mpk.tar.gz"))
    out_dir.mkdir(parents=True, exist_ok=True); shutil.copyfile(archive, out_dir / archive.name)
    print("COMPILED", out_dir / archive.name)
