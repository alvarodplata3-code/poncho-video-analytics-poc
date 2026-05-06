"""Grounding DINO detector for real-time bounding box overlay."""

import cv2
import numpy as np
import time
from collections import defaultdict

_model = None
_processor = None
_device = None

# --- Class presets by mode ---

PRESET_DESCARGA = {
    "classes": [
        "fuel tanker", "traffic cone", "person", "car",
        "fuel hose", "diamond sign on truck", "open hatch on truck",
        "manhole cover", "fire extinguisher", "hard hat", "safety vest",
    ],
    "colors": {
        "fuel tanker": (255, 200, 0),
        "traffic cone": (0, 165, 255),
        "person": (0, 255, 128),
        "car": (180, 180, 180),
        "fuel hose": (255, 0, 128),
        "diamond sign on truck": (0, 0, 255),
        "open hatch on truck": (200, 160, 255),
        "manhole cover": (0, 255, 255),
        "fire extinguisher": (80, 80, 255),
        "hard hat": (0, 255, 0),
        "safety vest": (0, 230, 230),
    },
}

PRESET_EPP = {
    "classes": [
        "person", "helmet", "safety vest", "safety glasses",
        "gloves", "harness", "respirator mask",
    ],
    "colors": {
        "person": (0, 255, 128),
        "helmet": (0, 255, 0),
        "safety vest": (0, 230, 230),
        "safety glasses": (255, 200, 0),
        "gloves": (255, 128, 0),
        "harness": (255, 0, 200),
        "respirator mask": (128, 128, 255),
    },
}

_DEFAULT_COLOR = (255, 255, 255)

# Active preset (set via set_preset)
_active_preset = PRESET_DESCARGA
_prompt = ". ".join(_active_preset["classes"]) + "."

# Cache: reuse last detections if called within interval
_cache = {"dets": [], "time": 0, "prompt": ""}
CACHE_TTL = 0.8  # seconds - skip detection if last run was recent


def set_preset(preset_name: str):
    """Set the active detection preset. Options: 'descarga', 'epp'."""
    global _active_preset, _prompt
    if preset_name == "epp":
        _active_preset = PRESET_EPP
    else:
        _active_preset = PRESET_DESCARGA
    _prompt = ". ".join(_active_preset["classes"]) + "."
    # Invalidate cache when preset changes
    _cache["dets"] = []
    _cache["time"] = 0


def load_model():
    """Load Grounding DINO model (cached singleton)."""
    global _model, _processor, _device
    if _model is not None:
        return _model, _processor
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    mid = "IDEA-Research/grounding-dino-tiny"
    _processor = AutoProcessor.from_pretrained(mid)
    _model = AutoModelForZeroShotObjectDetection.from_pretrained(mid)
    _device = "mps" if torch.backends.mps.is_available() else "cpu"
    _model = _model.to(_device)
    _model.eval()
    return _model, _processor


def _nms(detections, iou_thr=0.5):
    """Per-class NMS to remove overlapping boxes."""
    by_cls = defaultdict(list)
    for d in detections:
        by_cls[d["name"]].append(d)
    out = []
    for dets in by_cls.values():
        dets.sort(key=lambda x: x["conf"], reverse=True)
        keep = []
        for d in dets:
            b1 = d["bbox"]
            if not any(_iou(b1, k["bbox"]) > iou_thr for k in keep):
                keep.append(d)
        out.extend(keep)
    return out


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / area if area > 0 else 0


def detect(frame: np.ndarray, conf: float = 0.25) -> list[dict]:
    """Run detection. Returns list of {name, conf, bbox}. Uses cache."""
    now = time.time()
    if now - _cache["time"] < CACHE_TTL and _cache["dets"] and _cache["prompt"] == _prompt:
        return _cache["dets"]

    import torch
    from PIL import Image
    model, proc = load_model()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    h, w = frame.shape[:2]

    inputs = proc(images=image, text=_prompt, return_tensors="pt").to(_device)
    with torch.no_grad():
        outputs = model(**inputs)

    tgt = torch.tensor([[h, w]]).to(_device)
    results = proc.post_process_grounded_object_detection(
        outputs, inputs.input_ids, target_sizes=tgt,
        threshold=conf, text_threshold=conf,
    )[0]

    detections = []
    labels = results.get("text_labels", results.get("labels", []))
    for score, label, box in zip(results["scores"], labels, results["boxes"]):
        detections.append({
            "name": label,
            "conf": float(score),
            "bbox": [int(x) for x in box.tolist()],
        })

    detections = _nms(detections)
    _cache["dets"] = detections
    _cache["time"] = time.time()
    _cache["prompt"] = _prompt
    return detections


def draw_detections(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Draw bounding boxes on frame. Returns annotated copy."""
    out = frame.copy()
    colors = _active_preset["colors"]
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        color = colors.get(d["name"], _DEFAULT_COLOR)
        label = f'{d["name"]} {d["conf"]:.0%}'
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def detect_and_draw(frame: np.ndarray, conf: float = 0.25) -> tuple[np.ndarray, list[dict]]:
    """Detect + draw in one call. Returns (annotated_frame, detections)."""
    dets = detect(frame, conf)
    return draw_detections(frame, dets), dets
