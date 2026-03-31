"""
Comparacion exhaustiva - solo objetos CONFIRMADOS presentes en video-1.mov.
Frames 300s, 480s, 720s tienen la manguera visible.
"""
import json, time, os, sys, glob
import cv2
import numpy as np
from pathlib import Path

import ssl, certifi
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

FRAMES_DIR = Path("test_frames")
RESULTS_FILE = Path("test_frames/comparison_v2.json")

# ONLY objects confirmed present in the video
TARGET_OBJECTS = {
    # CRITICAL - present but YOLO failed
    "fuel_hose": [
        "fuel hose", "orange hose", "corrugated hose", "rubber hose",
        "large hose on ground", "hose", "pipe on ground", "orange pipe",
        "fuel delivery hose", "discharge hose",
    ],
    "hazmat_placard": [
        "hazmat placard", "hazard diamond", "1203 placard", "flammable placard",
        "diamond sign on truck", "warning placard", "dangerous goods sign",
        "red diamond sign",
    ],
    # SECONDARY - present, worth testing
    "open_compartment": [
        "open panel", "open compartment", "metal door", "tank compartment",
        "open hatch on truck",
    ],
    "manhole_cover": [
        "manhole cover", "fuel fill point", "ground cover", "tank lid",
        "underground tank access",
    ],
    # CONTROL - YOLO already detects these (baseline)
    "safety_cone": ["traffic cone", "orange cone"],
    "fuel_tanker": ["fuel tanker", "tanker truck"],
    "person": ["person"],
}

# Only use frames where hose is visible for hose tests
HOSE_FRAMES = ["frame_0300s.jpg", "frame_0480s.jpg", "frame_0720s.jpg"]
ALL_FRAMES = ["frame_0030s.jpg", "frame_0120s.jpg", "frame_0300s.jpg", "frame_0480s.jpg", "frame_0720s.jpg"]


def get_frames(obj_key):
    fnames = HOSE_FRAMES if obj_key in ("fuel_hose", "open_compartment", "manhole_cover") else ALL_FRAMES
    return [str(FRAMES_DIR / f) for f in fnames]


def test_yolo_world(size="s"):
    from ultralytics import YOLO
    model_name = f"yolov8{size}-worldv2"
    print(f"\n=== YOLO-World {size.upper()} ===")
    model = YOLO(f"{model_name}.pt")
    results = {}
    for obj_key, prompts in TARGET_OBJECTS.items():
        results[obj_key] = {}
        frames = get_frames(obj_key)
        for prompt in prompts:
            model.set_classes([prompt])
            total, max_c, lat_sum = 0, 0, 0
            for fpath in frames:
                t0 = time.time()
                res = model.predict(fpath, conf=0.10, verbose=False)
                lat_sum += (time.time() - t0) * 1000
                for i in range(len(res[0].boxes)):
                    c = float(res[0].boxes.conf[i])
                    total += 1
                    max_c = max(max_c, c)
            avg_ms = round(lat_sum / len(frames))
            results[obj_key][prompt] = {"total": total, "max_conf": round(max_c, 3), "avg_ms": avg_ms}
            tag = f"HIT({total}, {max_c:.2f})" if total > 0 else "MISS"
            print(f"  {obj_key:20s} | {prompt:30s} | {tag:20s} | {avg_ms}ms")
    return results


def test_grounding_dino():
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    import torch
    print("\n=== Grounding DINO ===")
    mid = "IDEA-Research/grounding-dino-tiny"
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(mid)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(dev)
    results = {}
    for obj_key, prompts in TARGET_OBJECTS.items():
        results[obj_key] = {}
        frames = get_frames(obj_key)
        for prompt in prompts:
            total, max_c, lat_sum = 0, 0, 0
            for fpath in frames:
                from PIL import Image
                img = Image.open(fpath).convert("RGB")
                t0 = time.time()
                inputs = proc(images=img, text=f"{prompt}.", return_tensors="pt").to(dev)
                with torch.no_grad():
                    out = model(**inputs)
                tgt = torch.tensor([img.size[::-1]]).to(dev)
                r = proc.post_process_grounded_object_detection(
                    out, inputs.input_ids, target_sizes=tgt,
                    threshold=0.10, text_threshold=0.10
                )[0]
                lat_sum += (time.time() - t0) * 1000
                for s in r["scores"]:
                    c = float(s)
                    total += 1
                    max_c = max(max_c, c)
            avg_ms = round(lat_sum / len(frames))
            results[obj_key][prompt] = {"total": total, "max_conf": round(max_c, 3), "avg_ms": avg_ms}
            tag = f"HIT({total}, {max_c:.2f})" if total > 0 else "MISS"
            print(f"  {obj_key:20s} | {prompt:30s} | {tag:20s} | {avg_ms}ms")
    return results


def test_owlv2():
    from transformers import Owlv2Processor, Owlv2ForObjectDetection
    import torch
    print("\n=== OWLv2 ===")
    mid = "google/owlv2-base-patch16-ensemble"
    proc = Owlv2Processor.from_pretrained(mid)
    model = Owlv2ForObjectDetection.from_pretrained(mid)
    results = {}
    for obj_key, prompts in TARGET_OBJECTS.items():
        results[obj_key] = {}
        frames = get_frames(obj_key)
        for prompt in prompts:
            total, max_c, lat_sum = 0, 0, 0
            for fpath in frames:
                from PIL import Image
                img = Image.open(fpath).convert("RGB")
                t0 = time.time()
                inputs = proc(text=[[f"a photo of a {prompt}"]], images=img, return_tensors="pt")
                with torch.no_grad():
                    out = model(**inputs)
                tgt = torch.tensor([img.size[::-1]])
                r = proc.post_process_object_detection(out, threshold=0.05, target_sizes=tgt)[0]
                lat_sum += (time.time() - t0) * 1000
                for s in r["scores"]:
                    c = float(s)
                    total += 1
                    max_c = max(max_c, c)
            avg_ms = round(lat_sum / len(frames))
            results[obj_key][prompt] = {"total": total, "max_conf": round(max_c, 3), "avg_ms": avg_ms}
            tag = f"HIT({total}, {max_c:.2f})" if total > 0 else "MISS"
            print(f"  {obj_key:20s} | {prompt:30s} | {tag:20s} | {avg_ms}ms")
    return results


def print_summary(all_results):
    print("\n" + "=" * 110)
    print("RESUMEN - MEJOR RESULTADO POR OBJETO Y MODELO")
    print("=" * 110)
    print(f"{'Objeto':<22} {'Modelo':<18} {'Mejor Prompt':<32} {'Dets':>5} {'Conf':>6} {'ms':>6}")
    print("-" * 110)
    for obj_key in TARGET_OBJECTS:
        for mname, mres in all_results.items():
            if obj_key not in mres:
                continue
            bp, bt, bc, bms = "", 0, 0, 0
            for prompt, d in mres[obj_key].items():
                if d["total"] > bt or (d["total"] == bt and d["max_conf"] > bc):
                    bt, bc, bp, bms = d["total"], d["max_conf"], prompt, d["avg_ms"]
            mark = " <--" if bt > 0 and obj_key in ("fuel_hose", "hazmat_placard", "open_compartment", "manhole_cover") else ""
            print(f"{obj_key:<22} {mname:<18} {bp:<32} {bt:>5} {bc:>6.3f} {bms:>6}{mark}")
        print()


if __name__ == "__main__":
    all_results = {}
    models = sys.argv[1:] if len(sys.argv) > 1 else ["yolo-s", "yolo-l", "dino", "owlv2"]

    if "yolo-s" in models:
        all_results["yolo-s"] = test_yolo_world("s")
    if "yolo-l" in models:
        all_results["yolo-l"] = test_yolo_world("l")
    if "dino" in models:
        all_results["g-dino"] = test_grounding_dino()
    if "owlv2" in models:
        all_results["owlv2"] = test_owlv2()

    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nGuardado en {RESULTS_FILE}")
    print_summary(all_results)
