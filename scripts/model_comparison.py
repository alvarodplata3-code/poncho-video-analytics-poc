"""
Comparacion exhaustiva de modelos de deteccion open-vocabulary
sobre objetos criticos de seguridad en descarga de combustible.

Modelos: YOLO-World (s/m/l), Grounding DINO, OWLv2
"""
import json, time, os, sys, glob
import cv2
import numpy as np
from pathlib import Path

# SSL fix for model downloads
import ssl, certifi
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

FRAMES_DIR = Path("test_frames")
RESULTS_FILE = Path("test_frames/comparison_results.json")

# Critical objects that YOLO-World failed to detect + control objects it CAN detect
TARGET_OBJECTS = {
    "fuel_hose": [
        "fuel hose", "rubber hose", "dispensing hose", "black hose",
        "hose connected to tanker", "flexible pipe", "fuel line"
    ],
    "grounding_cable": [
        "grounding cable", "earthing cable", "ground wire",
        "static discharge cable", "bonding cable", "thin cable on ground"
    ],
    "drip_bucket": [
        "drip bucket", "drip tray", "spill container", "metal bucket",
        "bucket under hose", "collection tray"
    ],
    "wheel_chock": [
        "wheel chock", "tire chock", "wheel block", "wheel stopper",
        "yellow wedge near tire", "chock block"
    ],
    "hazmat_placard": [
        "hazmat placard", "diamond hazard sign", "dangerous goods placard",
        "flammable sign", "hazard diamond", "warning placard on truck"
    ],
    "fire_extinguisher": [
        "fire extinguisher", "red fire extinguisher", "portable extinguisher"
    ],
    # Control objects (YOLO-World detects these - baseline)
    "safety_cone": ["safety cone", "traffic cone", "orange cone"],
    "fuel_tanker": ["fuel tanker", "tanker truck", "tank truck"],
    "person": ["person", "worker", "operator"],
}


def test_yolo_world(frames, size="s"):
    """Test YOLO-World with given size variant."""
    from ultralytics import YOLO
    model_name = f"yolov8{size}-worldv2"
    print(f"\n--- YOLO-World {size.upper()} ({model_name}) ---")
    model = YOLO(f"{model_name}.pt")

    results = {}
    for obj_key, prompts in TARGET_OBJECTS.items():
        results[obj_key] = {}
        for prompt in prompts:
            model.set_classes([prompt])
            detections = []
            for fpath in frames:
                fname = os.path.basename(fpath)
                t0 = time.time()
                res = model.predict(fpath, conf=0.15, verbose=False)
                latency = (time.time() - t0) * 1000
                boxes = res[0].boxes
                dets = []
                for i in range(len(boxes)):
                    dets.append({
                        "conf": float(boxes.conf[i]),
                        "bbox": boxes.xyxy[i].tolist(),
                    })
                detections.append({"frame": fname, "count": len(dets), "dets": dets, "ms": round(latency)})
            total = sum(d["count"] for d in detections)
            max_conf = max((d["conf"] for det in detections for d in det["dets"]), default=0)
            results[obj_key][prompt] = {"total": total, "max_conf": round(max_conf, 3), "frames": detections}
            status = f"OK ({total} dets, max {max_conf:.2f})" if total > 0 else "MISS"
            print(f"  [{obj_key}] '{prompt}' -> {status}")
    return results


def test_grounding_dino(frames):
    """Test Grounding DINO via transformers."""
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    import torch

    print("\n--- Grounding DINO (IDEA-Research/grounding-dino-tiny) ---")
    model_id = "IDEA-Research/grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device)

    results = {}
    for obj_key, prompts in TARGET_OBJECTS.items():
        results[obj_key] = {}
        for prompt in prompts:
            detections = []
            for fpath in frames:
                fname = os.path.basename(fpath)
                from PIL import Image
                image = Image.open(fpath).convert("RGB")
                t0 = time.time()
                inputs = processor(images=image, text=f"{prompt}.", return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                target_sizes = torch.tensor([image.size[::-1]]).to(device)
                out = processor.post_process_grounded_object_detection(
                    outputs, inputs.input_ids, target_sizes=target_sizes,
                    box_threshold=0.15, text_threshold=0.15
                )[0]
                latency = (time.time() - t0) * 1000
                dets = []
                for score, box in zip(out["scores"], out["boxes"]):
                    dets.append({"conf": float(score), "bbox": box.tolist()})
                detections.append({"frame": fname, "count": len(dets), "dets": dets, "ms": round(latency)})
            total = sum(d["count"] for d in detections)
            max_conf = max((d["conf"] for det in detections for d in det["dets"]), default=0)
            results[obj_key][prompt] = {"total": total, "max_conf": round(max_conf, 3), "frames": detections}
            status = f"OK ({total} dets, max {max_conf:.2f})" if total > 0 else "MISS"
            print(f"  [{obj_key}] '{prompt}' -> {status}")
    return results


def test_owlv2(frames):
    """Test OWLv2 via transformers."""
    from transformers import Owlv2Processor, Owlv2ForObjectDetection
    import torch

    print("\n--- OWLv2 (google/owlv2-base-patch16-ensemble) ---")
    model_id = "google/owlv2-base-patch16-ensemble"
    processor = Owlv2Processor.from_pretrained(model_id)
    model = Owlv2ForObjectDetection.from_pretrained(model_id)

    results = {}
    for obj_key, prompts in TARGET_OBJECTS.items():
        results[obj_key] = {}
        for prompt in prompts:
            detections = []
            for fpath in frames:
                fname = os.path.basename(fpath)
                from PIL import Image
                image = Image.open(fpath).convert("RGB")
                t0 = time.time()
                inputs = processor(text=[[f"a photo of a {prompt}"]], images=image, return_tensors="pt")
                with torch.no_grad():
                    outputs = model(**inputs)
                target_sizes = torch.tensor([image.size[::-1]])
                out = processor.post_process_object_detection(outputs, threshold=0.1, target_sizes=target_sizes)[0]
                latency = (time.time() - t0) * 1000
                dets = []
                for score, box in zip(out["scores"], out["boxes"]):
                    dets.append({"conf": float(score), "bbox": box.tolist()})
                detections.append({"frame": fname, "count": len(dets), "dets": dets, "ms": round(latency)})
            total = sum(d["count"] for d in detections)
            max_conf = max((d["conf"] for det in detections for d in det["dets"]), default=0)
            results[obj_key][prompt] = {"total": total, "max_conf": round(max_conf, 3), "frames": detections}
            status = f"OK ({total} dets, max {max_conf:.2f})" if total > 0 else "MISS"
            print(f"  [{obj_key}] '{prompt}' -> {status}")
    return results


def print_summary(all_results):
    """Print comparison table."""
    print("\n" + "=" * 100)
    print("RESUMEN DE COMPARACION")
    print("=" * 100)
    header = f"{'Objeto':<20} {'Modelo':<20} {'Mejor Prompt':<35} {'Dets':>5} {'MaxConf':>8}"
    print(header)
    print("-" * 100)

    for obj_key in TARGET_OBJECTS:
        for model_name, model_results in all_results.items():
            if obj_key not in model_results:
                continue
            best_prompt = ""
            best_total = 0
            best_conf = 0
            for prompt, data in model_results[obj_key].items():
                if data["total"] > best_total or (data["total"] == best_total and data["max_conf"] > best_conf):
                    best_total = data["total"]
                    best_conf = data["max_conf"]
                    best_prompt = prompt
            marker = "***" if best_total > 0 and obj_key not in ("safety_cone", "fuel_tanker", "person") else ""
            print(f"{obj_key:<20} {model_name:<20} {best_prompt:<35} {best_total:>5} {best_conf:>8.3f} {marker}")
        print()


if __name__ == "__main__":
    frames = sorted(glob.glob(str(FRAMES_DIR / "frame_*.jpg")))
    if not frames:
        print("No frames found. Run frame extraction first.")
        sys.exit(1)
    print(f"Frames: {len(frames)}")

    all_results = {}

    # Parse CLI args for selective testing
    models_to_test = sys.argv[1:] if len(sys.argv) > 1 else ["yolo-s", "yolo-m", "yolo-l", "dino", "owlv2"]

    if "yolo-s" in models_to_test:
        all_results["yolo-world-s"] = test_yolo_world(frames, "s")
    if "yolo-m" in models_to_test:
        all_results["yolo-world-m"] = test_yolo_world(frames, "m")
    if "yolo-l" in models_to_test:
        all_results["yolo-world-l"] = test_yolo_world(frames, "l")
    if "dino" in models_to_test:
        all_results["grounding-dino"] = test_grounding_dino(frames)
    if "owlv2" in models_to_test:
        all_results["owlv2"] = test_owlv2(frames)

    # Save raw results
    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResultados guardados en {RESULTS_FILE}")

    print_summary(all_results)
