"""Benchmark face ID: Hailo-8 (SCRFD-10G + ArcFace-MobileFaceNet) vs Pi 5 CPU (YuNet + SFace).

    .venv/bin/python bench.py                 # 200 camera frames → logs/bench.json + printed table
    .venv/bin/python bench.py --frames 500

Both backends see the identical frames. Embedding is timed on a fixed aligned face crop so it doesn't depend on
whether someone is in view. "CPU" is process CPU time ÷ wall time: 1.0 = one core fully busy.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from halo import get_engine
from halo.camera import open_camera

ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=int, default=200)
args = ap.parse_args()

cam = open_camera()
for _ in range(10):
    cam.capture_array()  # let auto-exposure settle
frames = [cam.capture_array() for _ in range(args.frames)]
cam.stop()
print(f"captured {len(frames)} frames {frames[0].shape[1]}x{frames[0].shape[0]}")


def timed(fn, items, warmup=5):
    for x in items[:warmup]:
        fn(x)
    lat = []
    c0, w0 = time.process_time(), time.perf_counter()
    for x in items:
        t = time.perf_counter()
        fn(x)
        lat.append((time.perf_counter() - t) * 1000)
    cpu = (time.process_time() - c0) / (time.perf_counter() - w0)
    lat = np.array(lat)
    return {"mean_ms": float(lat.mean()), "p50_ms": float(np.median(lat)), "p95_ms": float(np.percentile(lat, 95)),
            "fps": float(1000 / lat.mean()), "cpu_cores": float(cpu)}


def model_mb(*names):
    return round(sum((Path("models") / n).stat().st_size for n in names) / 1e6, 2)


results = {}
for backend in ("hailo", "cpu"):
    eng = get_engine(backend, gray=True)
    # a real aligned face for embedding timing: first detected face in the frames, else the sample image
    crop = None
    for f in frames[::10]:
        faces = eng.detect(f)
        if len(faces):
            crop = eng.align(f, faces[0])
            break
    if crop is None:
        img = cv2.imread("testimg/lena.jpg")
        crop = eng.align(img, eng.detect(img)[0])
    crops = [crop] * len(frames)

    r = {"detect": timed(eng.detect, frames), "embed": timed(eng.embed_crop, crops)}
    if hasattr(eng, "embed_crops"):
        r["embed_batch4_per_face"] = timed(lambda c: eng.embed_crops([c] * 4), crops[: len(crops) // 4])
        r["embed_batch4_per_face"] = {k: v / 4 if k.endswith("_ms") else v * 4 if k == "fps" else v
                                      for k, v in r["embed_batch4_per_face"].items()}
    # one full frame of work with one face in view: detect the frame + embed one face
    r["pipeline_1face"] = timed(lambda f: (eng.detect(f), eng.embed_crop(crop)), frames)
    r["model_mb"] = (model_mb("scrfd_10g.hef", "arcface_mobilefacenet.hef") if backend == "hailo"
                     else model_mb("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx"))
    results[backend] = r
    if hasattr(eng, "close"):
        eng.close()

Path("logs").mkdir(exist_ok=True)
Path("logs/bench.json").write_text(json.dumps(results, indent=2))

print(f"\n{'':24s}{'Hailo-8':>22s}{'Pi 5 CPU':>22s}")
for stage in ("detect", "embed", "pipeline_1face"):
    h, c = results["hailo"][stage], results["cpu"][stage]
    print(f"{stage:24s}{h['mean_ms']:8.1f} ms {h['fps']:6.1f} fps {c['mean_ms']:8.1f} ms {c['fps']:6.1f} fps")
    print(f"{'  CPU cores used':24s}{h['cpu_cores']:17.2f}     {c['cpu_cores']:17.2f}")
print(f"{'model size':24s}{results['hailo']['model_mb']:14.1f} MB{results['cpu']['model_mb']:19.1f} MB")
print("\nsaved logs/bench.json")
