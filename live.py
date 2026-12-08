"""Live feed: face boxes labeled ME / UNKNOWN with similarity score.

    python3 live.py                          # Hailo-8 (default), window on the Pi's monitor
    python3 live.py --backend cpu            # CPU baseline (for the benchmark)
    python3 live.py --thresh 0.5             # stricter (default: FACE_MATCH_THRESHOLD in .env)
    python3 live.py --log logs/hailo.csv     # per-frame stage latencies
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from halo import config, enrolled_path, get_engine
from halo.camera import open_camera

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default=None, choices=["hailo", "cpu"], help="default: FACE_BACKEND in .env")
ap.add_argument("--thresh", type=float, default=config.get_float("FACE_MATCH_THRESHOLD", 0.45))
ap.add_argument("--log", default=None)
ap.add_argument("--no-window", action="store_true")
args = ap.parse_args()
args.backend = args.backend or config.get("FACE_BACKEND", "hailo")

me = np.load(enrolled_path(args.backend))["mean"]
eng = get_engine(args.backend, gray=True)
cam = open_camera()

logf = None
if args.log:
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    logf = open(args.log, "w", newline="")
    log = csv.writer(logf)
    log.writerow(["t", "backend", "n_faces", "capture_ms", "detect_ms", "align_ms", "embed_ms", "total_ms"])

fps = 0.0
try:
    while True:
        t0 = time.perf_counter()
        frame = cam.capture_array()
        t1 = time.perf_counter()
        faces = eng.detect(frame)
        t2 = time.perf_counter()
        crops = [eng.align(frame, f) for f in faces]
        t3 = time.perf_counter()
        sims = [float(e @ me) for e in (eng.embed_crops(crops) if hasattr(eng, "embed_crops")
                                        else [eng.embed_crop(c) for c in crops])]
        t4 = time.perf_counter()

        total = (t4 - t0) * 1000
        fps = 0.9 * fps + 0.1 * (1000 / max(total, 1e-3))
        if logf:
            log.writerow([f"{time.time():.3f}", args.backend, len(faces), f"{1000*(t1-t0):.2f}",
                          f"{1000*(t2-t1):.2f}", f"{1000*(t3-t2):.2f}", f"{1000*(t4-t3):.2f}", f"{total:.2f}"])
        if args.no_window:
            continue

        for f, sim in zip(faces, sims):
            x, y, w, h = f[:4].astype(int)
            is_me = sim >= args.thresh
            color = (0, 255, 0) if is_me else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{'ME' if is_me else 'UNKNOWN'} {sim:.2f}", (x, max(30, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(frame, f"[{args.backend}] {fps:4.1f} fps  det {1000*(t2-t1):.0f}ms  emb {1000*(t4-t3):.0f}ms",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        cv2.imshow("HALO", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
except KeyboardInterrupt:
    pass
finally:
    cam.stop()
    cam.close()
    eng.close()
    cv2.destroyAllWindows()
    if logf:
        logf.close()
