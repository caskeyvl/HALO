"""Collect face crops of ME for enrollment / training.

    python3 collect.py --count 400            # saves to data/me/
    python3 collect.py --label friend_alex    # saves to data/friend_alex/

Move around while it runs: angles, distances, lighting, hats/glasses. Press q to stop early.
"""
import argparse
import time
from pathlib import Path

import cv2

from halo.camera import open_camera
from halo import get_engine

ap = argparse.ArgumentParser()
ap.add_argument("--label", default="me")
ap.add_argument("--count", type=int, default=400)
ap.add_argument("--every", type=float, default=0.15, help="min seconds between saved crops")
ap.add_argument("--delay", type=int, default=0, help="seconds to wait before saving (time to walk into position)")
ap.add_argument("--no-window", action="store_true")
ap.add_argument("--backend", default=None, choices=["hailo", "cpu"], help="default: FACE_BACKEND in .env")
args = ap.parse_args()

crop_dir = Path("data") / args.label
raw_dir = Path("data/raw") / args.label
crop_dir.mkdir(parents=True, exist_ok=True)
raw_dir.mkdir(parents=True, exist_ok=True)
start_idx = len(list(crop_dir.glob("*.jpg")))

cam = open_camera()
eng = get_engine(args.backend, gray=False)  # save color crops; grayscale is applied at embed time
for left in range(args.delay, 0, -1):
    print(f"starting in {left}...", flush=True)
    time.sleep(1)
if args.delay:
    print("collecting", flush=True)
saved, last = 0, 0.0
try:
    while saved < args.count:
        frame = cam.capture_array()
        faces = eng.detect(frame)
        now = time.time()
        if len(faces) == 1 and now - last >= args.every:  # exactly one face → unambiguous label
            name = f"{args.label}_{start_idx + saved:05d}.jpg"
            cv2.imwrite(str(crop_dir / name), eng.align(frame, faces[0]))
            if saved % 10 == 0:
                cv2.imwrite(str(raw_dir / name), frame)
            saved, last = saved + 1, now
        if not args.no_window:
            for f in faces:
                x, y, w, h = f[:4].astype(int)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            msg = f"{args.label}: {saved}/{args.count}" + ("  (one face only!)" if len(faces) > 1 else "")
            cv2.putText(frame, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
            cv2.imshow("HALO collect", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        elif saved and saved % 50 == 0 and now == last:
            print(f"{saved}/{args.count}")
finally:
    cam.stop()
    cam.close()
    eng.close()
    cv2.destroyAllWindows()
print(f"saved {saved} crops to {crop_dir}/")
