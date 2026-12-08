"""Turn data/me/*.jpg crops into the enrolled "me" embedding (baseline, no training).

    python3 enroll.py                  # Hailo -> models/me_hailo.npz
    python3 enroll.py --backend cpu    # CPU   -> models/me_cpu.npz
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from halo import enrolled_path, get_engine

ap = argparse.ArgumentParser()
ap.add_argument("--label", default="me")
ap.add_argument("--backend", default=None, choices=["hailo", "cpu"], help="default: FACE_BACKEND in .env")
args = ap.parse_args()
out = enrolled_path(args.backend)

eng = get_engine(args.backend, gray=True)
paths = sorted(Path("data", args.label).glob("*.jpg"))
if not paths:
    raise SystemExit(f"no crops in data/{args.label}/ — run collect.py first")

embs = []
for p in paths:
    crop = cv2.imread(str(p))
    crop = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    embs.append(eng.embed_crop(crop))
embs = np.stack(embs)
mean = embs.mean(0)
mean /= np.linalg.norm(mean)

sims = embs @ mean
np.savez(out, embeddings=embs, mean=mean)
print(f"enrolled {len(embs)} crops -> {out}")
print(f"self-similarity to mean: min {sims.min():.3f}  p5 {np.percentile(sims, 5):.3f}  median {np.median(sims):.3f}")
print("crops furthest from the mean (check these aren't junk):")
for i in np.argsort(sims)[:5]:
    print(f"  {sims[i]:.3f}  {paths[i]}")

eng.close()  # release the Hailo before exit (otherwise teardown can crash)
