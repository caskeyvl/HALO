"""CPU face pipeline: YuNet (detection) + SFace (embeddings), via OpenCV.

Same interface the Hailo backend will implement later, so the two can be swapped
and benchmarked against each other.
"""
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent.parent / "models"
DET_MODEL = MODELS / "face_detection_yunet_2023mar.onnx"
REC_MODEL = MODELS / "face_recognition_sface_2021dec.onnx"


class FaceEngine:
    def __init__(self, det_width=640, score_thresh=0.7, gray=True):
        self.det_width = det_width
        self.gray = gray  # match LFW-grayscale negatives + IR night footage
        self.det = cv2.FaceDetectorYN.create(str(DET_MODEL), "", (det_width, det_width), score_thresh, 0.3, 50)
        self.rec = cv2.FaceRecognizerSF.create(str(REC_MODEL), "")

    def detect(self, frame):
        """Return an (N, 15) array of faces in full-frame coords: x, y, w, h, 5 landmarks (x, y), score."""
        h, w = frame.shape[:2]
        scale = w / self.det_width
        small = cv2.resize(frame, (self.det_width, round(h / scale)))
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.det.detect(small)
        if faces is None:
            return np.empty((0, 15), np.float32)
        faces[:, :14] *= scale
        return faces

    def align(self, frame, face):
        """112x112 aligned face crop (what SFace expects)."""
        crop = self.rec.alignCrop(frame, face)
        if self.gray:
            crop = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return crop

    def embed_crop(self, crop):
        """L2-normalized 128-d embedding from an aligned 112x112 crop."""
        f = self.rec.feature(crop).flatten()
        return f / np.linalg.norm(f)

    def close(self):
        pass  # nothing to release; same interface as the Hailo engine
