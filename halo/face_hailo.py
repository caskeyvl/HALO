"""Hailo-8 face pipeline: SCRFD-10G (detection) + ArcFace-MobileFaceNet (embeddings).

Same interface as face_cpu.FaceEngine: detect(), align(), embed_crop().
Both networks share one VDevice through the HailoRT scheduler.
"""
from pathlib import Path

import cv2
import numpy as np
from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice

MODELS = Path(__file__).resolve().parent.parent / "models"
DET_HEF = MODELS / "scrfd_10g.hef"
REC_HEF = MODELS / "arcface_mobilefacenet.hef"

# Standard ArcFace 5-point template for a 112x112 crop (eyes, nose, mouth corners).
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
STRIDES = (8, 16, 32)
N_ANCHORS = 2


def _nms(boxes, scores, iou_thresh):
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_thresh]
    return keep


class _Net:
    """One HEF configured on the shared VDevice, float32 outputs (HailoRT dequantizes)."""

    def __init__(self, vdev, hef):
        self.model = vdev.create_infer_model(str(hef))
        self.model.input().set_format_type(FormatType.UINT8)
        for o in self.model.outputs:
            o.set_format_type(FormatType.FLOAT32)
        self.in_shape = self.model.input().shape  # (H, W, C)
        self.out_names = [o.name for o in self.model.outputs]
        self.cm = self.model.configure()
        self.configured = self.cm.__enter__()

    def run(self, inputs):
        """inputs: list of uint8 HWC arrays → list of {output_name: float32 array}."""
        bindings = []
        for x in inputs:
            b = self.configured.create_bindings(output_buffers={
                n: np.empty(self.model.output(n).shape, np.float32) for n in self.out_names})
            b.input().set_buffer(np.ascontiguousarray(x))
            bindings.append(b)
        self.configured.run(bindings, 5000)
        return [{n: b.output(n).get_buffer() for n in self.out_names} for b in bindings]

    def close(self):
        self.cm.__exit__(None, None, None)


class FaceEngine:
    def __init__(self, score_thresh=0.5, nms_thresh=0.4, gray=True):
        self.score_thresh, self.nms_thresh, self.gray = score_thresh, nms_thresh, gray
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        self.vdev = VDevice(params)
        self.det = _Net(self.vdev, DET_HEF)
        self.rec = _Net(self.vdev, REC_HEF)
        self.det_size = self.det.in_shape[0]  # 640 (square)
        self._outs = self._group_outputs()
        self._anchor_cache = {}

    def _group_outputs(self):
        """Map stride → (score, bbox, landmark) output names, by channel count and grid size."""
        groups = {}
        for n in self.det.out_names:
            h, _, c = self.det.model.output(n).shape
            stride = self.det_size // h
            kind = {N_ANCHORS: "score", 4 * N_ANCHORS: "bbox", 10 * N_ANCHORS: "kps"}[c]
            groups.setdefault(stride, {})[kind] = n
        return groups

    def _anchors(self, stride):
        if stride not in self._anchor_cache:
            g = self.det_size // stride
            ys, xs = np.mgrid[:g, :g]
            centers = np.stack([xs, ys], -1).reshape(-1, 2).astype(np.float32) * stride
            self._anchor_cache[stride] = np.repeat(centers, N_ANCHORS, axis=0)
        return self._anchor_cache[stride]

    def detect(self, frame):
        """Return (N, 15): x, y, w, h, 5 landmarks (x, y), score — full-frame coords (like YuNet)."""
        h, w = frame.shape[:2]
        scale = self.det_size / max(h, w)
        nh, nw = round(h * scale), round(w * scale)
        inp = np.zeros((self.det_size, self.det_size, 3), np.uint8)  # letterbox, pad bottom/right
        inp[:nh, :nw] = cv2.cvtColor(cv2.resize(frame, (nw, nh)), cv2.COLOR_BGR2RGB)
        out = self.det.run([inp])[0]

        boxes, kpss, scores = [], [], []
        for stride, names in self._outs.items():
            s = out[names["score"]].reshape(-1)
            keep = s >= self.score_thresh
            if not keep.any():
                continue
            a = self._anchors(stride)[keep]
            d = out[names["bbox"]].reshape(-1, 4)[keep] * stride
            k = out[names["kps"]].reshape(-1, 10)[keep] * stride
            boxes.append(np.hstack([a - d[:, :2], a + d[:, 2:]]))
            kpss.append(k + np.tile(a, 5))
            scores.append(s[keep])
        if not boxes:
            return np.empty((0, 15), np.float32)
        boxes, kpss, scores = np.vstack(boxes), np.vstack(kpss), np.concatenate(scores)
        keep = _nms(boxes, scores, self.nms_thresh)
        boxes, kpss, scores = boxes[keep] / scale, kpss[keep] / scale, scores[keep]
        xywh = np.hstack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
        return np.hstack([xywh, kpss, scores[:, None]]).astype(np.float32)

    def align(self, frame, face):
        """112x112 aligned BGR crop from the 5 landmarks."""
        src = face[4:14].reshape(5, 2)
        M, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST, method=cv2.LMEDS)
        crop = cv2.warpAffine(frame, M, (112, 112), borderValue=0)
        if self.gray:
            crop = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return crop

    def embed_crops(self, crops):
        """Batch of aligned BGR crops → (N, 512) L2-normalized embeddings, one Hailo call."""
        if not len(crops):
            return np.empty((0, 512), np.float32)
        outs = self.rec.run([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops])
        e = np.stack([o[self.rec.out_names[0]].reshape(-1) for o in outs])
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    def embed_crop(self, crop):
        return self.embed_crops([crop])[0]

    def close(self):
        """Release the Hailo models and device. Call before exit: leaving it to interpreter teardown can segfault."""
        self.det.close()
        self.rec.close()
        self.vdev.release()
