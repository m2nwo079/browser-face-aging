"""ArcFace identity embedding with onnxruntime only (docs/model-plan.md 4-7, option B).

Reimplements the insightface 2.1 inference path (library code is MIT) for the buffalo_l
pack: SCRFD det_10g face detection with 5 keypoints -> similarity alignment to the
ArcFace 5-point template at 112 px -> w600k_r50 embedding. The pretrained weights are
for non-commercial research only; they are used for evaluation and never shipped.

Input images are BGR uint8, as in insightface. Settings follow 4-7-1: the insightface 2.1
default detector sizes (128, 128) and (640, 640) with merged candidates, det_thresh 0.5,
nms 0.4, CPU execution. Aligned 128 px face crops fill the frame and are not found at 640
alone, so the 128 size is required for this project's images.

Parity with the official package: eval/arcface_parity.py.

gender_age() adds the buffalo_l genderage model (insightface 2.1 Attribute.get path, evaluation only,
docs/model-plan.md 10-30): 96 px crop around the first detected box, scale 96 / (1.5 * longer box side),
no rotation, RGB, mean 0, std 1 (normalization is inside the graph). Parity: eval/genderage_parity.py.
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "ml/models/buffalo_l"
MODEL_SHA256 = {
    "det_10g.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    "w600k_r50.onnx": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
}
# insightface 2.1 DEFAULT_DET_SIZES, used when prepare() gets no det_size.
DET_SIZES = ((128, 128), (640, 640))
DET_THRESH = 0.5
NMS_THRESH = 0.4
DET_MEAN, DET_STD = 127.5, 128.0
REC_MEAN, REC_STD = 127.5, 127.5
GENDERAGE_FILE = "genderage.onnx"
GENDERAGE_SHA256 = "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb"
GA_SIZE = 96
STRIDES = (8, 16, 32)
NUM_ANCHORS = 2
REC_SIZE = 112
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


def umeyama(src, dst):
    """3x3 similarity (with scale) mapping src to dst, as skimage's _umeyama."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    num, dim = src.shape
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_d, dst_d = src - src_mean, dst - dst_mean
    a = dst_d.T @ src_d / num
    d = np.ones(dim)
    if np.linalg.det(a) < 0:
        d[dim - 1] = -1
    t = np.eye(dim + 1)
    u, s, v = np.linalg.svd(a)
    rank = np.linalg.matrix_rank(a)
    if rank == 0:
        return np.full((dim + 1, dim + 1), np.nan)
    if rank == dim - 1:
        if np.linalg.det(u) * np.linalg.det(v) > 0:
            t[:dim, :dim] = u @ v
        else:
            keep = d[dim - 1]
            d[dim - 1] = -1
            t[:dim, :dim] = u @ np.diag(d) @ v
            d[dim - 1] = keep
    else:
        t[:dim, :dim] = u @ np.diag(d) @ v
    scale = 1.0 / src_d.var(axis=0).sum() * (s @ d)
    t[:dim, dim] = dst_mean - scale * (t[:dim, :dim] @ src_mean)
    t[:dim, :dim] *= scale
    return t


def nms(dets, thresh=NMS_THRESH):
    """Same greedy NMS as insightface SCRFD.nms (areas use +1)."""
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        w = np.maximum(0.0, np.minimum(x2[i], x2[order[1:]]) - np.maximum(x1[i], x1[order[1:]]) + 1)
        h = np.maximum(0.0, np.minimum(y2[i], y2[order[1:]]) - np.maximum(y1[i], y1[order[1:]]) + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class ArcFace:
    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = model_dir
        for name, digest in MODEL_SHA256.items():
            got = hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
            assert got == digest, f"{name} hash {got} != pinned {digest}"
        # The detector declares 640 px output shapes; other sizes only log warnings (as in insightface).
        ort.set_default_logger_severity(3)
        providers = ["CPUExecutionProvider"]
        self.det = ort.InferenceSession(str(model_dir / "det_10g.onnx"), providers=providers)
        self.rec = ort.InferenceSession(str(model_dir / "w600k_r50.onnx"), providers=providers)
        self.det_input = self.det.get_inputs()[0].name
        self.det_outputs = [o.name for o in self.det.get_outputs()]
        assert len(self.det_outputs) == 9, "det_10g must have 9 outputs (3 strides, kps)"
        self.rec_input = self.rec.get_inputs()[0].name
        self.rec_outputs = [o.name for o in self.rec.get_outputs()]

    def detect(self, img):
        """img: BGR uint8. Returns (dets [n,5] x1 y1 x2 y2 score, kps [n,5,2]) in image pixels."""
        dets_l, kps_l = [], []
        for size in DET_SIZES:
            dets, kps = self._candidates(img, size)
            if len(dets):
                dets_l.append(dets)
                kps_l.append(kps)
        if not dets_l:
            return np.empty((0, 5), np.float32), np.empty((0, 5, 2), np.float32)
        dets = np.vstack(dets_l).astype(np.float32, copy=False)
        order = np.argsort(-dets[:, 4], kind="stable")
        dets, kps = dets[order], np.vstack(kps_l)[order]
        keep = nms(dets)
        return dets[keep], kps[keep]

    def _candidates(self, img, size):
        """Thresholded candidates at one detector size, sorted by score (insightface _detect_candidates)."""
        h, w = img.shape[:2]
        im_ratio, model_ratio = h / w, size[1] / size[0]
        if im_ratio > model_ratio:
            new_h = size[1]
            new_w = int(new_h / im_ratio)
        else:
            new_w = size[0]
            new_h = int(new_w * im_ratio)
        det_scale = new_h / h
        det_img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = cv2.resize(img, (new_w, new_h))
        blob = cv2.dnn.blobFromImage(det_img, 1.0 / DET_STD, size, (DET_MEAN, DET_MEAN, DET_MEAN), swapRB=True)
        outs = self.det.run(self.det_outputs, {self.det_input: np.ascontiguousarray(blob, dtype=np.float32)})
        # Batched models have a leading batch axis on every output.
        outs = [o[0] if o.ndim == 3 else o for o in outs]
        scores_l, boxes_l, kps_l = [], [], []
        for idx, stride in enumerate(STRIDES):
            scores = outs[idx]
            box_d = outs[idx + 3] * stride
            kps_d = outs[idx + 6] * stride
            fh, fw = size[1] // stride, size[0] // stride
            centers = (np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32) * stride).reshape(-1, 2)
            centers = np.stack([centers] * NUM_ANCHORS, axis=1).reshape(-1, 2)
            pos = np.where(scores >= DET_THRESH)[0]
            boxes = np.stack([centers[:, 0] - box_d[:, 0], centers[:, 1] - box_d[:, 1],
                              centers[:, 0] + box_d[:, 2], centers[:, 1] + box_d[:, 3]], axis=-1)
            kps = np.stack([centers[:, i % 2] + kps_d[:, i] for i in range(10)], axis=-1).reshape(-1, 5, 2)
            scores_l.append(scores[pos])
            boxes_l.append(boxes[pos])
            kps_l.append(kps[pos])
        scores = np.vstack(scores_l)
        if scores.size == 0:
            return np.empty((0, 5), np.float32), np.empty((0, 5, 2), np.float32)
        order = np.argsort(-scores.ravel(), kind="stable")
        dets = np.hstack((np.vstack(boxes_l) / det_scale, scores)).astype(np.float32, copy=False)[order]
        return dets, (np.vstack(kps_l) / det_scale)[order]

    def align(self, img, kps5):
        m = umeyama(kps5, ARCFACE_DST)[0:2, :]
        return cv2.warpAffine(img, m, (REC_SIZE, REC_SIZE), borderValue=0.0)

    def embed_aligned(self, aligned):
        blob = cv2.dnn.blobFromImages([aligned], 1.0 / REC_STD, (REC_SIZE, REC_SIZE),
                                      (REC_MEAN, REC_MEAN, REC_MEAN), swapRB=True)
        return self.rec.run(self.rec_outputs, {self.rec_input: np.ascontiguousarray(blob, dtype=np.float32)})[0][0]

    def gender_age(self, img):
        """img: BGR uint8. Returns (gender 0 female / 1 male or None, age int or None, raw [3] or None, box [4] or None)."""
        if not hasattr(self, "ga"):
            path = self.model_dir / GENDERAGE_FILE
            got = hashlib.sha256(path.read_bytes()).hexdigest()
            assert got == GENDERAGE_SHA256, f"{GENDERAGE_FILE} hash {got} != pinned {GENDERAGE_SHA256}"
            self.ga = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        dets, _ = self.detect(img)
        if len(dets) == 0:
            return None, None, None, None
        # float32 arithmetic on the float32 box, as insightface does; float64 here shifts warpAffine rounding.
        box = dets[0, :4]
        w, h = box[2] - box[0], box[3] - box[1]
        cx, cy = (box[2] + box[0]) / 2, (box[3] + box[1]) / 2
        scale = GA_SIZE / (max(w, h) * 1.5)
        tx, ty = cx * scale, cy * scale
        m = np.array([[scale, 0, GA_SIZE / 2 - tx], [0, scale, GA_SIZE / 2 - ty]], dtype=np.float64)
        crop = cv2.warpAffine(img, m, (GA_SIZE, GA_SIZE), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(crop, 1.0, (GA_SIZE, GA_SIZE), (0.0, 0.0, 0.0), swapRB=True)
        pred = self.ga.run(None, {self.ga.get_inputs()[0].name: blob})[0][0]
        return int(np.argmax(pred[:2])), int(np.round(pred[2] * 100)), pred.astype(np.float32), box.astype(np.float64)

    def embed(self, img):
        """img: BGR uint8. Returns (embedding [512] or None, kps [5,2] or None, det score or nan)."""
        dets, kps = self.detect(img)
        if len(dets) == 0:
            return None, None, float("nan")
        return self.embed_aligned(self.align(img, kps[0])), kps[0], float(dets[0, 4])


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def to_bgr_uint8(x):
    """[3,H,W] RGB in [-1, 1] (ml/data.py and generator output) -> [H,W,3] BGR uint8."""
    rgb = np.clip(np.rint((np.asarray(x, dtype=np.float64) + 1) / 2 * 255), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb.transpose(1, 2, 0)[:, :, ::-1])


if __name__ == "__main__":
    # Umeyama must recover an exact similarity.
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 100, (5, 2))
    ang, sc, tr = 0.3, 1.7, np.array([5.0, -3.0])
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    t = umeyama(src, sc * src @ rot.T + tr)
    assert np.allclose(t[:2, :2], sc * rot) and np.allclose(t[:2, 2], tr)
    # NMS keeps the higher score and drops a near-duplicate box.
    dets = np.array([[0, 0, 10, 10, 0.9], [1, 1, 11, 11, 0.8], [50, 50, 60, 60, 0.7]], dtype=np.float32)
    assert nms(dets) == [0, 2]
    print("ok")
