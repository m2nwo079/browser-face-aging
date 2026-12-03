"""Python side of the face alignment pipeline (option A, docs/model-plan.md 6-4).

MediaPipe Face Landmarker (delegate from the config) -> weighted least squares similarity
fit of the multi-point template to the fit_regions landmarks (S3, docs/model-plan.md 6-3-7,
6-3-8) -> 200 px crop with a bilinear warp. The two-eye fit (S0) stays available for
comparison.

The warp is written out by hand (not cv2.warpAffine) so that eval/parity/parity.js can
do exactly the same arithmetic in the browser. All settings come from
eval/parity/align_config.json, shared with the browser page.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "eval/parity/align_config.json").read_text())

_template_bytes = (ROOT / CONFIG["multipoint_template_file"]).read_bytes()
assert hashlib.sha256(_template_bytes).hexdigest() == CONFIG["multipoint_template_sha256"], "template hash mismatch"
TEMPLATE = np.array(json.loads(_template_bytes)["points"], dtype=np.float64)
FIT_IDX = [i for r in CONFIG["fit_regions"] for i in r["indices"]]
FIT_WEIGHTS = [r["dlib_points"] / len(r["indices"]) for r in CONFIG["fit_regions"] for _ in r["indices"]]


def check_model_hash(path=ROOT / CONFIG["model_file"]):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert digest == CONFIG["model_sha256"], f"model hash {digest} != pinned {CONFIG['model_sha256']}"


def make_landmarker():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    assert mp.__version__ == CONFIG["python_mediapipe"], mp.__version__
    check_model_hash()
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(ROOT / CONFIG["model_file"]),
            delegate=BaseOptions.Delegate[CONFIG["delegate"]],
        ),
        num_faces=CONFIG["num_faces"],
    )
    return vision.FaceLandmarker.create_from_options(options)


def detect(landmarker, rgb):
    """rgb: uint8 [H,W,3]. Returns 478 landmarks as float [478,2] in pixels (x*w, y*h), or None."""
    import mediapipe as mp

    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not result.face_landmarks:
        return None
    h, w = rgb.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]], dtype=np.float64)


def eye_centers(points):
    left = points[CONFIG["eye_left_indices"]].mean(axis=0)
    right = points[CONFIG["eye_right_indices"]].mean(axis=0)
    return left, right


def similarity_from_eyes(left, right):
    """(a, b, tx, ty) with dst = [[a, -b], [b, a]] @ src + t, mapping the eyes to the template."""
    tl = np.array(CONFIG["template_left_eye"], dtype=np.float64)
    tr = np.array(CONFIG["template_right_eye"], dtype=np.float64)
    src = complex(*(right - left))
    dst = complex(*(tr - tl))
    z = dst / src
    a, b = z.real, z.imag
    tx = tl[0] - (a * left[0] - b * left[1])
    ty = tl[1] - (b * left[0] + a * left[1])
    return a, b, tx, ty


def similarity_from_points(points, template, idx, weights=None):
    """(a, b, tx, ty) mapping the image to the chip, as similarity_from_eyes returns.

    Weighted least squares fit template -> image (error measured in image coordinates,
    the dlib direction, docs/model-plan.md 6-3-7), then inverted for warp().
    """
    w = np.ones(len(idx)) if weights is None else np.asarray(weights, dtype=np.float64)
    src = template[idx, 0] + 1j * template[idx, 1]
    dst = points[idx, 0] + 1j * points[idx, 1]
    ms, md = (w * src).sum() / w.sum(), (w * dst).sum() / w.sum()
    s, d = src - ms, dst - md
    # image = z * chip + t, with z = a + ib meaning [[a, -b], [b, a]].
    z = (w * np.conj(s) * d).sum() / (w * np.abs(s) ** 2).sum()
    t = md - z * ms
    inv = 1 / z
    ti = -t * inv
    return inv.real, inv.imag, ti.real, ti.imag


def warp(rgb, a, b, tx, ty, size=CONFIG["template_size"]):
    """Bilinear inverse warp. Pixel i covers [i, i+1); centers at i + 0.5. Outside is black."""
    h, w = rgb.shape[:2]
    det = a * a + b * b
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    u, v = xs + 0.5 - tx, ys + 0.5 - ty
    # Inverse of [[a, -b], [b, a]] is [[a, b], [-b, a]] / det.
    sx = (a * u + b * v) / det - 0.5
    sy = (-b * u + a * v) / det - 0.5
    x0, y0 = np.floor(sx), np.floor(sy)
    fx, fy = sx - x0, sy - y0
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    src = rgb.astype(np.float64)

    def tap(yy, xx):
        inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        out = np.zeros((size, size, 3))
        out[inside] = src[yy[inside], xx[inside]]
        return out

    top = tap(y0, x0) * (1 - fx)[..., None] + tap(y0, x0 + 1) * fx[..., None]
    bottom = tap(y0 + 1, x0) * (1 - fx)[..., None] + tap(y0 + 1, x0 + 1) * fx[..., None]
    val = top * (1 - fy)[..., None] + bottom * fy[..., None]
    return np.clip(np.floor(val + 0.5), 0, 255).astype(np.uint8)


def align(landmarker, rgb):
    """Returns (crop uint8 [200,200,3], landmarks [478,2]) or (None, None) if no face."""
    points = detect(landmarker, rgb)
    if points is None:
        return None, None
    return warp(rgb, *similarity_from_points(points, TEMPLATE, FIT_IDX, FIT_WEIGHTS)), points


if __name__ == "__main__":
    # The eyes must land exactly on the template.
    a, b, tx, ty = similarity_from_eyes(np.array([300.0, 410.0]), np.array([420.0, 380.0]))
    for src, key in (((300.0, 410.0), "template_left_eye"), ((420.0, 380.0), "template_right_eye")):
        dst = (a * src[0] - b * src[1] + tx, b * src[0] + a * src[1] + ty)
        assert np.allclose(dst, CONFIG[key]), (dst, CONFIG[key])
    # A multi-point fit of an exact similarity must recover its inverse, with any weights.
    rng = np.random.default_rng(0)
    tmpl = rng.uniform(40, 160, (10, 2))
    z0, t0 = 1.7 * np.exp(0.3j), 120 - 45j
    img_pts = z0 * (tmpl[:, 0] + 1j * tmpl[:, 1]) + t0
    img_pts = np.stack([img_pts.real, img_pts.imag], axis=1)
    a, b, tx, ty = similarity_from_points(img_pts, tmpl, np.arange(10), rng.uniform(0.2, 1.0, 10))
    inv = complex(a, b) * (img_pts[:, 0] + 1j * img_pts[:, 1]) + complex(tx, ty)
    assert np.allclose(np.stack([inv.real, inv.imag], axis=1), tmpl)
    # Identity warp must reproduce the image.
    img = (np.arange(200 * 200 * 3) % 251).astype(np.uint8).reshape(200, 200, 3)
    assert np.array_equal(warp(img, 1.0, 0.0, 0.0, 0.0), img)
    print("ok")
