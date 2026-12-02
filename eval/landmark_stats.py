"""Measure where MediaPipe finds eyes, nose and mouth on aligned UTKFace images.

If positions barely vary, the dataset was aligned to a fixed template and the
mean positions become the target points for browser-side alignment.

Usage: .venv/bin/python eval/landmark_stats.py [--n 1000] [--seed 0]
"""

import argparse
import csv
import random
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data/utkface-cropped/UTKFace"
MODEL = ROOT / "ml/models/face_landmarker.task"
OUT_DIR = ROOT / "eval/results/landmark_stats"

# MediaPipe face mesh indices. Left/right are as seen in the image.
# Eye centers use the mean of the two eye corners; check overlays to confirm.
POINTS = {
    "left_eye": (33, 133),
    "right_eye": (362, 263),
    "nose_tip": (1,),
    "mouth_left": (61,),
    "mouth_right": (291,),
}
OVERLAY_COUNT = 8


def keypoints(landmarks, w, h):
    return {
        name: np.mean([[landmarks[i].x * w, landmarks[i].y * h] for i in idx], axis=0)
        for name, idx in POINTS.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    files = sorted(DATA_DIR.glob("*.jpg"))
    sample = random.Random(args.seed).sample(files, min(args.n, len(files)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)))
    rows, failed = [], []
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for path in sample:
            img = Image.open(path).convert("RGB")
            w, h = img.size
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(img)))
            if not result.face_landmarks:
                failed.append(path.name)
                continue
            kp = keypoints(result.face_landmarks[0], w, h)
            rows.append((path.name, w, h, kp))

            if len(rows) <= OVERLAY_COUNT:
                draw = ImageDraw.Draw(img)
                for x, y in kp.values():
                    draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 0, 0))
                img.save(OUT_DIR / f"overlay_{path.name}")

    with open(OUT_DIR / "keypoints.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "w", "h"] + [f"{n}_{a}" for n in POINTS for a in "xy"])
        for name, w, h, kp in rows:
            writer.writerow([name, w, h] + [f"{v:.2f}" for n in POINTS for v in kp[n]])

    sizes = {(w, h) for _, w, h, _ in rows}
    print(f"sampled {len(sample)}, detected {len(rows)}, failed {len(failed)}, image sizes {sizes}")
    print(f"{'point':<12} {'mean_x':>8} {'mean_y':>8} {'std_x':>7} {'std_y':>7}")
    for name in POINTS:
        pts = np.array([kp[name] for *_, kp in rows])
        m, s = pts.mean(0), pts.std(0)
        print(f"{name:<12} {m[0]:8.2f} {m[1]:8.2f} {s[0]:7.2f} {s[1]:7.2f}")

    left = np.array([kp["left_eye"] for *_, kp in rows])
    right = np.array([kp["right_eye"] for *_, kp in rows])
    d = right - left
    dist = np.hypot(d[:, 0], d[:, 1])
    angle = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    print(f"eye distance  mean {dist.mean():.2f}  std {dist.std():.2f}")
    print(f"eye angle deg mean {angle.mean():.2f}  std {angle.std():.2f}")
    print(f"outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
