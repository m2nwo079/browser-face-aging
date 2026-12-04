"""Prepare the HRFAE-style browser speed check (docs/model-plan.md 10-1, 10-9).

1. Exports the generator with random weights (seed 0) to FP32 and FP16 ONNX through
   ml/export_onnx.py, which also runs the WebGPU operator check.
2. Writes a synthetic 128px input (no face, no dataset image), the check ages, and the
   ONNX Runtime CPU reference outputs of both models for those ages.
3. Writes meta.json with file hashes and the pass limits the page applies.

Everything goes to ml/outputs/hrfae_speed/ (not committed).
Usage: .venv/bin/python benchmark/hrfae_speed/prepare.py
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ml/outputs/hrfae_speed"
FP32 = OUT / "hrfae_random.onnx"
FP16 = OUT / "hrfae_random_fp16.onnx"
# Normalized ages: both ends of the contract range and one inner value.
CHECK_AGES = [-1.0, 0.37, 1.0]
# Pass limits vs the ONNX Runtime CPU output of the same model, fixed before measuring (docs 10-9).
LIMITS = {"fp32": 1e-3, "fp16": 2e-2}
# Outer band where reflect padding acts first; reported separately from the interior.
BORDER = 8


def synthetic_input(seed=0):
    """Smooth gradients plus seeded noise in [-1, 1], so every border row and column differs."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1, 1, 128), np.linspace(-1, 1, 128), indexing="ij")
    base = np.stack([xx, yy, xx * yy])
    x = 0.6 * base + 0.4 * rng.uniform(-1, 1, (3, 128, 128))
    return np.clip(x, -1, 1).astype(np.float32)[None]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "ml/export_onnx.py"), "--arch", "hrfae", "--random",
                    "--out", str(FP32)], check=True)
    image = synthetic_input()
    image.tofile(OUT / "input.bin")
    for name, path in (("fp32", FP32), ("fp16", FP16)):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        outs = [sess.run(["output"], {"image": image, "age": np.array([a], np.float32)})[0] for a in CHECK_AGES]
        np.concatenate(outs).astype(np.float32).tofile(OUT / f"ref_{name}.bin")
    meta = {
        "onnxruntime_cpu": ort.__version__,
        "models": {"fp32": FP32.name, "fp16": FP16.name},
        "sha256": {FP32.name: sha256(FP32), FP16.name: sha256(FP16), "input.bin": sha256(OUT / "input.bin")},
        "check_ages": CHECK_AGES,
        "timelapse_frames": 15,
        "limits": LIMITS,
        "border": BORDER,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
