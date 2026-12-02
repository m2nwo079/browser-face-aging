"""Parity check for the evaluation age model (docs/model-plan.md section 4-6).

Compares, on the same seed-0 val originals (200px), the official mivolo
preprocessing + inference path against eval/age_eval.py MivoloAge, and checks
the [-1, 1] input conversion. No labels are read or printed.

Usage: .venv/bin/python eval/mivolo_parity.py
"""
import csv, random, sys, types
from pathlib import Path
import cv2, numpy as np, torch

ROOT = Path(__file__).resolve().parent.parent
# misc.py imports scipy at module top; the two functions used here do not need it.
fake = types.ModuleType("scipy"); fake.optimize = types.ModuleType("scipy.optimize")
fake.optimize.linear_sum_assignment = None
sys.modules["scipy"] = fake; sys.modules["scipy.optimize"] = fake.optimize
from mivolo.data.misc import prepare_classification_images
from mivolo.model.create_timm_model import create_model
from timm.data import resolve_data_config
sys.path.insert(0, str(ROOT / "eval"))
from age_eval import MivoloAge, CKPT

rows = [r for r in csv.DictReader(open(ROOT / "ml/outputs/split/utkface_split.csv")) if r["subset"] == "val"]
files = [r["file"] for r in random.Random(0).sample(rows, 8)]
paths = [str(ROOT / "data/utkface-cropped/UTKFace" / f) for f in files]

# Official path, as MiVOLO.__init__/predict/fill_in_results do on CPU (half=False on CPU).
state = torch.load(CKPT, map_location="cpu", weights_only=True)
size = state["state_dict"]["pos_embed"].shape[1] * 16
off = create_model(model_name=f"mivolo_d1_{size}", num_classes=1, in_chans=3, pretrained=False,
                   checkpoint_path=str(CKPT), filter_keys=["fds."]).eval()
cfg = resolve_data_config(model=off, use_test_size=True)
print("official input_size", cfg["input_size"], "mean", cfg["mean"], "std", cfg["std"])
bgr = [cv2.imread(p) for p in paths]
x = prepare_classification_images(bgr, size, mean=cfg["mean"], std=cfg["std"])
with torch.no_grad():
    raw = off(x).view(-1)
official = (raw * (state["max_age"] - state["min_age"]) + state["avg_age"]).numpy()
print("raw output range", float(raw.min()), float(raw.max()), "(needs denorm: yes)")

# Ours, fed the same 200px images converted to RGB [-1, 1].
rgb = torch.stack([torch.from_numpy(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255 for b in bgr]) * 2 - 1
for dev in ["cpu", "mps"]:
    ours = MivoloAge(device=dev).predict(rgb).numpy()
    print(f"ours on {dev}: max abs diff vs official {np.abs(ours - official).max():.4f} years")

# Negative control: wrong channel order must change the output.
ours_bgr = MivoloAge(device="cpu").predict(rgb.flip(1)).numpy()
print(f"control, BGR fed to ours: max abs diff {np.abs(ours_bgr - official).max():.4f} years")

# Isolate the resize: give ours the official uint8 224px resize (ours then skips nothing but a 224->224 identity interpolate).
r224 = [cv2.resize(b, (size, size), interpolation=cv2.INTER_LINEAR) for b in bgr]
rgb224 = torch.stack([torch.from_numpy(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255 for b in r224]) * 2 - 1
ours224 = MivoloAge(device="cpu").predict(rgb224).numpy()
print(f"ours with official resize: max abs diff {np.abs(ours224 - official).max():.6f} years")

# [-1, 1] conversion check, no downscaling: the verified [0, 1] path (official
# resize fed as [0, 1], mean/std applied directly) vs MivoloAge.predict on [-1, 1].
m = MivoloAge(device="cpu")
x01 = (rgb224 + 1) / 2
with torch.no_grad():
    legacy = (m.model((x01 - m.mean) / m.std).view(-1) * (m.max_age - m.min_age) + m.avg_age).numpy()
new = m.predict(x01 * 2 - 1).numpy()
print(f"[-1,1] path vs verified [0,1] path: max abs diff {np.abs(new - legacy).max():.6f} years")
