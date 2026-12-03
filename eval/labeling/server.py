"""Local labeling page for the duplicate and impostor review pairs (docs/model-plan.md 7-5).

Serves eval/labeling/index.html on 127.0.0.1 only. Items come from the two review CSVs,
shuffled together with a fixed seed. Only the side-by-side image is sent to the page:
no similarity, band, source file or file names (UTKFace names contain age and race).

Progress is saved after every label to eval/results/labeling/progress.json (not committed).
Export writes the labels into the label column of both CSVs.

Sets (--set): "review" = band sample + impostor review (7-5, default);
"band-rest" = the remaining 0.8-0.9 pairs (7-7). Each set keeps its own progress file.

Usage: .venv/bin/python eval/labeling/server.py [--set review|band-rest] [--port 8765]
Then open http://127.0.0.1:8765/
"""

import argparse
import csv
import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = Path(__file__).resolve().parent / "index.html"
SETS = {
    "review": ({
        "band": ROOT / "eval/results/duplicates/band_review/band_review.csv",
        "impostor": ROOT / "eval/results/impostor_review/impostor_review.csv",
    }, ROOT / "eval/results/labeling/progress.json"),
    "band-rest": ({
        "rest": ROOT / "eval/results/duplicates/band_08_09_rest/band_08_09_rest.csv",
    }, ROOT / "eval/results/labeling/progress_band_08_09_rest.json"),
}
SOURCES, PROGRESS = SETS["review"]
LABELS = ["same photo", "same person", "different person", "unsure"]
SEED = 0
HOST = "127.0.0.1"


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def load_items():
    """[(item id, image path)], shuffled with a fixed seed across both files."""
    items = []
    for source, path in SOURCES.items():
        header, rows = read_csv(path)
        col = header.index("image")
        items += [(f"{source}:{r[0]}", r[col]) for r in rows]
    items.sort()
    random.Random(SEED).shuffle(items)
    return items




def load_progress():
    return json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {}


def save_progress(labels):
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS.with_suffix(".tmp")
    tmp.write_text(json.dumps(labels, indent=1, sort_keys=True))
    tmp.replace(PROGRESS)


def export(labels):
    """Write labels into the last (label) column of both CSVs. Unlabeled rows stay empty."""
    written = 0
    for source, path in SOURCES.items():
        header, rows = read_csv(path)
        for r in rows:
            r[-1] = labels.get(f"{source}:{r[0]}", "")
            written += bool(r[-1])
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
    return written


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/state":
            return self.send(200, {"items": [i for i, _ in ITEMS], "labels": load_progress(), "choices": LABELS})
        if self.path.startswith("/img/"):
            # Only images listed in the two CSVs, looked up by item id.
            path = IMAGES.get(self.path[len("/img/"):])
            if path is None or not path.is_file():
                return self.send(404, {"error": "unknown image"})
            return self.send(200, path.read_bytes(), "image/png")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        labels = load_progress()
        if self.path == "/api/label":
            if body.get("id") not in IMAGES or body.get("label") not in LABELS:
                return self.send(400, {"error": "bad id or label"})
            labels[body["id"]] = body["label"]
            save_progress(labels)
            return self.send(200, {"labeled": len(labels)})
        if self.path == "/api/export":
            return self.send(200, {"written": export(labels)})
        self.send(404, {"error": "not found"})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=list(SETS), default="review")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    port = args.port
    SOURCES, PROGRESS = SETS[args.set]
    ITEMS = load_items()
    IMAGES = {item_id: ROOT / image for item_id, image in ITEMS}
    print(f"set {args.set}: progress file {PROGRESS.relative_to(ROOT)}")
    print(f"{len(ITEMS)} pairs; open http://{HOST}:{port}/  (Ctrl+C to stop)")
    ThreadingHTTPServer((HOST, port), Handler).serve_forever()
