"""Runs the vehicle-detection pipeline from the notebook on the bundled data.

Loads the trained classifier from svc_pickle.p and the function cells of the
notebook (HOG and colour features, find_cars, heat map, pipeline) as they
are, then runs the pipeline on the six test images and on every frame of
test_video.mp4. Three small adapters let the 2018 code run on current
libraries: the pickle's old module paths are mapped to their current names,
skimage's hog() is given its renamed `visualize` argument, and numpy's
removed `np.int` alias is put back as plain `int`.
"""
import glob
import importlib
import json
import os
import pickle
import sys
import warnings

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label
from skimage.feature import hog as _hog

warnings.filterwarnings("ignore")
np.int = int  # removed in NumPy 1.24; the notebook uses it in find_cars

class _OldPaths(pickle.Unpickler):
    MOVED = {"sklearn.svm.classes": "sklearn.svm", "sklearn.preprocessing.data": "sklearn.preprocessing"}
    def find_class(self, module, name):
        return getattr(importlib.import_module(self.MOVED.get(module, module)), name)

with open("svc_pickle.p", "rb") as f:
    saved = _OldPaths(f, encoding="latin1").load()
svc, X_scaler = saved["svc"], saved["scaler"]
X_scaler.n_features_in_ = X_scaler.mean_.shape[0]
svc.n_features_in_ = svc.coef_.shape[1]

def hog(*args, visualise=False, **kwargs):
    return _hog(*args, visualize=visualise, **kwargs)

ns = {"np": np, "cv2": cv2, "hog": hog, "label": label, "svc": svc, "X_scaler": X_scaler}
cells = ["".join(c["source"]) for c in json.load(open("Vehicle Detection.ipynb"))["cells"] if c["cell_type"] == "code"]
for src in cells:
    body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#")).lstrip()
    if body.startswith("def ") or body.startswith("heat_m = np.zeros"):
        exec(src, ns)

os.makedirs("results", exist_ok=True)
names = sorted(glob.glob("test_images/*.jpg"))
fig, axes = plt.subplots(2, 3, figsize=(15, 6), dpi=110)
fig.patch.set_facecolor("#0d1117")
rows = []
for ax, name in zip(axes.flat, names):
    img = cv2.cvtColor(cv2.imread(name), cv2.COLOR_BGR2RGB)
    ns["heat_m"] = np.zeros(img.shape[:2]).astype(np.int8)   # each test image on its own
    res, raw, _, heat = ns["pipeline"](img, plot=True)
    n = label(heat)[1]
    rows.append((os.path.basename(name), n))
    ax.imshow(res); ax.set_title(f"{os.path.basename(name)}: {n} car(s)", color="#c9d1d9", fontsize=9); ax.axis("off")
fig.tight_layout(); fig.savefig("results/test_images.png", facecolor=fig.get_facecolor())

cap = cv2.VideoCapture("test_video.mp4")
ns["heat_m"] = np.zeros((720, 1280)).astype(np.int8)
frames = with_car = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    _, _, _, heat = ns["pipeline"](cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), plot=True)
    frames += 1
    with_car += label(heat)[1] > 0

with open("results/summary.md", "w") as f:
    f.write("| Test image | Cars found |\n|---|---|\n")
    for n, k in rows:
        f.write(f"| `{n}` | {k} |\n")
    f.write(f"\n`test_video.mp4`: a car found in {with_car} of {frames} frames.\n")
print(open("results/summary.md").read())
sys.exit(0 if frames and with_car / frames > 0.8 and sum(k for _, k in rows) > 0 else 1)
