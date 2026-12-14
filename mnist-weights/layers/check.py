"""Reproduce the complete evaluation independently of PyTorch and image decoding."""
import json
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from experiment import test_data
import numpy as np


def forward(x, w, b, arch):
    a = w.reshape(len(b), 784).astype(np.float64)
    if arch == "wn":
        a = a / np.sqrt(np.square(a).sum(1, keepdims=True))
    if len(b) == 10:
        return (x.reshape(len(x), 784) - (0.35 if arch == "dense" else 0)) @ a.T + b
    inputs = np.pad(x, ((0,0), (2,2), (2,2)))
    if arch == "center":
        inputs -= 0.35
    windows = np.lib.stride_tricks.sliding_window_view(inputs, (28,28), axis=(1,2))
    z = windows.reshape(len(x)*25, 784) @ a.T + b
    return z.reshape(len(x), 100, 10).clip(0).max(1)


def main():
    images, labels = test_data(ROOT.parent.parent / "cache/mnist-test")
    saved = json.loads((ROOT / "results.json").read_text())
    browser = (json.loads(subprocess.check_output(["node", str(ROOT/"check_viewer.js")]))
               if "--viewer" in sys.argv else None)
    for name, result in saved.items():
        arch = name.split("-")[1]
        with np.load(ROOT / (name+".npz")) as f:
            w, b = f["V" if arch=="wn" else "W"], f["b"]
        pred = np.concatenate([forward(block/255, w,b,arch).argmax(1)
                               for block in np.array_split(images, 40)])
        matrix = np.bincount(labels*10+pred, minlength=100).reshape(10,10)
        print(name, int(matrix.trace()), "PyTorch", result["correct"])
        np.testing.assert_array_equal(matrix, result["confusion"])
        if browser is not None:
            np.testing.assert_array_equal(pred[:100], browser[name])


if __name__ == "__main__":
    main()
