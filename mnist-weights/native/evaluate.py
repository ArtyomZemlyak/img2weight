"""Evaluate the first returned raster per prompt. No fitting or resampling."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiment import np, test_data
import PIL
from PIL import Image
import torch
from torch.nn import functional as F


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def centers(size, count):
    if size < count:
        raise ValueError("Too few pixels for the declared layout")
    return (2 * np.arange(count) + 1) * size // (2 * count)


def decode(path, cnn):
    cols, rows = (67, 30) if cnn else (157, 50)
    with Image.open(path) as im:
        w, h = im.size
        fmt = im.format
        rgb = np.asarray(im.convert("RGB"))
    pixels = rgb[np.ix_(centers(h, rows), centers(w, cols))]
    q = (pixels[..., 0].astype(np.float32) - pixels[..., 2]) / np.float32(255)
    if cnn:
        flat = q.ravel()
    else:
        by_class = q.reshape(10, 785)
        flat = np.concatenate((by_class[:, 1:].ravel(), by_class[:, 0]))
    meta = dict(file=path.name, sha256=sha(path), width=w, height=h, format=fmt,
                cols=cols, rows=rows, strict=fmt == "PNG" and (w, h) == (cols, rows),
                rgb_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                weights_sha256=hashlib.sha256(flat.astype("<f4").tobytes()).hexdigest())
    return flat, meta, pixels


def scores(x, p, cnn):
    if not cnn:
        return F.linear(x.flatten(1), p[:7840].view(10, 784), p[7840:])
    z = F.conv2d(x[:, None], p[:36].view(4, 1, 3, 3), p[36:40], padding=1)
    z = F.avg_pool2d(z.relu(), 4, 4)
    return F.linear(z.flatten(1), p[40:2000].view(10, 196), p[2000:])


def main():
    for line in (HERE / 'started.txt').read_text(encoding="utf-8-sig").splitlines()[1:]:
        name, digest = line.split()
        if sha(HERE / name) != digest.lower():
            raise ValueError(f"Protocol changed: {name}")
    torch.set_num_threads(2)
    images, labels = test_data(HERE.parents[1] / "cache/mnist-test")
    x = torch.tensor(images, dtype=torch.float32) / 255
    report = {}
    for provider, ext in (("imagegen", "png"), ("nano", "jpg")):
        for arch in ("linear", "cnn"):
            key = f"{provider}-{arch}"
            p, meta, pixels = decode(HERE / f"{key}.{ext}", arch == "cnn")
            logits = scores(x, torch.from_numpy(p), arch == "cnn")
            pred = logits.argmax(1).numpy()
            ties = (logits == logits.amax(1, keepdim=True)).sum(1) > 1
            matrix = np.bincount(10 * labels + pred, minlength=100).reshape(10, 10)
            correct = int(np.sum(pred == labels))
            report[key] = dict(**meta, correct=correct, total=len(labels), ties=int(ties.sum()),
                               predicted=matrix.sum(0).tolist(), confusion=matrix.tolist(),
                               pillow=PIL.__version__, torch=str(torch.__version__))
            print(key, meta["format"], meta["width"], meta["height"], "strict", meta["strict"],
                  correct, "ties", int(ties.sum()), "predicted", matrix.sum(0))
            np.save(HERE / f"{key}-rgb.npy", pixels)
            np.save(HERE / f"{key}-predictions.npy", pred.astype("<i8"))
            np.save(HERE / f"{key}-weights.npy", p.astype("<f4"))
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", newline="\n")


if __name__ == "__main__":
    main()
