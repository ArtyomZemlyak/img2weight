"""Serialize explicit signed parameters as RGB PNG, then evaluate the PNG."""
from pathlib import Path
import csv
import json
import struct
import sys
import zlib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from experiment import area_matrix, read_rgb, report, test_data
import numpy as np


def signed(rgb):
    return rgb[:, :, 0].astype(np.int16) - rgb[:, :, 2].astype(np.int16)


def extract(source, height, width):
    raw = signed(read_rgb(source))
    y = area_matrix(len(raw), height)
    x = area_matrix(raw.shape[1], width)
    return np.rint(y @ raw.astype(np.float32) @ x.T).astype(np.int16)


def serialize(path, values):
    """Lossless signed integer tensor storage, one scalar per RGB triplet."""
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag+data)))

    h, w = values.shape
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    rgb = np.stack((values.clip(0), np.zeros_like(values), (-values).clip(0)), -1)
    rows = b"".join(b"\0" + row.tobytes() for row in rgb.astype(np.uint8))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def unpack(values):
    a = values.astype(np.float64) / 255
    if a.shape in ((16, 40), (224, 140), (56, 70)):
        n = a.shape[1]//5
        blocks = a.reshape(-1, n, 5, n).transpose(0, 2, 1, 3).reshape(-1, n*n)
        return dict(W=blocks[:, 1:], b=blocks[:, 0])
    if a.shape == (30, 25):
        bands = a.reshape(10, 75)
        return dict(W1=bands[:, :63], b1=bands[:, 63], W2=bands[:, 64:74], b2=bands[:, 74])
    raise ValueError(f"Unexpected parameter dimensions: {a.shape}")


def features(images, size=8):
    if size == 28:
        return images.reshape(-1, 784)[:, 1:] / 255
    resize = area_matrix(28, size).astype(np.float64)
    return (resize @ (images.astype(np.float64) / 255) @ resize.T).reshape(-1, size*size)[:, 1:]


def scores(x, params, rule="linear"):
    if "W" in params:
        w = params["W"]
        z = x @ w.T
        if rule == "distance":
            z = 2*z - (w*w).sum(1) - (x*x).sum(1, keepdims=True)
        elif rule == "cosine":
            norm = np.linalg.norm(x, axis=1, keepdims=True) * np.linalg.norm(w, axis=1)
            z = 10*z / np.maximum(norm, 1e-12)
        elif rule != "linear":
            raise ValueError(rule)
        z += params["b"]
        return z.reshape(len(x), -1, 10).max(1)
    hidden = np.maximum(0, x @ params["W1"].T + params["b1"])
    return hidden @ params["W2"].T + params["b2"]


def address(shape, y, x):
    if shape != (30, 25):
        n = shape[1]//5
        i = y//n*5 + x//n
        k = (y%n)*n + x%n
        return ("W", (i, k-1)) if k else ("b", (i,))
    i, k = divmod(y*25+x, 75)
    if k < 63:
        return "W1", (i, k)
    if k == 63:
        return "b1", (i,)
    if k < 74:
        return "W2", (i, k-64)
    return "b2", (i,)


def decode_source(source, name):
    if name.endswith("-head"):
        # Reuse the provider's 640 generated parameters, with no change in values.
        original = source.with_name(name.removesuffix("-head") + ".png")
        layer = signed(read_rgb(original)).reshape(2, 8, 5, 8).transpose(0, 2, 1, 3).reshape(10, 64)
        output = extract(source, 10, 11)
        return np.hstack([layer[:, 1:], layer[:, :1], output]).reshape(30, 25)
    shape = {"mlp": (30, 25), "maxout": (224, 140),
             "distance": (224, 140), "cosine": (56, 70)}.get(name.split("-")[-1], (16, 40))
    return extract(source, *shape)


def shifted_similarities(x, params, n):
    """Max-pool cosine scores over a 3x3 translation grid, using identical weights."""
    d = n//14
    inputs = np.pad(x, ((0, 0), (1, 0))).reshape(-1, n, n)
    padded = np.pad(inputs, ((0, 0), (d, d), (d, d)))
    best = np.full((len(x), 10), -np.inf)
    for y in (0, d, d*2):
        for col in (0, d, d*2):
            view = padded[:, y:y+n, col:col+n].reshape(len(x), -1)[:, 1:]
            np.maximum(best, scores(view, params, "cosine"), out=best)
    return best


def evaluate(models, images, labels):
    results, controls = {}, {}
    inputs = {n: features(images, n) for n in (8, 14, 28)}
    for name, params in models.items():
        kind = name.split("-")[-1]
        n = {"maxout": 28, "distance": 28, "cosine": 14}.get(kind, 8)
        rule = kind if kind in ("distance", "cosine") else "linear"
        x = inputs[n]
        pred = scores(x, params, rule).argmax(1)
        result = results[name] = report(pred, labels)
        print(name, result["correct"], "of", len(labels))
        if "W" not in params:
            continue
        controls[name] = {}
        for score in ("linear", "distance", "cosine"):
            out = scores(x, params, score)
            controls[name][score] = int((out.argmax(1) == labels).sum())
        if n >= 14:
            shifted = shifted_similarities(x, params, n)
            controls[name]["shift"] = int((shifted.argmax(1) == labels).sum())
        assert controls[name][rule] == result["correct"]
    (ROOT / "results.json").write_text(json.dumps(results, indent=2)+"\n")
    (ROOT / "controls.json").write_text(json.dumps(controls, indent=2)+"\n")


def main():
    models = {}
    sources = [*ROOT.glob("*-source.png"), *ROOT.glob("*-source.jpg")]
    for source in sorted(sources, key=lambda p: ("-head-" in p.name, p.name)):
        name = source.stem.removesuffix("-source")
        values = decode_source(source, name)
        shape = values.shape
        path = ROOT / (name + ".png")
        serialize(path, values)
        decoded = signed(read_rgb(path))
        np.testing.assert_array_equal(values, decoded)
        params = models[name] = unpack(decoded)
        np.savez(ROOT / (name + ".npz"), **params)
        seen = set()
        with (ROOT / (name + ".csv")).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["x", "y", "tensor", "row", "column", "R", "G", "B", "value"])
            for y, x in np.ndindex(shape):
                key, pos = address(shape, y, x)
                seen.add((key, pos))
                v = int(decoded[y, x])
                assert params[key][pos] == v/255
                writer.writerow([x, y, key, pos[0], pos[1] if len(pos)>1 else "",
                                 max(0, v), 0, max(0, -v), v/255])
        assert len(seen) == sum(t.size for t in params.values()) == values.size
    images, labels = test_data(ROOT.parent.parent / "cache/mnist-test")
    evaluate(models, images, labels)


if __name__ == "__main__":
    main()
