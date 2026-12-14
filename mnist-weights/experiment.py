"""PNG -> fixed MNIST classifiers. No training or calibration."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import urllib.request

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"
import numpy as np

ROOT = Path(__file__).resolve().parent
FILES = {
    "t10k-images-idx3-ubyte.gz": ("9fb629c4189551a2d022fa330f9573f3", (2051, 10000, 28, 28)),
    "t10k-labels-idx1-ubyte.gz": ("ec29112dd5afa0611ce80d1b7f02629c", (2049, 10000)),
}


def test_data(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, (digest, header) in FILES.items():
        path = folder / name
        if not path.exists():
            url = "https://storage.googleapis.com/cvdf-datasets/mnist/" + name
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.md5(data).hexdigest() != digest:
                raise ValueError(f"Bad download: {name}")
            path.write_bytes(data)
        data = path.read_bytes()
        if hashlib.md5(data).hexdigest() != digest:
            raise ValueError(f"Wrong MNIST file: {path}")
        raw = gzip.decompress(data)
        if struct.unpack_from(">" + "I" * len(header), raw) != header:
            raise ValueError("Invalid IDX header")
        yield np.frombuffer(raw, np.uint8, offset=4 * len(header)).reshape(header[1:])


def read_rgb(path):
    """Decode original raster. Windows fallback needs no extra packages."""
    try:
        from PIL import Image
    except ImportError:
        ps = r"""
        $ErrorActionPreference = 'Stop'
        Add-Type -AssemblyName System.Drawing
        $img = [Drawing.Bitmap]::new($env:WEIGHTS_PNG)
        $rect = [Drawing.Rectangle]::new(0,0,$img.Width,$img.Height)
        $pixels = $img.LockBits($rect,'ReadOnly','Format32bppArgb')
        $out = [IO.BinaryWriter]::new([Console]::OpenStandardOutput())
        $out.Write([int]$img.Width)
        $out.Write([int]$img.Height)
        $buffer = [byte[]]::new(4*$img.Width*$img.Height)
        [Runtime.InteropServices.Marshal]::Copy($pixels.Scan0,$buffer,0,$buffer.Length)
        $out.Write($buffer)
        $out.Flush()
        $img.UnlockBits($pixels)
        $img.Dispose()
        """
        raw = subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
            env=dict(os.environ, WEIGHTS_PNG=str(path.resolve())), timeout=30)
        w, h = struct.unpack_from("<II", raw)
        rgb = np.frombuffer(raw, np.uint8, offset=8).reshape(h, w, 4)[:, :, 2::-1]
    else:
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"))
    return rgb


def grayscale(path):
    return read_rgb(path).astype(np.float32) @ np.array([.299, .587, .114], np.float32)


def area_matrix(src, dst):
    edge = np.linspace(0, src, dst + 1)[:, None]
    coverage = np.clip(edge - np.arange(src), 0, 1)
    return (np.diff(coverage, axis=0) * (dst / src)).astype(np.float32)


def decode(path, signed):
    gray = grayscale(path)
    rows = 2 if signed else 8
    h, w = gray.shape
    small = area_matrix(h, 28 * rows) @ gray @ area_matrix(w, 140).T
    tiles = small.reshape(rows, 28, 5, 28).transpose(0, 2, 1, 3).reshape(-1, 10, 28, 28)
    if signed:
        return (tiles - 128) / np.where(tiles >= 128, 127., 128.).astype(np.float32)
    return tiles / 255


def normalize(maps):
    weights = maps.reshape(-1, 10, 784).astype(np.float32)
    norm = np.linalg.norm(weights, axis=-1, keepdims=True)
    if not np.all(norm > 1e-6):
        raise ValueError("Empty neuron")
    return weights / norm


def transformed(weights):
    """Same geometric rule for every neuron. No MNIST input or labels."""
    maps = weights.reshape(-1, 28, 28)
    y, x = np.indices((28, 28), dtype=np.float32)
    ink = np.maximum(maps - .1 * maps.max((1, 2), keepdims=True), 0)
    mass = ink.sum((1, 2), keepdims=True)
    cy = (ink*y).sum((1, 2), keepdims=True) / mass
    cx = (ink*x).sum((1, 2), keepdims=True) / mass
    extent = np.maximum((ink > 0).any(1).sum(1), (ink > 0).any(2).sum(1))
    scale = extent[:, None, None].astype(np.float32) / 20
    padded = np.pad(maps, ((0, 0), (1, 1), (1, 1)))
    index = np.arange(len(maps))[:, None, None]

    def sample(u, v):
        u, v = np.clip(u + 1, 0, 28.9999), np.clip(v + 1, 0, 28.9999)
        i, j = u.astype(int), v.astype(int)
        a, b = u-i, v-j
        top = (1-a)*padded[index, j, i] + a*padded[index, j, i+1]
        bottom = (1-a)*padded[index, j+1, i] + a*padded[index, j+1, i+1]
        return (1-b)*top + b*bottom

    bank = []
    for shear in (0, -.25, .25, -.5, .5):
        for width in (1, .8, 1.2):
            for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                v = y - 14 - dy
                u = (x - 14 - dx - shear*v) / width
                bank.append(normalize(sample(cx + scale*u, cy + scale*v)))
    return np.concatenate(bank)


def predict(images, weights):
    """weights[variant, class, pixel]. Each input has 784 pixels, light on dark."""
    x = np.asarray(images, np.float32).reshape(-1, 784)
    outputs = []
    for start in range(0, len(x), 256):
        logits = x[start:start+256] @ weights.reshape(-1, 784).T
        outputs.append(logits.reshape(len(logits), -1, 10).max(axis=1).argmax(axis=1))
    return np.concatenate(outputs)


def report(pred, labels):
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (labels, pred), 1)
    return dict(correct=int(cm.trace()), total=len(labels), accuracy=float(cm.trace()/len(labels)),
                recall=(cm.diagonal()/cm.sum(axis=1)).round(5).tolist(), confusion=cm.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="imagegen")
    parser.add_argument("--data", type=Path, default=ROOT.parent / "cache/mnist-test")
    args = parser.parse_args()
    models = {}
    sources = {}
    for name in ("signed", "max", "styles"):
        path = ROOT / f"{args.prefix}-{name}.png"
        if path.exists():
            maps = decode(path, name == "signed")
            sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            models[name] = normalize(maps)
    if not models:
        parser.error("No PNGs found for this prefix")
    if "styles" in models and "max" in models:
        models["both"] = np.concatenate([models["max"], models["styles"]])
        models["augmented"] = transformed(models["both"])
        # The first block includes only centering and scale normalization.
        models["centered"] = models["augmented"][:len(models["both"])]
    target = ROOT / f"{args.prefix}.npz"
    np.savez_compressed(target, **models)
    images, labels = test_data(args.data)
    metrics = {}
    with np.load(target, allow_pickle=False) as archive:
        for name, weights in archive.items():
            pred = predict(images / np.float32(255), weights)
            result = metrics[name] = report(pred, labels)
            print(name, weights.shape, f"{result['correct']}/{len(labels)}", result['recall'])
    target.with_suffix(".json").write_text(json.dumps(
        dict(sha256=sources, metrics=metrics), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
