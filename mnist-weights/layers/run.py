"""Export an RGB parameter file and classify MNIST from the file alone."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "direct"))
from parameters import area_matrix, read_rgb, serialize, signed, test_data, report
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
DENSE = ("linear", "dense")


def decode(source, count):
    # Split the first logical cell into two equal parts for b and W[0,0].
    raw = signed(read_rgb(source)).astype(np.float32)
    rows = count // 5
    reduced = area_matrix(len(raw), rows * 28) @ raw @ area_matrix(raw.shape[1], 280).T
    halves = reduced.reshape(rows, 28, 5, 28, 2).transpose(0, 2, 1, 3, 4)
    halves = halves.reshape(count, 784, 2)
    q = np.concatenate((halves[:, 0], halves[:, 1:].mean(-1)), axis=1)
    return np.rint(q).astype(np.int16).reshape(count * 5, 157)


def read_network(path, arch):
    count = 10 if arch in DENSE else 40
    raster = signed(read_rgb(path))
    assert raster.shape == (count*5, 157)
    data = raster.reshape(count, 785).astype(np.float32) / 255
    weights = data[:, 1:].copy()
    if arch not in DENSE:
        weights = weights.reshape(count, 1, 28, 28)
    return weights, data[:, 0].copy()


class Network(torch.nn.Module):
    def __init__(self, arch, weights, bias):
        super().__init__()
        self.arch = arch
        self.register_buffer("values", torch.from_numpy(weights))
        self.register_buffer("bias", torch.from_numpy(bias))

    def forward(self, x):
        if self.arch in DENSE:
            return F.linear((x-0.35 if self.arch=="dense" else x).flatten(1), self.values, self.bias)
        kernel = self.values
        if self.arch == "wn":
            kernel = F.normalize(kernel, dim=(1, 2, 3))
        if self.arch == "center":
            y = F.conv2d(F.pad(x, (2,2,2,2))-0.35, kernel, self.bias)
        else:
            y = F.conv2d(x, kernel, self.bias, padding=2)
        y = F.max_pool2d(F.relu(y), kernel_size=5)
        return y.reshape(-1, 4, 10).amax(1)


def independent(x, weights, bias, arch):
    if arch in DENSE:
        return (x.reshape(len(x), 784) - (0.35 if arch=="dense" else 0)) @ weights.T + bias
    kernels = weights.reshape(-1, 784).astype(np.float64)
    if arch == "wn":
        kernels /= np.linalg.norm(kernels, axis=1, keepdims=True)
    padded = np.pad(x, ((0,0), (2,2), (2,2)))
    if arch == "center":
        padded -= 0.35
    peak = np.zeros((len(x), 10))
    for i in range(5):
        for j in range(5):
            window = padded[:, i:i+28, j:j+28].reshape(len(x), 784)
            z = window @ kernels.T + bias
            peak = np.maximum(peak, z.reshape(-1, 4, 10).max(1))
    return peak


@torch.inference_mode()
def main():
    built = {}
    for source in sorted(ROOT.glob("*-source.*")):
        if source.suffix not in (".png", ".jpg") or ".preview." in source.name:
            continue
        name = source.stem.removesuffix("-source")
        arch = name.split("-")[1]
        assert arch in (*DENSE, "cnn", "wn", "center")
        count = 10 if arch in DENSE else 40
        png = ROOT / (name+".png")
        q = decode(source, count)
        serialize(png, q)
        w, b = read_network(png, arch)
        recovered = np.column_stack((b, w.reshape(count, -1)))
        np.testing.assert_array_equal(np.rint(recovered*255), q.reshape(count, 785))
        net = Network(arch, w, b).eval()
        np.savez(ROOT/(name+".npz"), b=b, **{"V" if arch=="wn" else "W":w})
        jit = torch.jit.trace(net, torch.zeros((1,1,28,28)))
        torch.jit.save(jit, str(ROOT/(name+".pt")))
        built[name] = (arch,w,b,hashlib.sha256(source.read_bytes()).hexdigest())
    images, labels = test_data(ROOT.parent.parent / "cache/mnist-test")
    x = images.astype(np.float32) / 255
    results = {}
    for name, (arch,w,b,digest) in built.items():
        net = torch.jit.load(str(ROOT/(name+".pt"))).eval()
        logits = torch.cat([net(batch) for batch in torch.from_numpy(x[:, None]).split(128)]).numpy()
        np.testing.assert_allclose(logits[:96], independent(x[:96], w,b,arch), atol=0.0002, rtol=0.0001)
        stats = report(logits.argmax(1), labels)
        results[name] = dict(source_sha256=digest, parameters=w.size+b.size, **stats)
        print(name, stats["correct"], "of", len(x), flush=True)
    (ROOT/"results.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
