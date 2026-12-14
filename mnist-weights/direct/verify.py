"""Verify exported tensors, metrics, and the two-layer packing independently."""
import json
import csv
from parameters import ROOT, scores, test_data, features, report, read_rgb, signed, unpack
import numpy as np


def main():
    images, labels = test_data(ROOT.parent.parent / "cache/mnist-test")
    results = json.loads((ROOT / "results.json").read_text())
    controls = json.loads((ROOT / "controls.json").read_text())
    assert len(results) == 12
    inputs = {n: features(images, n) for n in (8, 14, 28)}
    for key in results:
        params = unpack(signed(read_rgb(ROOT / (key+".png"))))
        with np.load(ROOT / (key+".npz")) as stored:
            for name, matrix in params.items():
                np.testing.assert_array_equal(matrix, stored[name])
        with (ROOT / (key+".csv")).open() as f:
            seen = set()
            for row in csv.DictReader(f):
                index = tuple(int(row[k]) for k in ("row", "column") if row[k])
                assert params[row["tensor"]][index] == float(row["value"])
                seen.add((row["tensor"], index))
            assert len(seen) == sum(v.size for v in params.values())
        if key.endswith("-head"):
            with np.load(ROOT / (key[:-5]+".npz")) as original:
                np.testing.assert_array_equal(params["W1"], original["W"])
                np.testing.assert_array_equal(params["b1"], original["b"])
        if "W" in params:
            w, b = params["W"], params["b"]
            n = round(np.sqrt(w.shape[1]+1))
            x = inputs[n]
            tiny = x[:32]
            direct = b - np.square(tiny[:, None] - w).sum(-1)
            unit = lambda z: z / np.linalg.norm(z, axis=1, keepdims=True)
            cos = 10*unit(tiny) @ unit(w).T + b
            for name, value in (("cosine", cos), ("distance", direct)):
                expected = value.reshape(32, -1, 10).max(1)
                np.testing.assert_allclose(scores(tiny, params, name), expected, atol=1e-10)
            rule = key.split("-")[-1]
            if rule not in ("distance", "cosine"):
                rule = "linear"
            out = scores(x, params, rule)
            if n >= 14:
                full = np.zeros((len(x), n*n))
                full[:, 1:] = x
                peak = np.full((len(x), 10), -np.inf)
                d = n//14
                for dy in (-d, 0, d):
                    for dx in (-d, 0, d):
                        shifted = np.roll(full.reshape(-1,n,n), (dy,dx), axis=(1,2))
                        if dy:
                            shifted[:, :dy if dy>0 else 0] = 0
                            if dy<0:
                                shifted[:, dy:] = 0
                        if dx:
                            shifted[:, :, :dx if dx>0 else 0] = 0
                            if dx<0:
                                shifted[:, :, dx:] = 0
                        z = scores(shifted.reshape(len(x), -1)[:, 1:], params, "cosine")
                        peak = np.maximum(peak, z)
                assert (peak.argmax(1)==labels).sum() == controls[key]["shift"]
        else:
            h = np.clip(params["W1"] @ inputs[8].T + params["b1"][:, None], 0, None)
            out = (params["W2"] @ h + params["b2"][:, None]).T
        assert report(out.argmax(1), labels) == results[key]
        print(key, "OK")


if __name__ == "__main__":
    main()
