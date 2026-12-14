"""Verify exported weights against the complete test split using a second forward pass."""
import json
from experiment import ROOT, area_matrix, test_data
import numpy as np


def main():
    for src, dst in [(1984, 140), (793, 56), (992, 140), (1586, 224)]:
        matrix = area_matrix(src, dst)
        np.testing.assert_allclose(matrix.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(matrix.sum(0), dst/src, atol=1e-6)
    images, labels = test_data(ROOT.parent / "cache/mnist-test")
    assert labels[:10].tolist() == [7, 2, 1, 0, 4, 1, 4, 9, 5, 9]
    metrics = json.loads((ROOT / "imagegen.json").read_text())["metrics"]
    with np.load(ROOT / "imagegen.npz", allow_pickle=False) as archive:
        for key, weights in archive.items():
            assert weights.shape[1:] == (10, 784)
            np.testing.assert_allclose(np.linalg.norm(weights, axis=-1), 1, atol=1e-6)
            # Regroup neurons by class and evaluate one class at a time.
            x = images.astype(np.float32).reshape(-1, 784) / 255
            scores = np.stack([(x @ w.T).max(1) for w in weights.swapaxes(0, 1)], axis=1)
            pred = scores.argmax(1)
            confusion = np.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
            np.testing.assert_array_equal(confusion, metrics[key]["confusion"])
            assert int(confusion.trace()) == metrics[key]["correct"]
            print(key, int(confusion.trace()), "OK")


if __name__ == "__main__":
    main()
