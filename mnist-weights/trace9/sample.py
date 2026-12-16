"""Render the first 9 from the numerical MNIST train tensor as a reference."""
import gzip
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / 'web/trace9'
CACHE = ROOT / 'cache/mnist-test'


def records(split):
    def idx(name, offset):
        data = gzip.decompress((CACHE / f'{split}-{name}-ubyte.gz').read_bytes())
        return np.frombuffer(data, np.uint8, offset=offset)
    y = idx('labels-idx1', 8)
    x = idx('images-idx3', 16).reshape(len(y), 28, 28)
    return x, y


def example():
    x,y = records('train')
    i = int(np.flatnonzero(y==9)[0])
    return i,x[i]


if __name__ == '__main__':
    i,x = example()
    print('MNIST train, index',i)
    Image.fromarray(x.repeat(12,0).repeat(12,1)).save(WEB/'input.png')
