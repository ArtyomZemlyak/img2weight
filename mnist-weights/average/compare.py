"""Reproduce the fixed single-layer comparisons from actual generator outputs."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "series"))
from evaluate import CACHE, PROVIDERS, decode, read_rgb, serialize, signed, test_data, extra_data
import numpy as np
import torch
import torch.nn.functional as F


def sources():
    old = signed(read_rgb(ROOT.parent / "series/all-cnn.png")).reshape(2, 3, 4, 10, 785)
    assert np.array_equal(np.rint(old.mean((0,1,2))), signed(
        read_rgb(ROOT.parent/"series/all-linear.png")).reshape(10,785))
    src = {}
    both = []
    for i, provider in enumerate(PROVIDERS):
        batches = list(old[i])
        for n in range(4,9):
            path = ROOT / (provider + str(n) + (".png" if i == 0 else ".jpg"))
            src[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            batches.append(decode(path, 40).reshape(4,10,785))
        both.append(batches)
    assert len({v.tobytes() for batches in both for v in batches}) == 16
    (ROOT/"hashes.json").write_text(json.dumps(src, indent=2))
    return np.array(both)


def align(q):
    maps = torch.tensor(q[...,1:].reshape(-1,1,28,28), dtype=torch.float64)
    ink = (maps[:,0].clamp_min(0) - 25).clamp_min(0)
    coords = torch.arange(28, dtype=torch.float64)
    mass = torch.stack([ink.sum(1),ink.sum(2)],1)
    cdf = mass.cumsum(-1) / mass.sum(-1,keepdim=True).clamp_min(1)
    center = (mass*coords).sum(-1)/mass.sum(-1).clamp_min(1)
    extent = ((cdf>=.01) & (cdf<.99)).sum(-1).amax(1) + 1
    scale = (extent/20).clamp(.8,1.2)
    y,x = torch.meshgrid(coords-13.5,coords-13.5,indexing="ij")
    grid = torch.stack([x,y],-1)[None]*scale[:,None,None,None]+center[:,None,None,:]
    moved = F.grid_sample(maps,grid/13.5-1,align_corners=True)
    out = q.astype(float)
    out[...,1:] = moved.numpy().reshape(q[...,1:].shape)
    return out


def normalized(q):
    copy = q.copy()
    norms = np.linalg.norm(q[:,1:], axis=1, keepdims=True)
    copy[:,1:] *= norms.mean()/norms
    return copy


def models(q):
    layers = {}
    for n in range(1,9):
        for i,k in enumerate(PROVIDERS):
            layers[k+str(n)] = q[i,:n].mean((0,1))
        layers["both"+str(n)] = q[:,:n].mean((0,1,2))
    layers["direct"] = q[:,4:].mean((0,1,2))
    aligned = align(q)
    layers["aligned"] = aligned.mean((0,1,2))
    layers["equal-norm"] = normalized(layers["aligned"])
    layers["aligned-direct"] = aligned[:,4:].mean((0,1,2))
    return {k:np.rint(v).clip(-255,255).astype(np.int16) for k,v in layers.items()}


def frozen(q):
    layer = torch.nn.Linear(784,10)
    w = torch.tensor(q, dtype=torch.float32)/255
    layer.weight.copy_(w[:,1:])
    layer.bias.copy_(w[:,0] - .35*w[:,1:].sum(1))
    return torch.nn.Sequential(torch.nn.Flatten(),layer).eval()


def fresh():
    for k,offset in [("images-idx3",16),("labels-idx1",8)]:
        with gzip.open(CACHE/("train-"+k+"-ubyte.gz")) as f:
            data = np.frombuffer(f.read(),np.uint8,offset=offset)
            yield data.reshape((60000,28,28) if offset==16 else (60000,))[-10000:]


@torch.no_grad()
def main():
    layers = models(sources())
    exports = ("both8","direct","aligned","equal-norm","aligned-direct")
    loaded = {}
    for name in exports:
        file = ROOT/(name+".png")
        serialize(file,layers[name].reshape(50,157))
        q = signed(read_rgb(file)).reshape(10,785)
        np.testing.assert_array_equal(q,layers[name])
        pt = file.with_suffix(".pt")
        torch.jit.trace(frozen(q),torch.zeros((1,1,28,28))).save(str(pt))
        loaded[name] = torch.jit.load(str(pt))
        assert sum(p.numel() for p in loaded[name].parameters())==7850
    stats = {k:{} for k in layers}
    for split, data in [("test",test_data(CACHE)),("extra",extra_data()),("fresh",fresh())]:
        images,y = data
        x = images.astype(float).reshape(-1,784)/255
        assert len(y)==10000
        for k,q in layers.items():
            logits = (x-.35)@(q[:,1:].T/255) + q[:,0]/255
            pred = logits.argmax(1)
            stats[k][split] = int((pred==y).sum())
            if k in loaded:
                replay = loaded[k](torch.from_numpy(x.astype(np.float32))).numpy()
                np.testing.assert_allclose(logits,replay,atol=.0002,rtol=.0001)
                np.testing.assert_array_equal(pred,replay.argmax(1))
    assert stats["both3"]["test"]==7401 and stats["both3"]["extra"]==7196
    with (ROOT/"scores.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["layer","test_correct","extra_correct","fresh_correct"])
        for k,row in stats.items():
            print(k,*row.values())
            writer.writerow([k,*row.values()])


if __name__=="__main__":
    main()
