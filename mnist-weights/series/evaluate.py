"""Batch comparisons of frozen MNIST networks from numeric PNGs. No optimizer."""
from pathlib import Path
import gzip
import hashlib
import json
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"layers"))
from run import decode, serialize, signed, read_rgb, test_data, report
import numpy as np
import torch
import torch.nn.functional as F

CACHE = ROOT.parent.parent/"cache/mnist-test"
PROVIDERS = ("imagegen", "nano")
ROUNDS = ("center", "repeat", "styles")
GROUPS = {}
for start, provider in enumerate(PROVIDERS):
    offset = 3*start
    for j, kind in enumerate(ROUNDS):
        GROUPS[f"{provider}-{kind}"] = [offset+j]
    for n in (2, 3):
        GROUPS[f"{provider}-{n}"] = list(range(offset, offset+n))
GROUPS["pair"] = [0, 3]
GROUPS["all"] = list(range(6))


def extra_data():
    for name, md5, offset, shape in [
        ("train-images-idx3-ubyte.gz","f68b3c2dcbeaaa9fbdd348bbdeb94873",16,(10000,28,28)),
        ("train-labels-idx1-ubyte.gz","d53e105ee54ea40749a09fcbcd1e9432",8,(10000,))]:
        path = CACHE/name
        if not path.exists():
            with urllib.request.urlopen("https://storage.googleapis.com/cvdf-datasets/mnist/"+name,
                                        timeout=90) as r:
                data = r.read()
            if hashlib.md5(data).hexdigest() != md5:
                raise ValueError(name)
            path.write_bytes(data)
        assert hashlib.md5(path.read_bytes()).hexdigest() == md5
        with gzip.open(path) as f:
            f.read(offset)
            yield np.frombuffer(f.read(int(np.prod(shape))), np.uint8).reshape(shape)


def build():
    matrices, files = [], {}
    for provider in PROVIDERS:
        for kind in ROUNDS:
            key = provider+"-"+kind
            png = ROOT/(key+".png")
            if kind=="center":
                png = ROOT.parent/"layers"/png.name
                source = png
            else:
                source = ROOT/(key+"-source."+("png" if provider=="imagegen" else "jpg"))
                q = decode(source, 40)
                serialize(png, q)
                np.testing.assert_array_equal(q, signed(read_rgb(png)))
            files[key] = {"input":source.name, "sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
            matrices.append(signed(read_rgb(png)).reshape(4,10,785))
    packed = np.stack(matrices)
    assert len({m.tobytes() for m in packed}) == 6, "Duplicate bitmap"
    dense = []
    for name, ids in GROUPS.items():
        group = packed[ids]
        avg = np.rint(group.mean(axis=(0,1))).astype(np.int16)
        dense.append(avg)
        if len(ids)>1:
            serialize(ROOT/(name+"-linear.png"), avg.reshape(-1,157))
            serialize(ROOT/(name+"-cnn.png"), group.reshape(-1,157))
    (ROOT/"sources.json").write_text(json.dumps(files, indent=2)+"\n")
    return torch.tensor(packed, dtype=torch.float32)/255, torch.tensor(np.stack(dense), dtype=torch.float32)/255


def views(x):
    angles = [(s, w) for s in (0., -.3, .3) for w in (1., .85, 1.15)]
    # Inverse sampling transform. Identity is used exactly without interpolation.
    theta = x.new_tensor([[[1/w,-s/w,0],[0,1,0]] for s,w in angles[1:]])
    grid = F.affine_grid(theta, (8,1,28,28), align_corners=False)
    grid = grid.reshape(1,8*28,28,2).expand(x.shape[0],-1,-1,-1)
    warped = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return torch.cat((x,warped.reshape(-1,8,28,28)),dim=1).reshape(-1,1,28,28)


def responses(x, p):
    filters = p.reshape(-1,785)
    z = F.conv2d(F.pad(x, (2,2,2,2))-.35, filters[:,1:].reshape(-1,1,28,28), filters[:,0])
    return z.reshape(x.shape[0], -1, 4,10,25).amax((2,4)).relu()


class Ensemble(torch.nn.Module):
    def __init__(self, p, method, augment):
        super().__init__()
        self.register_buffer("parameters_png", p)
        self.method, self.augment = method, augment

    def forward(self, x):
        if self.method=="linear":
            return F.linear(x.flatten(1)-.35, self.parameters_png[:,1:], self.parameters_png[:,0])
        z = responses(views(x) if self.augment else x, self.parameters_png)
        z = z.mean(1) if self.method=="mean" else z.amax(1)
        return z.reshape(x.shape[0], -1,10).amax(1)


def compute(images, p, dense):
    channels, linear = [], []
    for batch in np.array_split(images, 100):
        x = torch.from_numpy(batch.astype(np.float32)/255)[:,None]
        channels.append(responses(views(x), p).reshape(len(x),9,6,10))
        flat = dense.reshape(-1,785)
        linear.append(F.linear(x.flatten(1)-.35, flat[:,1:], flat[:,0]).reshape(len(x),-1,10))
    channels, linear = torch.cat(channels), torch.cat(linear)
    stats = {}
    for j,(name,ids) in enumerate(GROUPS.items()):
        group = channels[:,:,ids]
        mx, avg = group.amax(2), group.mean(2)
        stats[name] = {k:v.argmax(1).numpy() for k,v in {
            "linear":linear[:,j], "max":mx[:,0], "mean":avg[:,0],
            "max9":mx.amax(1), "mean9":avg.amax(1)
        }.items()}
    return stats


@torch.inference_mode()
def main():
    p, dense = build()
    inputs = {}
    results = {}
    for split, dataset in [("test",test_data(CACHE)),("extra",extra_data())]:
        images, labels = dataset
        predictions = compute(images, p, dense)
        inputs[split] = images[:100]
        results[split] = {k:{method:report(pred,labels) for method,pred in preds.items()}
                          for k,preds in predictions.items()}
        print(split,"linear max mean max9 mean9")
        for k,r in results[split].items():
            print(k,*[stats["correct"] for stats in r.values()],flush=True)
        if split=="test":
            assert results[split]["imagegen-center"]["max"]["correct"] == 7949
            assert results[split]["nano-center"]["max"]["correct"] == 7815
        np.savez_compressed(ROOT/(split+"-predictions.npz"),labels=labels,
                            **{k+"_"+m:z for k,out in predictions.items() for m,z in out.items()})
    (ROOT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    for name in ("all","imagegen-3","nano-3"):
        ids = GROUPS[name]
        for method in ("max","mean","max9","mean9","linear"):
            val = dense[list(GROUPS).index(name)] if method=="linear" else p[ids]
            model = Ensemble(val, method.rstrip("9"),method.endswith("9")).eval()
            path = ROOT/(name+"-"+method+".pt")
            torch.jit.trace(model, torch.zeros((1,1,28,28))).save(str(path))
            loaded = torch.jit.load(str(path)).eval()
            for split, batch in inputs.items():
                with np.load(ROOT/(split+"-predictions.npz")) as z:
                    check = loaded(torch.from_numpy(batch.astype(np.float32)/255)[:,None])
                    np.testing.assert_array_equal(check.argmax(1).numpy(),z[name+"_"+method][:100])


if __name__=="__main__":
    main()
