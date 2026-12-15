"""Directional features. Build tensors exclusively from generated rasters."""
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "series"))
from evaluate import CACHE, extra_data, test_data, read_rgb
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
torch.set_grad_enabled(False)
ROOT = HERE.parents[1]
OUT = ROOT / "cache/feature-run"
PROVIDERS = ("imagegen", "nano")


def source(p, role):
    path = HERE / (p + "-" + role + (".png" if p == "imagegen" else ".jpg"))
    return torch.from_numpy(read_rgb(path).copy()).permute(2, 0, 1).float()[None] / 255


def tiles(p, role, rows):
    x = F.interpolate(source(p, role), (rows * 28, 140), mode="area")[0]
    return x.view(3, rows, 28, 5, 28).permute(1, 3, 0, 2, 4).reshape(-1, 3, 28, 28)


def kernels(p, role='kernels'):
    if p == "fixed":
        k = torch.tensor([[-1., 0, 1], [-2., 0, 2], [-1., 0, 1]]) / 2
        return torch.stack([k, -k, k.T, -k.T])[:, None]
    rgb = F.interpolate(source(p, role), (6, 6), mode="area")[0]
    return (rgb[0]-rgb[2]).view(2,3,2,3).transpose(1,2).reshape(4,1,3,3)


def integrate(g):
    # Least squares potential of inward gradients on a padded torus.
    gx, gy = torch.fft.fft2(F.pad(g, (14,)*4)).unbind(1)
    f = 2 * torch.pi * torch.fft.fftfreq(56)
    deriv = 1j * f
    denom = (f[:,None]**2 + f**2).clamp_min(.01)
    h = torch.fft.ifft2(-(deriv * gx + deriv[:,None] * gy) / denom).real
    h = h[:, None, 14:-14, 14:-14]
    return (h - h.flatten(1).median(1).values[:,None,None,None]).relu()


def oriented(p):
    raw = tiles(p, "normal", 4)[:, :2]
    base = raw.flatten(2).median(-1).values[...,None,None]
    g = base - raw
    g = g.sign() * (g.abs() - .025).relu()
    # DirectX vs OpenGL convention. Keep the more integrable vector field.
    candidates = (g, g * g.new_tensor([1,-1])[None,:,None,None])
    energy = [integrate(a).square().sum().item() for a in candidates]
    print(p, "Y convention test", np.round(energy, 2))
    return candidates[int(np.argmax(energy))]


def resample(t, matrix):
    grid = F.affine_grid(matrix, t.shape, align_corners=False)
    return F.grid_sample(t, grid, align_corners=False)


def register(t, mass):
    # Center of mass and square extent of each set of co-registered channels.
    axis = torch.arange(28.) - 13.5
    totals = torch.stack((mass.sum(1), mass.sum(2)), 1)
    totals /= totals.sum(-1, keepdim=True).clamp_min(1e-8)
    center = (totals * axis).sum(-1)
    cdf = totals.cumsum(-1)
    length = (((cdf >= .01) & (cdf < .99)).sum(-1).amax(1) + 1).float()
    a = torch.eye(2,3).repeat(len(t),1,1)
    a[:,0,0] = a[:,1,1] = (length / 20).clamp(.65, 1.35)
    a[:,:,2] = center / 14
    return resample(t, a)


def variants(t, vector=False):
    # The same geometric prior applies to every class, only at construction time.
    mats = torch.tensor([[[1/w, -s/w, 0.], [r, 1/h, 0.]]
                         for s in (-.48, -.24, 0., .24, .48)
                         for w in (.8, 1., 1.2) for h in (.93, 1.04)
                         for r in (-.15, 0., .15)])
    n = len(t)
    batch = t.repeat(len(mats), 1, 1, 1)
    a = mats.repeat_interleave(n, 0)
    out = resample(batch, a)
    if vector:
        out = torch.einsum("nij,nihw->njhw", a[:,:,:2], out)
    return out


def split(g):
    gx, gy = g.unbind(1)
    return torch.stack((gx, -gx, gy, -gy), 1).relu()


def pool(x, k, size):
    return F.avg_pool2d(F.conv2d(x, k, padding=1).relu(), size)


def readout(x, rule):
    # No MNIST data enter here, including when fitting the synthetic ridge control.
    x = F.normalize(x.flatten(1))
    mean = x.view(-1, 10, x.shape[1]).mean(0)
    if rule == "mean":
        w = F.normalize(mean)
    elif rule == "contrast":
        w = F.normalize(mean - mean.mean(0))
    elif rule == "ridge":
        lhs = x.T @ x / len(x)
        w = torch.linalg.solve(lhs + torch.eye(len(lhs)) * .001, mean.T).T
    elif rule == "raw":
        w = mean
    else:
        raise ValueError(rule)
    return w, torch.zeros(10)


def pack(k, w, b):
    return torch.cat(([k.flatten(),torch.zeros(4)] if k is not None else [])+[w.flatten(),b])


def make():
    ks = {p:kernels(p) for p in (*PROVIDERS,"fixed")}
    for p,k in ks.items():
        print(p, "kernel sums", k.sum((1,2,3)).numpy().round(3))
    normals = {p:oriented(p) for p in PROVIDERS}
    act = tiles("imagegen","activation",8).mean(1).view(4,10,28,28).transpose(0,1)
    models = {}

    def add(name, x, k=None, size=0, rules=("mean","contrast","ridge")):
        for rule in rules:
            w,b = readout(x, rule)
            models[name+"-"+rule] = (pack(k,w,b),size)

    k = ks["imagegen"]
    # This control leaves the generated intensities entirely intact.
    raw = F.avg_pool2d(act, 2).flatten(1)
    models["activation-raw"] = (pack(k, raw, torch.zeros(10)),2)
    a = register(act,act.sum(1))
    for size in (2,4):
        add(f"activation-{size}",F.avg_pool2d(variants(a),size),k,size)

    for p in (*PROVIDERS,"both"):
        g = normals[p] if p in PROVIDERS else torch.cat(list(normals.values()))
        g = register(g, integrate(g)[:,0])
        v = variants(g,vector=True)
        height = integrate(v)
        height = (height / height.flatten(1).amax(1)[:,None,None,None].clamp_min(.001)*1.5).clamp_max(1)
        add(p+"-linear",height)
        # Adjoint directional projection to a single 784 -> 10 linear layer.
        add(p+"-div",F.conv_transpose2d(split(v),ks["imagegen" if p=="both" else p],padding=1))
        choices = ("imagegen","nano","fixed") if p=="both" else (p,)
        for provider in choices:
            key = p+"-"+provider
            k = ks[provider]
            for size in (2,4):
                add(f"{key}-normal-{size}", F.avg_pool2d(split(v),size), k, size)
                add(f"{key}-depth-{size}", pool(height,k,size), k, size)
    # Matched ablations: keep the same generated weights except for one factor.
    g = torch.cat(list(normals.values()))
    k = ks["imagegen"]
    aligned = register(g, integrate(g)[:,0])
    add("no-warp", F.avg_pool2d(split(aligned),4), k,4,("mean",))
    direct = register(g,g.square().sum(1).sqrt())
    add("no-depth", F.avg_pool2d(split(variants(direct, True)),4), k,4,("mean",))
    full = F.avg_pool2d(split(variants(aligned, True)),4)
    add("swap",full[:,[1,0,3,2]],k,4,("mean",))
    add("isotropic",full.mean(1,keepdim=True).expand_as(full),k,4,("mean",))
    return models

def evaluate(models, dataset, predictions=None):
    images,labels = dataset
    x = torch.tensor(images,dtype=torch.float32)[:,None]/255
    y = torch.tensor(labels)
    groups = {}
    for key,(p,size) in models.items():
        groups.setdefault((size,p[:40].numpy().tobytes() if size else b""),[]).append(key)
    result = {}
    for (size,_),names in groups.items():
        basis = models[names[0]][0]
        if size:
            k = basis[:36].reshape(4,1,3,3)
            z = torch.cat([pool(batch,k,size).flatten(1) for batch in x.split(500)])
        else:
            z = x.flatten(1)
        for key in names:
            p = models[key][0]
            w = p[40 if size else 0:-10].view(10,-1)
            pred = F.linear(z,w,p[-10:]).argmax(1)
            if predictions is not None:
                predictions[key] = pred.numpy().astype("u1")
            result[key] = int((pred==y).sum())
    return result


def digest(p):
    return hashlib.sha256(p.numpy().astype("<f4").tobytes()).hexdigest()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    models = make()
    val = evaluate(models,extra_data())
    for name in list(models)[-4:]:
        print(name,val[name])
    for key in ("activation-raw","activation-2-mean","imagegen-imagegen-normal-2-mean",
                "nano-nano-normal-2-mean","both-linear-mean","both-linear-contrast","both-linear-ridge"):
        print(key,val[key])
    table = {name:dict(validation=val[name],pool=size,sha256=digest(p))
             for name,(p,size) in models.items()}
    (OUT/"validation.json").write_text(json.dumps(table,indent=2))
    np.savez(OUT/"models.npz",**{key:p.numpy() for key,(p,size) in models.items()})
