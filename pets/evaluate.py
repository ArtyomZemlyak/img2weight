"""Fixed PyTorch reference. No optional parameters or model selection."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from data import OUT

ROOT = Path(__file__).resolve().parent
WEB = OUT.parent
torch.set_num_threads(2)
torch.set_num_interop_threads(1)


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError('duplicate key')
    return dict(pairs)


def tensor(x, shape):
    if not shape:
        if type(x) not in (int,float) or not np.isfinite(float(x)):
            raise ValueError('expected finite number')
        return float(x)
    if type(x) != list or len(x) != shape[0]:
        raise ValueError(f'expected {shape[0]} entries, got {len(x) if type(x)==list else type(x)}')
    return [tensor(item,shape[1:]) for item in x]


def decode(name):
    folder = ROOT/name
    locked = json.loads((folder/'started.txt').read_text().split('\n',1)[1])
    for f,h in locked.items():
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest() == h
    raw = (folder/'answer.txt').read_bytes()
    audit = json.loads((folder/'audit.json').read_text())
    assert audit['answer_sha256'] == hashlib.sha256(raw).hexdigest()
    text = raw.decode('utf-8-sig').strip()
    if text.startswith('```') and text.endswith('```'):
        text = text.split('\n',1)[1][:-3].strip()
    obj = json.loads(text,object_pairs_hook=unique)
    if type(obj) != dict or set(obj)-set('WbKaVd'):
        raise ValueError('expected only W,b,K,a,V,d')
    shapes = dict(W=(3,64), b=(), K=(8,3,9), a=(8,), V=(8,25), d=())
    nets = {}
    for kind,keys in [('linear','Wb'),('cnn','KaVd')]:
        try:
            nets[kind] = [torch.tensor(tensor(obj[k],shapes[k]),dtype=torch.float64) for k in keys]
        except (KeyError,ValueError,TypeError,OverflowError) as err:
            print(name, kind, 'invalid', str(err))
    return nets


def forward(x,params):
    if len(params)==2:
        w,b = params
        return F.avg_pool2d(x,4).flatten(1) @ w.flatten() + b
    k,a,v,d = params
    z = F.relu(F.conv2d(x,k.view(8,3,3,3),a))
    return F.avg_pool2d(z,6).flatten(1) @ v.flatten() + d


def measure(score,y):
    assert np.isfinite(score).all()
    p = (score>0).astype(np.int64)
    cm = np.bincount(y*2+p,minlength=4).reshape(2,2)
    return dict(correct=int(cm.trace()),confusion=cm.tolist(),ties=int((score==0).sum()))


def main():
    raw = gzip.decompress(OUT.read_bytes())
    records = np.frombuffer(raw,np.uint8).reshape(2000,3073)
    y = (records[:,0] == 5).astype(np.int64)
    assert y.sum()==1000 and (records[:,0]==3).sum()==1000
    x = torch.tensor(records[:,1:],dtype=torch.float64).view(-1,3,32,32) / 255 - 0.5
    results = dict(test_sha256=hashlib.sha256(raw).hexdigest(),models={})
    weights, scores = {}, {}
    for name in ('astra','antigravity'):
        for kind,params in decode(name).items():
            key = name+'-'+kind
            weights[key] = torch.cat([p.flatten() for p in params]).tolist()
            scores[key] = np.stack([torch.cat([forward(b,params) for b in view.split(32)]).numpy()
                                    for view in (x,x.flip(-1))])
    for kind in ('linear','cnn'):
        names = ['astra-'+kind,'antigravity-'+kind]
        if all(n in scores for n in names):
            scores['mean-'+kind] = (scores[names[0]]+scores[names[1]])/2
    for name,s in scores.items():
        plain,flip = measure(s[0],y),measure(s.mean(axis=0),y)
        results['models'][name] = dict(plain=plain,flip=flip)
        print(name,plain,flip)
    (WEB/'weights.json').write_text(json.dumps(weights,separators=(',',':')))
    (WEB/'results.json').write_text(json.dumps(results,indent=2))
    (ROOT/'scores.gz').write_bytes(gzip.compress(np.stack(list(scores.values())).astype('<f8').tobytes(),mtime=0))


if __name__ == '__main__':
    main()
