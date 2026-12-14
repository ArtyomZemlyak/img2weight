"""Strict decoder and fixed evaluation. Does not launch a generator."""
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from experiment import np, test_data
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(1)


def exact(seq,n):
    if type(seq)!=list or len(seq)!=n:
        raise ValueError(f'expected list of length {n}, got {len(seq) if type(seq)==list else type(seq)}')
    return seq


def numbers(seq,n):
    if any(type(x) not in (int,float) for x in exact(seq,n)):
        raise ValueError('ordinary numbers required')
    values=torch.tensor(seq,dtype=torch.float32)
    if not torch.isfinite(values).all():
        raise ValueError('nonfinite value')
    return values


def patch(p,n,label):
    if type(p)!=list or len(p)<3:
        raise ValueError(f'{label}: patch structure')
    y,x,*rows=p
    if type(x)!=int or type(y)!=int or min(x,y)<0 or y+len(rows)>n:
        raise ValueError(f'{label}: invalid offset or height ({y}, {x}, {len(rows)})')
    out=torch.zeros(n,n)
    for j,row in enumerate(rows):
        if type(row)!=str or not row.isascii() or not row.isdigit() or x+len(row)>n:
            raise ValueError(f'{label}: invalid row {j} at x={x}, width={len(row) if type(row)==str else None}')
        out[y+j,x:x+len(row)]=torch.tensor([int(a)-5 for a in row])
    return out


def build(r,kind):
    nn=torch.nn
    if kind=='linear':
        w=torch.stack([patch(p,28,f'W[{i}]') for i,p in enumerate(exact(r['W'],10))])
        fc=nn.Linear(784,10)
        fc.weight.copy_(w.flatten(1))
        fc.bias.copy_(numbers(r['b'],10))
        return nn.Sequential(nn.Flatten(),fc)
    k=torch.stack([numbers(row,10) for row in exact(r['K'],4)])
    v=torch.stack([torch.stack([patch(p,7,f'V[{i}][{j}]')
                   for j,p in enumerate(exact(group,4))]) for i,group in enumerate(exact(r['V'],10))])
    conv=nn.Conv2d(1,4,3,padding=1)
    conv.weight.copy_(k[:,:9].reshape(4,1,3,3))
    conv.bias.copy_(k[:,9])
    fc=nn.Linear(196,10)
    fc.weight.copy_(v.flatten(1))
    fc.bias.copy_(numbers(r['d'],10))
    return nn.Sequential(conv,nn.ReLU(),nn.AvgPool2d(4),nn.Flatten(),fc)


def unique(pairs):
    if len(dict(pairs))!=len(pairs):
        raise ValueError('duplicate key')
    return dict(pairs)


@torch.no_grad()
def main():
    raw=(ROOT/'answer.txt').read_bytes()
    text=raw.decode('utf-8-sig').strip()
    if text.startswith('```') and text.endswith('```'):
        text=text.split('\n',1)[1][:-3].strip()
    r=json.loads(text,object_pairs_hook=unique)
    if not isinstance(r,dict) or set(r)-{'W','b','K','V','d'}:
        raise ValueError('unexpected structure')
    stats={'sha256':hashlib.sha256(raw).hexdigest()}
    nets={}
    for kind in ('linear','cnn'):
        try:
            net=build(r,kind).eval()
        except (KeyError,ValueError,TypeError,OverflowError) as e:
            stats[kind]={'invalid':str(e)}
            print(kind,stats[kind])
            continue
        torch.jit.script(net).save(str(ROOT/(kind+'.pt')))
        saved=torch.jit.load(str(ROOT/(kind+'.pt'))).eval()
        assert all(torch.equal(a,b) for a,b in zip(net.parameters(),saved.parameters()))
        np.savez(ROOT/(kind+'.npz'),**{n:v.numpy() for n,v in net.state_dict().items()})
        nets[kind]=saved
    if nets:
        images,y=test_data(ROOT.parent.parent/'cache/mnist-test')
        assert images.shape==(10000,28,28)
        x=torch.tensor(images,dtype=torch.float32)[:,None]/255
        for kind,net in nets.items():
            logits=torch.cat([net(batch) for batch in x.split(128)])
            assert torch.isfinite(logits).all() and logits.shape==(10000,10)
            pred=logits.argmax(1).numpy()
            cm=np.bincount(y*10+pred,minlength=100).reshape(10,10)
            stats[kind]=dict(n=len(y),correct=int(cm.trace()),parameters=sum(p.numel() for p in net.parameters()),
                             ties=int(((logits==logits.amax(1,keepdim=True)).sum(1)>1).sum()),
                             confusion=cm.tolist())
            print(kind,stats[kind]['parameters'],cm.trace(),cm.sum(0),stats[kind]['ties'])
            np.save(ROOT/(kind+'-predictions.npy'),pred)
    (ROOT/'results.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
