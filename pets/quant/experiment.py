"""Quantized CIFAR readouts, built with synthetic data before evaluation."""
import csv
import gzip
import hashlib
import json
import struct
import sys
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'fur'))
from maps import np, torch, F, ROOT, NAMES, samples, features
from bench import decoded, metric
from dataset import split

WEB = ROOT/'web/pets/quant'
TYPES = ('1','4','8','t')
RGB = torch.tensor([.299,.587,.114])[None,:,None,None]


def readout(name, kind):
    path = WEB/(name+'-q'+kind+('.png' if name=='imagegen' else '.jpg'))
    a = torch.tensor(np.asarray(Image.open(path).convert('RGB')).copy()).permute(2,0,1)/255.
    a = F.interpolate(a[None], (10,20), mode='area')[0]
    a = a.view(3,2,5,4,5).transpose(2,3).reshape(3,200)
    return a[0]-a[2] if kind=='t' else a.mean(0)*2-1


def radix(kind):
    return 3 if kind=='t' else 1 << int(kind)


def quantize(x, kind):
    n = radix(kind)-1
    return ((x.clamp(-1,1)+1)*(n/2)+.5).floor().long()


def pack(codes, kind):
    base = radix(kind)
    group = 5 if kind=='t' else 8//int(kind)
    padded = F.pad(codes,(0,-len(codes)%group)).view(-1,group)
    return bytes((padded @ (base**torch.arange(group))).tolist())


def unpack(blob,kind,size):
    base = radix(kind)
    group = 5 if kind=='t' else 8//int(kind)
    q = (torch.tensor(list(blob))[:,None]//(base**torch.arange(group)))%base
    return q.flatten()[:size]*(2/(base-1))-1


def signs(x,w):
    # Maximize correlation with the original synthetic scores, one flip at a time.
    # This search only sees 96 synthetic images and their reflections, no labels.
    target = x@w
    bits = quantize(w,'1')
    y = x@(2*bits-1).double()
    for _ in range(200):
        trial = y[:,None]-2*x*(2*bits-1)[None,:]
        dot = (target@trial)/trial.norm(dim=0).clamp_min(1e-12)
        i = dot.argmax()
        if dot[i] <= target@y/y.norm()+1e-10:
            break
        bits[i] = 1-bits[i]
        y = trial[:,i]
    return bits


def tiles(name,role,n):
    path = WEB/(name+'-'+role+('.png' if name=='imagegen' else '.jpg'))
    a = torch.tensor(np.asarray(Image.open(path).convert('RGB')).copy()).double().mean(2)/255.
    cells=F.interpolate(a[None,None], (4*n,4*n),mode='area')[0,0]
    return (2*cells-1).view(4,n,4,n).transpose(1,2).reshape(2,8*n*n)


def paired_banks(x, plot=False):
    for name in NAMES:
        charts=[]
        for kind,values in zip(('1','4'),tiles(name,'kern',3)):
            c=quantize(values,kind)
            k=unpack(pack(c,kind),kind,72).reshape(8,1,3,3)*RGB
            z=features(x.flatten(0,1),k).reshape(2,-1,8,5,5)
            if plot:
                d=z[1].mean(0)-z[0].mean(0)
                charts.append(d/d.abs().max().clamp_min(1e-10))
            yield name,kind,c,k,z
        if plot:
            d=torch.stack(charts).view(4,4,5,5).transpose(1,2).reshape(20,20)
            rgb=torch.stack((d.relu(),0*d,(-d).relu()),-1)
            Image.fromarray((255*rgb).round().byte().numpy().repeat(24,0).repeat(24,1)).save(WEB/(name+'-input.png'))

def generate():
    x,k,z = samples()
    a = z.reshape(-1,200)
    center = a.mean(0)
    gray = k.sum(1).flatten()
    # Full models store scalar kernels operating on the fixed luminance channel.
    codes = {kind:quantize(gray/gray.abs().max(),kind) for kind in TYPES}
    banks = {'common':(k,center)}
    for kind,c in codes.items():
        g = unpack(pack(c,kind),kind,72).reshape(8,1,3,3)*RGB
        banks[kind]=(g,features(x.flatten(0,1),g).flatten(1).mean(0))
    models = {}
    for family in ('draw','round','full','fit'):
        for name in NAMES:
            old = decoded(name,'readout')[0].flatten()
            for kind in (('1',) if family=='fit' else TYPES):
                source = readout(name,kind) if family=='draw' else old
                v = signs(a-center,old) if family=='fit' else quantize(source,kind)
                full = family=='full'
                bank = kind if full else 'common'
                c = torch.cat((codes[kind],v)) if full else v
                payload = pack(c,kind)
                d = unpack(payload,kind,len(c))
                assert torch.equal(quantize(d,kind),c)
                w = d[-200:]
                g,mu = banks[bank]
                if full:
                    assert torch.equal(d[:72].reshape(8,1,3,3)*RGB,g)
                bias = struct.pack('<f',float(-(w@mu)))
                key = 'q'+family+name+kind+'-cnn'
                info = dict(family=family,provider=name,kind=kind,bank=bank,
                            levels=len(v.unique()),nonzero=int((w!=0).sum()),
                            bytes=len(payload),file=key+'.bin')
                models[key]=(info,payload+bias,w,struct.unpack('<f',bias)[0])
    # Follow-up: measure transfers and redraws with freshly generated kernels.
    for name,kind,c,k,z in paired_banks(x):
        bank=name+kind
        mu=z.reshape(-1,200).mean(0)
        banks[bank]=(k,mu)
        for family in ('swap','pair'):
            vals=readout(name,kind) if family=='swap' else tiles(name,'pair',5)[int(kind=='4')]
            v=quantize(vals,kind)
            all_codes=torch.cat((c,v))
            payload=pack(all_codes,kind)
            d=unpack(payload,kind,272)
            assert torch.equal(quantize(d,kind),all_codes)
            w=d[72:]
            bias=struct.pack('<f',float(-(w@mu)))
            key='q'+family+name+kind+'-cnn'
            info=dict(family=family,provider=name,kind=kind,bank=bank,
                      levels=len(v.unique()),nonzero=int((w!=0).sum()),
                      bytes=len(payload),file=key+'.bin')
            models[key]=(info,payload+bias,w,struct.unpack('<f',bias)[0])
    return banks,models


def score(x,banks,models):
    out = {}
    for bank,(k,_) in banks.items():
        z = features(x,k).flatten(1)
        for key,(info,_,w,b) in models.items():
            if info['bank']==bank:
                out[key]=z@w+b
    return out


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8',newline='\n')


def main():
    if '--charts' in sys.argv:
        list(paired_banks(samples()[0],True))
        return
    banks,models = generate()
    _,dev = split()
    validation = score(dev.flatten(0,1),banks,models)
    labels = torch.arange(2).repeat_interleave(1000)
    fixed = {n:dict(sha256=sha(m[1]),correct=metric(validation[n],labels)['correct']) for n,m in models.items()}
    fixed['kernels'] = sha(banks['common'][0].numpy().astype('<f8').tobytes())
    first=json.loads((HERE/'freeze.json').read_text())
    assert all(fixed[n]==v for n,v in first.items())
    phase2={n:v for n,v in fixed.items() if n not in first}
    assert len(phase2)==8
    if '--test' not in sys.argv:
        dest=ROOT/'cache/quant'
        dest.mkdir(exist_ok=True,parents=True)
        write(dest/'followup.json',phase2)
        for n,(info,*_) in models.items():
            print(n,info['levels'],fixed[n]['correct'])
        return
    assert phase2==json.loads((HERE/'followup.json').read_text())
    raw = gzip.decompress((WEB.parent/'test.gz').read_bytes())
    assert sha(raw)==json.loads((WEB.parent/'results.json').read_text())['test_sha256']
    data = torch.tensor(np.frombuffer(raw,np.uint8).reshape(2000,3073).copy())
    x = data[:,1:].reshape(-1,3,32,32)/255.-.5
    y = (data[:,0]==5).long()
    orig,mirror = [score(t,banks,models) for t in (x,x.flip(-1))]
    report = {}
    scores = []
    with (WEB/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['id','validation','test','cats','dogs','test_flip','total','levels','nonzero','packed_without_bias'])
        for n,(info,payload,_,_) in models.items():
            s = torch.stack((orig[n],mirror[n]))
            scores.append(s)
            plain,flip = metric(s[0],y),metric(s.mean(0),y)
            report[n]=dict(**info,metrics=dict(plain=plain,flip=flip))
            writer.writerow([n,fixed[n]['correct'],plain['correct'],plain['confusion'][0][0],
                             plain['confusion'][1][1],flip['correct'],2000,info['levels'],info['nonzero'],info['bytes']])
            (WEB/info['file']).write_bytes(payload)
    write(WEB/'models.json',report)
    (HERE/'scores.gz').write_bytes(gzip.compress(torch.stack(scores).numpy().astype('<f8').tobytes(),mtime=0))


if __name__=='__main__':
    main()
