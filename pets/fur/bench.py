"""Generate candidate tensors before touching any test records."""
import csv
import gzip
import json
import hashlib
import sys
from maps import np,torch,F,ROOT,HERE,OUT,NAMES,direct,raster,samples,summary
from dataset import split,reference,bank


def decoded(name,role):
    r,g,b=raster(name,role,20).reshape(3,4,5,4,5).transpose(2,3).reshape(3,2,8,5,5)
    return r[0]-b[0], torch.atan2(g[1]-.5,r[1]-.5), b[1].square()


def frequency(angle,amp):
    c=torch.polar(torch.ones_like(angle)*amp,angle)
    return torch.fft.ifft2(torch.fft.ifftshift(c,dim=(-2,-1))).real


def code(angle):
    # Four unique low spatial frequencies per kernel, two bits per angle.
    v=torch.stack([angle[:,2+i,2+j] for i,j in [(0,1),(1,-1),(1,0),(1,1)]],1)
    return ((v*2/torch.pi).round().long()%4 @ torch.tensor([1,4,16,64])).byte()


def unpack(blob):
    f=torch.zeros((8,5,5),dtype=torch.complex128)
    for n,(i,j) in enumerate([(0,1),(1,-1),(1,0),(1,1)]):
        a=((blob.long()>>(2*n))%4)*torch.pi/2
        f[:,i,j]=torch.polar(torch.ones_like(a),a)
        f[:,-i,-j]=f[:,i,j].conj()
    return torch.fft.ifft2(f).real


def unit(w):
    return w/w.norm().clamp_min(1e-10)


def plans(x,k,z,real):
    models={}
    def add(key,w,center=None):
        b=0. if center is None else float(-(center*w).sum())
        prefix=[k.flatten(),torch.zeros(8)] if key.endswith('-cnn') else []
        models[key]=torch.cat([*prefix,w.flatten(),torch.tensor([b])])
    rgb=[direct(p)[0] for p in NAMES]
    for name,w in zip(NAMES,rgb):
        add(name+'-linear',w)
    add('blend-linear',unit(rgb[0])+unit(rgb[1]))
    pooled=F.avg_pool2d(x.flatten(0,1),4).view(2,-1,3,8,8)
    center,diff=summary(pooled)
    add('proto-linear',diff,center)
    offset=torch.arange(-2,3).square()
    rr=1+offset[:,None]+offset
    blobs={}
    for prefix,activ,role in [('syn',z,'readout'),('real',real,'train')]:
        mu,delta=summary(activ)
        def save(key,w,center=mu):
            add(prefix+key+'-cnn',w,center)
        save('source',delta)
        # Centroid and supervised controls, no new output images.
        a=(activ-mu).flatten(2)
        mat=a.flatten(0,1)
        cov=mat.T@mat/len(mat)
        reg=torch.eye(len(cov))*cov.diag().mean()
        for scale in (.01,.1,1,10):
            save('ridge'+str(scale),torch.linalg.solve(cov+scale*reg,delta.flatten()).view_as(delta))
        pair=[]
        for name in NAMES:
            w,angle,magnitude=decoded(name,role)
            pair.append(w)
            save(name+'raw',w,None)
            save(name+'map',w)
            save(name+'ac',w-w.mean((1,2),keepdim=True))
            save(name+'sign',w.sign())
            save(name+'spectrum',frequency(angle,magnitude))
            save(name+'sound',frequency(torch.fft.fftshift(torch.fft.fft2(delta),dim=(-2,-1)).angle(),magnitude))
            for power in (0,1,2,4):
                save(name+'phase'+str(power),frequency(angle,rr**(-power/2)))
            save(name+'shift',frequency(angle.roll((2,2),(-2,-1)),1.))
            for count in (25,50,100):
                ids=w.flatten().abs().topk(count).indices
                sparse=torch.zeros_like(w).flatten()
                sparse[ids]=w.flatten()[ids]
                save(name+'top'+str(count),sparse.view_as(w))
            blob=code(angle)
            blobs[prefix+name+'bits-cnn']=blob
            save(name+'bits',unpack(blob),None)
        mean=(unit(pair[0])+unit(pair[1]))/2
        save('blend',mean)
        save('inverted',-mean)
        save('mix',unit(mean)+unit(delta))
    # Estimate covariance only on the training pool, ignoring class labels.
    unlabelled=real.flatten(0,1).flatten(1)
    center=unlabelled.mean(0)
    u=unlabelled-center
    cov=u.T@u/len(u)
    reg=torch.eye(len(cov))*cov.diag().mean()
    for name in ('source','imagegenmap','nanomap','mix','blend','nanotop50','nanobits'):
        w=models['syn'+name+'-cnn'][224:-1]
        for scale in (.01,.1,1,10):
            v=torch.linalg.solve(cov+scale*reg,w)
            add('white'+name+str(scale)+'-cnn',v,center)
    # Try a second complete bank and transfer each readout across banks.
    nk=bank('nano')
    nz=reference(x,nk)
    nc,nd=summary(nz)
    for name in ('source','imagegenmap','nanomap','mix'):
        w=nd if name=='source' else models['syn'+name+'-cnn'][224:-1].reshape_as(nd)
        key='bank'+name+'-cnn'
        add(key,w,nc)
        models[key][:216]=nk.flatten()
    return models,blobs


def forward(x,z,models):
    simple=F.avg_pool2d(x,4).flatten(1)
    hidden=z.flatten(1)
    other=reference(x.view(2,-1,3,32,32),bank('nano')).flatten(0,1).flatten(1)
    return {name:((other if name.startswith('bank') else hidden)@w[224:-1] if len(w)==425 else simple@w[:-1])+w[-1]
            for name,w in models.items()}


def metric(score,y):
    pred=(score>0).long()
    cm=torch.bincount(y*2+pred,minlength=4).reshape(2,2)
    return dict(correct=int(cm.trace()),confusion=cm.tolist(),ties=int((score==0).sum()))


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def export(file,obj):
    file.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')


def labels(n):
    return torch.arange(2).repeat_interleave(n)


def sweep(blob):
    changed=blob.repeat(64,1)
    for i in range(64):
        changed[i,i//8]^=1<<(i%8)
    return torch.stack([unpack(b).flatten() for b in changed])


def radial(x,z,inputs,hidden):
    results={}
    for name,q,ref in [('pixels',F.avg_pool2d(inputs,4),F.avg_pool2d(x.flatten(0,1),4)),
                       ('features',hidden,z.flatten(0,1))]:
        dist=torch.cdist(q.flatten(1),ref.flatten(1)).square().reshape(len(q),2,-1)
        for width in (0,.05,.25,1.):
            if width:
                a=torch.logsumexp(-dist/(width*ref.flatten(1).var(0).sum()),2)
            else:
                a=-dist.min(2).values
            results[f'rbf-{name}-{width}']=a[:,1]-a[:,0]
    return results


def main():
    x,k,z=samples()
    train,val=split()
    models,blobs=plans(x,k,z,reference(train,k))
    vz=reference(val,k).flatten(0,1)
    y=labels(1000)
    dev=forward(val.flatten(0,1),vz,models)
    dev.update(radial(x,z,val.flatten(0,1),vz))
    valcounts={n:metric(s,y)['correct'] for n,s in dev.items()}
    for prefix in ('syn','real','bank'):
        print(prefix,sorted([(v,n) for n,v in valcounts.items() if n.startswith(prefix)],reverse=True)[:6])
    print('compact',[(n,valcounts[n]) for n in blobs])
    compact=max([n for n in blobs if n.startswith('syn')],key=valcounts.get)
    edits=sweep(blobs[compact])
    sweep_val=((vz.flatten(1)@edits.T>0)==y[:,None]).sum(0)
    bit=int(sweep_val.argmin())
    selection=list(json.loads((OUT/'catalog.json').read_text(encoding="utf-8-sig")))
    assert set(selection)<=set(models)
    manifest=dict(selection=selection,weights={n:digest(w.numpy().astype('<f8').tobytes()) for n,w in models.items()},
                  validation=valcounts,compact=compact,bit=bit,validation_flips=sweep_val.tolist())
    if '--test' not in sys.argv:
        export(ROOT/'cache/fur/pretest.json',manifest)
        return
    assert manifest==json.loads((HERE/'freeze.json').read_text(encoding='utf-8'))
    test(k,models,blobs,manifest,edits)

def test(k,models,blobs,manifest,edits):
    raw=gzip.decompress((OUT.parent/'test.gz').read_bytes())
    original=json.loads((OUT.parent/'results.json').read_text())
    assert digest(raw)==original['test_sha256']
    records=torch.tensor(np.frombuffer(raw,np.uint8).reshape(2000,3073).copy())
    x=records[:,1:].reshape(-1,3,32,32)/255.-.5
    y=(records[:,0]==5).long()
    assert y.sum()==1000 and (records[:,0]==3).sum()==1000
    z=reference(x.view(2,-1,3,32,32),k).flatten(0,1)
    direct=forward(x,z,models)
    flip=x.flip(-1)
    fz=reference(flip.reshape(2,-1,3,32,32),k).flatten(0,1)
    mirror=forward(flip,fz,models)
    sx,_,sz=samples()
    direct.update(radial(sx,sz,x,z))
    mirror.update(radial(sx,sz,flip,fz))
    res={}
    with (HERE/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['model','validation','test','cats','dogs','test_flip','n'])
        for n,s in direct.items():
            a,b=metric(s,y),metric((s+mirror[n])/2,y)
            res[n]=dict(plain=a,flip=b)
            writer.writerow([n,manifest['validation'][n],a['correct'],a['confusion'][0][0],
                             a['confusion'][1][1],b['correct'],2000])
    (OUT/'scores.csv').write_bytes((HERE/'scores.csv').read_bytes())
    for file in HERE.glob('*.txt'):
        (OUT/file.name).write_bytes(file.read_bytes())
    ids=manifest['selection']
    assert manifest['compact']=='synnanobits-cnn'
    bit=manifest['bit']
    edited=z.flatten(1)@edits[bit]
    tiny=dict(bit=bit,correct=metric(edited,y)['correct'],
              changes=int(((edited>0)!=(direct[manifest['compact']]>0)).sum()))
    print('compact flip',tiny)
    (OUT/'phase.bin').write_bytes(bytes(blobs[manifest['compact']].tolist()))
    data=dict(tiny=tiny,models={n:res[n] for n in ids},weights={n:models[n].tolist() for n in ids})
    (OUT/'models.json').write_text(json.dumps(data,separators=(',',':')),encoding='utf-8')
    scores=torch.stack([torch.stack((direct[n],mirror[n])) for n in ids])
    (HERE/'scores.gz').write_bytes(gzip.compress(scores.numpy().astype('<f8').tobytes(),mtime=0))
    for n in ids:
        print(n,res[n]['plain']['correct'],res[n]['flip']['correct'])


if __name__=='__main__':
    main()
