"""One generated forward pass, tested with fixed spatial registration."""
import json
from itertools import permutations
import torch
from torch.nn import functional as F
from sample import WEB, np, Image, example, records

torch.set_num_threads(2)
torch.set_grad_enabled(False)


def raster(file):
    pixels = torch.from_numpy(np.array(Image.open(file).convert('RGB'))).double()/255
    def row(y,n):
        # Split the canvas on fractional quarter boundaries, no alignment search.
        h = pixels.shape[0]
        area = pixels[round(h*y/4):round(h*(y+1)/4)].permute(2,0,1)
        return F.adaptive_avg_pool2d(area,(n,4*n)).reshape(3,n,4,n).permute(2,0,1,3)
    def signed(y,n):
        p=row(y,n)
        return p[:,0]-p[:,2]
    return row(0,28).mean(1),signed(1,3),row(2,28).mean(1),signed(3,7)


def field_rows(pixels):
    # Locate full rows by the navy frame alone, without checking any labels or predictions.
    h,w,_=pixels.shape
    body=pixels[:,round(w*.057):round(w*.49)]
    ink=((body*255-torch.tensor([20,34,51])).abs().sum(2)>45).double().mean(1)
    groups=np.flatnonzero(np.diff(np.r_[False,ink.numpy()>.6,False])).reshape(-1,2)
    bands=[]
    for lo,hi in groups:
        if bands and lo-bands[-1][1] <= .009*h:
            bands[-1][1]=hi
        else:
            bands.append([lo,hi])
    bands=[(int(l),int(r)) for l,r in bands if r-l>.1*h]
    if len(bands)!=4:
        raise ValueError(f'Cannot locate data panels: {bands}')
    return bands


def read_form(file,register=True):
    pixels = torch.from_numpy(np.array(Image.open(file).convert('RGB'))).double()/255
    h,w,_=pixels.shape
    bands=field_rows(pixels)
    def cell(row,col,n):
        def span(i,extent):
            a=76+148*i
            return slice(round(extent*a),round(extent*(a+140)))
        sy=slice(*bands[row]) if register else span(row,h/672)
        field=pixels[sy,span(col,w/1344)]
        rgb=F.adaptive_avg_pool2d(field.permute(2,0,1),(n,n))
        return (rgb[0]-rgb[2]).round() if row in (1,3) else rgb.mean(0)
    return bands,tuple(torch.stack([cell(row,col,n) for col in range(4)]) for row,n in enumerate([28,3,28,7]))


def verify_sheet(k,file):
    # Manual transcription of the right-hand results, never used in inference.
    printed=json.loads((WEB/'checks.json').read_text(encoding='utf-8-sig'))[file.name]
    written=torch.tensor(printed['matrix']).double().view(4,3,3)
    A=torch.tensor([[1.,1.,0.]]*3)
    probes=torch.stack((A,A.T))
    def products(weights):
        return (weights[:,None]*probes).sum((2,3)).int().tolist()
    checked=products(written)
    matches=int((k==written).sum())
    count=sum(a==b for r,s in zip(checked,printed['answers']) for a,b in zip(r,s))
    print(file.name,'matrix matches',matches,'correct',count,'of 8',checked)
    return dict(**printed,expected=checked,from_colors=products(k),matches=matches,count=count)


def correlation(a,b):
    def unit(v):
        x=v.flatten(1)
        return F.normalize(x-x.mean(1,keepdim=True))
    return unit(a)@unit(b).T


def rank(s,y):
    # ROC AUC with half-credit for ties, no tuned threshold.
    p=s[y==9]
    n=np.sort(s[y!=9])
    auc=float((np.searchsorted(n,p,'left')+np.searchsorted(n,p,'right')).mean()/(2*len(n)))
    top=np.argsort(-s,kind='stable')[:100]
    return dict(auc=auc,hits=int((y[top]==9).sum()),first=int(top[0]),digit=int(y[top[0]]))


def evaluate(file,ref,test,y):
    if '-trace.' in file.name:
        bands=None
        masks,k,pred,w=raster(file)
    else:
        bands,(masks,k,pred,w)=read_form(file)
    def forward(x):
        z=F.conv2d(x[:,None],k[:,None],padding=1).relu()
        return z,F.avg_pool2d(z,4)*w
    actual,contrib=forward(ref[None])
    corr=correlation(pred,actual[0])
    identity=float(corr.diag().mean())
    other=[float(corr[range(4),p].mean()) for p in permutations(range(4)) if all(i!=j for i,j in enumerate(p))]
    copied=correlation(pred,ref[None])[:,0]
    scores=torch.cat([forward(b)[1].sum((2,3)) for b in test.split(128)])
    detail=rank(scores.sum(1).numpy(),y)
    print(file.name,'correlations',corr.diag().numpy().round(3),'mean',round(identity,3),
          'shuffled',round(np.mean(other),3),'copy',round(float(copied.mean()),3),detail)
    print('kernel sums',k.sum((1,2)).numpy().round(3),'fraction in upper half',
          (actual[0,:,:14].sum((1,2))/actual[0].sum((1,2)).clamp_min(1e-10)).numpy().round(3))
    fixed=None
    if bands:
        _,(_,fk,fp,fw)=read_form(file,register=False)
        fs=[]
        for b in test.split(128):
            h=F.conv2d(b[:,None],fk[:,None],padding=1).relu()
            fs.append((F.avg_pool2d(h,4)*fw).sum((1,2,3)))
        fa=F.conv2d(ref[None,None],fk[:,None],padding=1).relu()[0]
        fixed=dict(mean=float(correlation(fp,fa).diag().mean()),**rank(torch.cat(fs).numpy(),y))
        print('bands',bands,'fixed',fixed)
    return dict(rows=bands,fixed=fixed,checks=verify_sheet(k,file) if '-math.' in file.name else None,file=file.name,masks=masks.tolist(),kernels=k.tolist(),pred=pred.tolist(),
                actual=actual[0].tolist(),weights=w.tolist(),contrib=contrib[0].tolist(),
                copy=copied.tolist(),corr=corr.tolist(),mean=identity,shuffled=float(np.mean(other)),**detail)


if __name__=='__main__':
    i,ref=example()
    data,y=records('t10k')
    test=torch.from_numpy(data.copy()).double()/255
    ref=torch.from_numpy(ref.copy()).double()/255
    assert len(y)==10000 and int((y==9).sum())==1009
    base=rank((test*ref).sum((1,2)).numpy(),y)
    print('Raw template',base)
    models={name:evaluate(WEB/file,ref,test,y) for name,file in
            [('ImageGen','imagegen-trace.png'),('Nano Banana','nano-trace.jpg')]}
    forms={mode:{name:evaluate(WEB/f'{stem}-{mode}.{ext}',ref,test,y)
                 for name,stem,ext in [('ImageGen','imagegen','png'),('Nano Banana','nano','jpg')]}
           for mode in ('grid','math')}
    out=dict(index=i,ref=ref.tolist(),models=models,forms=forms,base=base)
    (WEB/'data.js').write_text('const run='+json.dumps(out,separators=(',',':'))+';\n',newline='\n')
