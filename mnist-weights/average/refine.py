"""Explore only global averaging settings. Select with train[10000:20000]."""
import gzip
from robust import (ROOT, np, torch, F, sources, align, test_data, CACHE, encode,
                    serialize, signed, read_rgb, csv, variants)


def train_slice():
    for k,offset in [("images-idx3",16),("labels-idx1",8)]:
        with gzip.open(CACHE/("train-"+k+"-ubyte.gz")) as f:
            data = np.frombuffer(f.read(),np.uint8,offset=offset)
            yield data.reshape((60000,784) if offset==16 else (60000,))[10000:50000]


def make(q,center,n,slant,spread):
    a = torch.tensor(q[...,1:].reshape(-1,1,28,28)/255,dtype=torch.float32)
    y,x = torch.meshgrid(torch.arange(28)-center,torch.arange(28)-center,indexing='ij')
    mean = torch.zeros_like(a,dtype=torch.float64)
    for w in np.linspace(1-spread,1+spread,3):
        for s in np.linspace(-slant,slant,n):
            grid = torch.stack([(x-y*s)/w,y],-1)/13.5
            moved = F.grid_sample(a,grid[None].expand(len(a),-1,-1,-1),align_corners=True)
            mean += F.normalize(moved,dim=(1,2,3))
    w = F.normalize(mean.reshape(-1,10,784).mean(0),dim=1).numpy()*8
    return w,q[...,0].reshape(-1,10).mean(0)/255


def predict(x,w,b):
    return (x@w.T+b).argmax(1)


def count(x,y,q):
    return int((predict(x,q[:,1:],q[:,0])==y).sum())


@torch.no_grad()
def main():
    raw=sources()
    aligned=align(raw)
    x,y=train_slice()
    val=x[:10000].astype(float)/255
    candidates=[]
    for center in (13.5,14.):
        for n,slant in [(3,.35),(7,.3),(7,.45),(9,.6)]:
            for spread in (.1,.2,.3):
                settings=(center,n,slant,spread)
                q=encode(*make(aligned,*settings))
                candidates.append((count(val,y[:10000],q),settings,q))
    best,settings,q=max(candidates,key=lambda row:row[0])
    with (ROOT/'validation.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['center','n_slants','max_slant','width_spread','correct_of_10000'])
        for score,cfg,_ in candidates:
            wr.writerow([*cfg,score])
    print('chosen on validation',best,settings,flush=True)
    png=ROOT/'selected.png'
    serialize(png,q.reshape(50,157))
    np.testing.assert_array_equal(q,signed(read_rgb(png)).reshape(10,785))
    layer=torch.nn.Linear(784,10)
    layer.weight.copy_(torch.tensor(q[:,1:]/255))
    layer.bias.copy_(torch.tensor(q[:,0]/255))
    pt=png.with_suffix('.pt')
    torch.jit.trace(torch.nn.Sequential(torch.nn.Flatten(),layer).eval(),
                    torch.zeros(1,1,28,28)).save(str(pt))
    model=torch.jit.load(str(pt))
    assert sum(v.numel() for v in model.parameters())==7850
    rows={}
    for i,k in enumerate(('imagegen','nano')):
        rows[k]=encode(*make(aligned[i],*settings))
    rows['first6']=encode(*make(aligned[:,:3],*settings))
    rows['direct']=encode(*make(aligned[:,4:],*settings))
    rows['selected']=q
    w,b=make(aligned,*settings)
    rows['selected-float']=np.column_stack([b,w])
    oldw,oldb=next((v,bias) for k,v,bias in variants(raw) if k=='signed-plain')
    rows['signed-plain-float']=np.column_stack([oldb,oldw])
    rows['signed-plain']=encode(oldw,oldb)
    for k in ('both8','aligned-trim'):
        z=signed(read_rgb(ROOT/(k+'.png'))).reshape(10,785).astype(float)
        z[:,0]-=.35*z[:,1:].sum(1)
        rows[k]=z
    results={k:[] for k in rows}
    for images,labels in (test_data(CACHE),(x[10000:],y[10000:])):
        inp=images.reshape(-1,784).astype(float)/255
        replay=model(torch.tensor(inp,dtype=torch.float32)).numpy()
        np.testing.assert_allclose(replay,(inp@q[:,1:].T+q[:,0])/255,atol=.0002,rtol=.0001)
        np.testing.assert_array_equal(replay.argmax(1),predict(inp,q[:,1:],q[:,0]))
        for k,values in rows.items():
            results[k].append(count(inp,labels,values))
    with (ROOT/'final.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['method','test_correct_10000','holdout_correct_30000'])
        for k,scores in results.items():
            print(k,*scores)
            wr.writerow([k,*scores])


if __name__=='__main__':
    main()
