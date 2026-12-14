"""Variants after observing bias towards class 1. No MNIST in weight construction."""
from compare import (ROOT, np, torch, F, sources, align, test_data, CACHE, extra_data,
                     fresh, serialize, signed, read_rgb, csv)


def warp(a):
    maps = torch.tensor(a.reshape(-1,1,28,28),dtype=torch.float32)
    y,x = torch.meshgrid(torch.linspace(-1,1,28),torch.linspace(-1,1,28),indexing="ij")
    for w in (.85,1.,1.15):
        for s in (-.35,0.,.35):
            grid = torch.stack([(x-y*s)/w,y],-1)
            moved = F.grid_sample(maps,grid[None].expand(len(maps),-1,-1,-1),align_corners=True)
            yield moved.numpy().reshape(-1,10,784)


def variants(q):
    # Trim 1/8 from both ends at every coordinate independently.
    for label,raw in [('raw',q),('aligned',align(q))]:
        p = raw.reshape(-1,10,785)/255
        trimmed = np.sort(p,axis=0)[8:-8].mean(0)
        yield label+'-trim', trimmed[:,1:], trimmed[:,0]
        if label=='raw':
            continue
        for kind,batch in [('signed',p[:,:,1:]),('positive',p[:,:,1:].clip(0))]:
            # Compare the simple mean with decorrelation using only the spread
            # of the generated filters, including synthetic slants and widths.
            a = np.concatenate(list(warp(batch))).astype(float)
            a *= 8/np.linalg.norm(a,axis=2,keepdims=True)
            mean = a.mean(0)
            err = (a-mean).reshape(-1,784)
            cov = (err.T@err)/len(err)
            for name,r in [('plain',None),('mild',1.),('medium',.25),('strong',.0625)]:
                w = mean if r is None else np.linalg.solve(cov+r*np.eye(784),mean.T).T
                w = w/np.linalg.norm(w,axis=1,keepdims=True)*8
                yield kind+'-'+name,w,p[:,:,0].mean(0)


def encode(w,b):
    vals = np.column_stack([b,w])
    return np.rint(vals*(255/np.abs(vals).max())).astype(np.int16)


@torch.no_grad()
def main():
    layers = {k:encode(w,b) if not k.endswith('-trim') else
              np.rint(255*np.column_stack([b,w])).astype(np.int16)
              for k,w,b in variants(sources())}
    data = [(x.reshape(-1,784)/255,y) for x,y in
            (test_data(CACHE),extra_data(),fresh())]
    with (ROOT/'robust.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['layer','test_correct','extra_correct','fresh_correct'])
        for name,q in layers.items():
            path = ROOT/(name+'.png')
            serialize(path,q.reshape(50,157))
            np.testing.assert_array_equal(q,signed(read_rgb(path)).reshape(10,785))
            layer = torch.nn.Linear(784,10)
            val = torch.tensor(q,dtype=torch.float32)/255
            layer.weight.copy_(val[:,1:])
            offset = .35 if name.endswith('-trim') else 0
            layer.bias.copy_(val[:,0]-offset*val[:,1:].sum(1))
            pt = path.with_suffix('.pt')
            torch.jit.trace(torch.nn.Sequential(torch.nn.Flatten(),layer).eval(),
                            torch.zeros(1,1,28,28)).save(str(pt))
            model = torch.jit.load(str(pt))
            result = []
            for x,y in data:
                scores = ((x-offset)@q[:,1:].T+q[:,0])/255
                output = model(torch.tensor(x,dtype=torch.float32)).numpy()
                np.testing.assert_allclose(scores,output,atol=.0002,rtol=.0001)
                np.testing.assert_array_equal(output.argmax(1),scores.argmax(1))
                result.append(int((scores.argmax(1)==y).sum()))
            print(name,*result,flush=True)
            wr.writerow([name,*result])


if __name__=='__main__':
    main()
