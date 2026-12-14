"""Use the first Antigravity response as-is, compare with two frozen controls."""
import json
import hashlib
from prepare import ROOT, filters, features, np, torch, F
from evaluate import CACHE, extra_data, test_data, views


def decode():
    raw=(ROOT/'reply.txt').read_text(encoding='utf-8-sig')
    r=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
    b=np.asarray(r['b'],dtype=float)
    if 'W' in r:
        w=np.asarray(r['W'],dtype=float)
    else:
        blocks=np.asarray(r['blocks'],dtype=float)
        index=np.asarray(r['index'])
        assert blocks.ndim==3 and blocks.shape[1:]==(10,10)
        assert index.shape==(24,) and index.dtype.kind=='i'
        assert index.min()>=0 and index.max()<len(blocks)
        assert len(r['gain'])==24
        columns=[]
        for i,g in zip(index,r['gain']):
            assert np.shape(g) in ((),(10,))
            columns.append(blocks[i]*np.asarray(g,dtype=float))
        w=np.concatenate(columns,axis=1)
    assert w.shape==(10,240) and b.shape==(10,)
    assert np.isfinite(w).all() and np.isfinite(b).all()
    return w,b


class CNN(torch.nn.Module):
    def __init__(self,k,w,b):
        super().__init__()
        self.register_buffer('filters',k)
        self.register_buffer('weight',torch.tensor(w,dtype=torch.float32))
        self.register_buffer('bias',torch.tensor(b,dtype=torch.float32))

    def forward(self,x):
        return F.linear(features(x,self.filters),self.weight,self.bias)


@torch.no_grad()
def main():
    w,b=decode()
    k=filters()
    np.savez(ROOT/'linear.npz',W=w,b=b)
    np.savetxt(ROOT/'linear.csv',np.column_stack([b,w]),delimiter=',',fmt='%.12g',
               header=','.join(['b']+['h'+str(i) for i in range(240)]),comments='')
    net=CNN(k,w,b).eval()
    torch.jit.trace(net,torch.zeros(1,1,28,28)).save(str(ROOT/'cnn.pt'))
    model=torch.jit.load(str(ROOT/'cnn.pt')).eval()
    for v,z in zip((model.filters,model.weight,model.bias),(k,net.weight,net.bias)):
        assert torch.equal(v,z)
    print('nonzero',np.count_nonzero(w),'bias',b,'weights',w.min(),w.max(),flush=True)
    stats={}
    for split,data in [('test',test_data(CACHE)),('extra',extra_data())]:
        images,y=data
        x=torch.tensor(images.astype(np.float32)/255)[:,None]
        predictions={m:[] for m in ['agy','equal','pooled','agy9','equal9','pooled9']}
        for batch in x.split(80):
            h=features(views(batch),k).reshape(len(batch),9,240)
            channels=h.reshape(len(batch),9,6,4,10)
            scores={'agy':F.linear(h,model.weight,model.bias),
                    'equal':channels.mean((2,3)),
                    'pooled':channels.amax(3).mean(2)}
            actual=model(batch)
            torch.testing.assert_close(actual,scores['agy'][:,0],rtol=1e-4,atol=.0002)
            np.testing.assert_array_equal(actual.argmax(1).numpy(),
                                         (h[:,0].numpy()@w.T+b).argmax(1))
            for name,val in scores.items():
                predictions[name].append(val[:,0].argmax(1).numpy())
                predictions[name+'9'].append(val.amax(1).argmax(1).numpy())
        pred={key:np.concatenate(seq) for key,seq in predictions.items()}
        with np.load(ROOT.parent/'series'/(split+'-predictions.npz')) as prev:
            for suffix in ('','9'):
                np.testing.assert_array_equal(pred['pooled'+suffix],prev['all_mean'+suffix])
        stats[split]={}
        for name,p in pred.items():
            good=p==y
            ref=pred['equal9' if name.endswith('9') else 'equal']==y
            stats[split][name]=dict(correct=int(good.sum()),n=len(y),
                fixed_vs_equal=int((good&~ref).sum()),lost_vs_equal=int((~good&ref).sum()),
                confusion=np.bincount(y*10+p,minlength=100).reshape(10,10).tolist())
        print(split,{key:row['correct'] for key,row in stats[split].items()},flush=True)
        np.savez_compressed(ROOT/(split+'.npz'),labels=y,**pred)
    (ROOT/'results.json').write_text(json.dumps(stats,indent=2))
    paths=['prompt.txt','reply.txt','../series/all-cnn.png','linear.npz','cnn.pt']
    (ROOT/'hashes.json').write_text(json.dumps(
        {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths},indent=2))


if __name__=='__main__':
    main()
