"""Evaluate the fixed Nano Banana pipeline. No test inputs are used to construct weights."""
import sys
import hashlib
import json
from atlas import WEB, HERE, ROOT, torch, np, F, previous, synthetic, features, example
from layers import ten, dedicated, factors
from sample import records

def gain_norm(w):
    return w/w.norm(dim=1,keepdim=True).clamp_min(.000001)


def network():
    _,(_,old,_,before)=previous.read_form(WEB/'nano-math.jpg')
    _,(_,k,pred,after)=previous.read_form(WEB/'nano-revise.jpg')
    z=features(synthetic(),k).reshape(180,10,196)
    mu=z.mean(0)
    mean=torch.cat((mu,torch.zeros(10,1)),1)
    w=ten()
    gain=factors()
    nets={'raw':w, 'gain':gain[:,None]*w, 'unit':gain_norm(w), 'source':gain_norm(mean)}
    nine={'before':before,'revised':after,'direct':dedicated(),'source':(mu[9]-mu[:9].mean(0)).reshape(4,7,7)}
    print('gain',gain.numpy().round(3))
    for name,p in nets.items():
        scores=z@p[:,:196].T+p[:,196]
        print('synthetic',name,int((scores.argmax(2)==torch.arange(10)).sum()),'of 1800')
    return old,k,nets,nine


def lock(old,k,nets,nine):
    def sha(v):
        return hashlib.sha256(v).hexdigest()
    tensors={'old':old,'revised':k,**{'ten_'+n:v for n,v in nets.items()},**{'nine_'+n:v for n,v in nine.items()}}
    return dict(weights={n:sha(t.numpy().astype('<f8').tobytes()) for n,t in tensors.items()},
                files={f.name:sha(f.read_bytes()) for f in sorted(WEB.iterdir()) if f.suffix in ('.png','.jpg')},
                rule='Argmax for ten classes. Rank 9 with score_9 minus max of scores 0 to 8. Also report raw score_9.')


def binary(score,y):
    result=previous.rank(score.numpy(),y)
    result['hits1009']=int((y[np.argsort(-score.numpy(),kind='stable')[:1009]]==9).sum())
    return result


def compare(k,ref):
    _,(_,_,pred,_)=previous.read_form(WEB/'nano-revise.jpg')
    z=F.conv2d(ref[None,None],k[:,None],padding=1).relu()[0]
    corr=previous.correlation(pred,z).diag().tolist()
    checked=previous.verify_sheet(k,WEB/'nano-revise.jpg')
    return dict(actual=z.tolist(),pred=pred.tolist(),correlation=corr,checks=checked)


def extension(k):
    from extended import means
    w=ten('wide')
    base=F.normalize(means(k),dim=1)
    return {'wide':w,'balanced':factors('balance')[:,None]*w,
            'normalized':gain_norm(w),'control':torch.cat((base,torch.zeros(10,1)),1)}


def views(x,k,w):
    # Same 9 views as web/engine.mjs. Take the maximum logit per class.
    best=None
    for slope in (0,-.3,.3):
        for width in (1,.85,1.15):
            col=torch.arange(28,dtype=x.dtype)-13.5
            pos=(col-slope*col[:,None])/width+13.5
            i=pos.floor().long()
            d=pos-i
            def gather(ix):
                return x[:,torch.arange(28)[:,None],ix.clamp(0,27)]*((ix>=0)&(ix<28))
            warped=gather(i)*(1-d)+gather(i+1)*d
            y=features(warped,k).flatten(1)@w[:,:196].T+w[:,196]
            best=y if best is None else torch.maximum(best,y)
    return best


def evaluate(old,k,nets,nine):
    x,y=records('t10k')
    assert len(y)==10000 and int((y==9).sum())==1009
    x=torch.tensor(x).double()/255
    z=features(x,k).flatten(1)
    before=features(x,old).flatten(1)
    results={'binary':{},'multi':{}}
    for name,w in nine.items():
        s=(before if name=='before' else z)@w.flatten()
        results['binary'][name]=binary(s,y)
        print(name,results['binary'][name])
    scores={}
    spec={n:([n],1) for n in nets if not n.startswith('prototype')}
    spec.update(views=(['balanced'],9),slants=(['normalized','lean','back'],1),
                slantViews=(['normalized','lean','back'],9),controlSlants=(['control','prototypeLean','prototypeBack'],1),
                controlViews=(['control'],9),controlSlantViews=(['control','prototypeLean','prototypeBack'],9))
    for name,(keys,count) in spec.items():
        w=torch.cat([nets[key] for key in keys],0)
        s=views(x,k,w) if count==9 else z@w[:,:196].T+w[:,196]
        s=s.view(len(x),len(keys),10).amax(1)
        scores[name]=s
        pred=s.argmax(1).numpy()
        cm=np.bincount(y.astype(int)*10+pred,minlength=100).reshape(10,10)
        margin=s[:,9]-s[:,:9].amax(1)
        result=dict(keys=keys,views=count,correct=int(cm.trace()),matrix=cm.tolist(),nine=binary(s[:,9],y),
                    margin=binary(margin,y),tp=int(cm[9,9]),positive=int(cm[:,9].sum()))
        results['multi'][name]=result
        print(name,result['correct'],result['margin'],result['tp'],result['positive'])
    ref=torch.tensor(example()[1]).double()/255
    results['worksheet']=compare(k,ref)
    results['weights']=dict(k=k.tolist(),old=old.tolist(),gain=factors().tolist(),balance=factors('balance').tolist(),nets={name:t.tolist() for name,t in nets.items()},
                            nine={name:t.tolist() for name,t in nine.items()})
    results['ref']=ref.tolist()
    results['examples']=[x[np.flatnonzero(y==d)[0]].tolist() for d in range(10)]
    # Row-major scores, in JSON key order. All 10k examples, 10 columns per model.
    import gzip
    archive=torch.stack(list(scores.values())).numpy().astype('<f8')
    (HERE/'predictions.gz').write_bytes(gzip.compress(archive.tobytes(),mtime=0))
    (WEB/'chain-data.js').write_text('const chain='+json.dumps(results,separators=(',',':'))+';\n',newline='\n')


if __name__=='__main__':
    args=network()
    first=lock(*args)
    archived=json.loads((HERE/'protocol.json').read_text())
    first['files']={n:first['files'][n] for n in archived['files']}
    assert first==archived
    args[2].update(extension(args[1]))
    snapshot=lock(*args)
    snapshot['views']='max over 9 shears and widths for the balanced network only'
    saved=json.loads((HERE/'wide-protocol.json').read_text())
    snapshot['files']={n:snapshot['files'][n] for n in saved['files']}
    assert snapshot==saved
    from slants import groups
    for name,ctrl in groups(args[1]):
        args[2][name]=gain_norm(ten(name))
        args[2]['prototype'+name.title()]=torch.cat([ctrl.flatten(1),torch.zeros(10,1)],1)
    snapshot=lock(*args)
    snapshot['views']='9 views also for the L2-normalized three-head ensemble and matched single and triple controls. Center 5:2 crop for black-padded square slant images.'
    snapshot['slants']='Maximum per class over L2-normalized central, left and right outputs. With one or nine views. Also compare the control using the three input means.'
    if '--test' in sys.argv:
        assert snapshot==json.loads((HERE/'slant-protocol.json').read_text())
        evaluate(*args)
    else:
        folder=ROOT/'cache/trace9'
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'slant-protocol.json').write_text(json.dumps(snapshot,indent=2)+'\n',newline='\n')
