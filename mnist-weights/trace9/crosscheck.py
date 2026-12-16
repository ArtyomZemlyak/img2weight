"""Evaluate the frozen models on MNIST train except the digit seen on the worksheet."""
import json
from atlas import WEB, HERE, torch, np, example, features
from chain import views
from sample import records
import hashlib

data=json.loads((WEB/'chain-data.js').read_text().split('=',1)[1].strip().rstrip(';'))
protocol=json.loads((HERE/'slant-protocol.json').read_text())
params=data['weights']
def frozen(name,values):
    t=torch.tensor(values,dtype=torch.float64)
    assert hashlib.sha256(t.numpy().astype('<f8').tobytes()).hexdigest()==protocol['weights'][name]
    return t

k=frozen('revised',params['k'])
ids=['slantViews','controlSlantViews','balanced']
groups=[data['multi'][n]['keys'] for n in ids]
layers=[torch.cat([frozen('ten_'+n,params['nets'][n]) for n in keys]) for keys in groups]
idx=example()[0]
x,y=records('train')
assert len(x)==60000
valid=np.arange(len(y))!=idx
x=torch.tensor(x[valid]).double()/255
y=torch.tensor(y[valid],dtype=torch.int64)
w=torch.cat(layers[:2])
def run(batch):
    s=views(batch,k,w).reshape(len(batch),2,3,10).amax(2)
    single=features(batch,k).flatten(1)@layers[2][:,:196].T+layers[2][:,196]
    return torch.cat([s,single[:,None]],1).argmax(2)
pred=torch.cat([run(b) for b in x.split(2000)])
right=(pred==y[:,None])
report=dict(split='train',excluded=idx,total=len(y),correct=dict(zip(ids,right.sum(0).tolist())),
            nanoOnly=int((right[:,0]&~right[:,1]).sum()),controlOnly=int((right[:,1]&~right[:,0]).sum()))
print(report)
(HERE/'crosscheck.json').write_text(json.dumps(report,indent=2)+'\n',newline='\n')
