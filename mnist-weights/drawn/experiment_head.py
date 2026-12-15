"""Direct readout of drawn output layers. No fitting or use of MNIST while decoding."""
from inputs import HERE, np, torch, responses
from build import pack, evaluate, extra_data, test_data, CACHE, digest, read_rgb, F
import sys
import json
import hashlib

OUT=HERE.parents[1]/'cache/drawn'
RUNS=['styles','means','latent','soft','balance','refine','equal']


def decode(path):
    rgb = torch.tensor(read_rgb(path).copy(),dtype=torch.float32)
    q = (rgb[:,:,0]-rgb[:,:,2])/255
    # Mean color in each cell. The full returned canvas is used including margins.
    grid = F.adaptive_avg_pool2d(q[None,None], (30,75))[0,0]
    tiles = grid.reshape(2,15,5,15).transpose(1,2).reshape(10,15,15)
    w = torch.stack([tiles[:,y:y+7,x:x+7] for y in [0,8] for x in [0,8]],1)
    return torch.cat([w.flatten(1),tiles[:,7,7:8]],1)


def make():
    z,k = responses()
    def model(head):
        assert head.shape == (10,197)
        return pack(k,head[:,:196],head[:,196]),4
    def add(key,head):
        models[key]=model(head)
        models[key+'-unit']=model(F.normalize(head))
    models={}
    paths={}
    gains={}
    rows=[]
    for mode in RUNS:
        for provider,ext in [('imagegen','png'),('nano','jpg')]:
            key=provider+'-'+mode
            file=HERE/(key+'.'+ext)
            if not file.exists():
                continue
            head=decode(file)
            add(key,head)
            paths[key]=file.name
            rows.append(head)
    add('initial',torch.stack(rows[:4]).mean(0))
    add('average',torch.stack(rows).mean(0))
    add('unlabelled',torch.stack(rows[4:]).mean(0))
    add('paired',torch.stack([decode(HERE/paths['imagegen-'+r]) for r in ('latent','soft')]).mean(0))
    add('soft-pair',torch.stack([decode(HERE/paths[p+'-soft']) for p in ('imagegen','nano')]).mean(0))
    for provider,ext in [('imagegen','png'),('nano','jpg')]:
        file=HERE/(provider+'-gain.'+ext)
        if file.exists():
            rgb=torch.tensor(read_rgb(file).copy(),dtype=torch.float32)
            gain=.5+F.adaptive_avg_pool2d(rgb.mean(-1)[None,None],(2,5)).reshape(10,1)/255
            gains[provider]=gain.flatten().tolist()
            print(provider,'gains',gain.flatten().numpy().round(3))
            models[provider+'-gain']=model(decode(HERE/paths['nano-soft'])*gain)
            paths[provider+'-gain']=file.name
    mean=z.mean((0,1)).flatten(1)
    add('copy',torch.cat([mean/mean.max(),torch.zeros(10,1)],1))
    return models,paths,gains


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    models,paths,gains=make()
    validation=evaluate(models,extra_data())
    for name in models:
        print(name,validation[name])
    data={name:dict(validation=validation[name],sha256=digest(p)) for name,(p,_) in models.items()}
    files=list(paths.values())+['styles.png','means.png','../features/imagegen-kernels.png']
    hashes={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in files}
    publish=list(paths)+[s+'-unit' for s in ('imagegen-soft','nano-soft','imagegen-balance','nano-equal')]
    text=json.dumps(dict(files=paths,hashes=hashes,gains=gains,publish=publish,models=data),indent=2)+'\n'
    if '--test' not in sys.argv:
        (OUT/'validation.json').write_text(text,newline='\n')
        sys.exit()
    if json.loads(text)!=json.loads((HERE/'validation.json').read_text()):
        raise ValueError('Inputs differ from frozen experiment')
    pred={}
    scores=evaluate(models,test_data(CACHE),pred)
    for name,(p,_) in models.items():
        print('test',name,scores[name])
        data[name]['correct']=scores[name]
        data[name]['predicted']=np.bincount(pred[name],minlength=10).tolist()
        if name not in publish:
            continue
        np.save(HERE/(name+'-weights.npy'),p.numpy().astype('<f4'))
        np.save(HERE/(name+'-predictions.npy'),pred[name])
    (HERE/'results.json').write_text(json.dumps(data,indent=2)+'\n',newline='\n')
