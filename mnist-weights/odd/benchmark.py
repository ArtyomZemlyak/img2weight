"""Freeze a reproducible validation report, then score every frozen candidate."""
from lab import (generate, grid, encode, HERE, OUT, np, torch, CACHE, json,
                 hashlib, digest, evaluate, extra_data, test_data, sys, csv)


def main():
    report=HERE/'freeze.json'
    models=generate()
    choices=json.loads((HERE/'catalog.json').read_text(encoding="utf-8-sig"))
    assert set(choices)<=set(models)
    val=evaluate(models,extra_data())
    inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.iterdir())
            if p.name != 'chart.txt'  # viewer description, written after the freeze
            and (p.suffix in ('.png','.jpg','.txt') or p.name=='catalog.json')}
    details={k:dict(val=val[k],sha256=digest(p)) for k,(p,_) in models.items()}
    manifest=dict(files=inputs,weights=details)
    print(len(details),'candidates,',len(choices),'catalog entries')
    if '--test' not in sys.argv:
        OUT.mkdir(exist_ok=True,parents=True)
        (OUT/'freeze.json').write_text(json.dumps(manifest,indent=2)+'\n',newline='\n')
        for k in choices:
            print(k,val[k])
        return
    if json.loads(report.read_text())!=manifest:
        raise ValueError('Different source or tensor. Check input hashes and math libraries.')
    pred={}
    scores=evaluate(models,test_data(CACHE),pred)
    with (HERE/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['model','validation_correct','test_correct','total'])
        for key in models:
            writer.writerow([key,val[key],scores[key],10000])
    summary={}
    for key,(kind,_) in choices.items():
        w=models[key][0]
        np.save(HERE/(key+'-weights.npy'),w.numpy().astype('<f4'))
        np.save(HERE/(key+'-predictions.npy'),pred[key])
        meta=dict(correct=scores[key],validation=val[key])
        if kind in ('tiny','compact'):
            provider,_,radius,bits,order=key.split('-')
            r,g,_=grid('phase',provider).reshape(3,10,4,7,7)
            blob=encode(torch.atan2(g-.5,r-.5),int(radius),int(bits))
            (HERE/(key+'.bin')).write_bytes(blob)
            meta['codec']=dict(radius=int(radius),bits=int(bits),order=int(order),size=len(blob))
            (HERE/'kernels.bin').write_bytes(w[:36].numpy().astype('<f4').tobytes())
        summary[key]=meta
        print(key,val[key],scores[key])
    (HERE/'results.json').write_text(json.dumps(summary,indent=2)+'\n',newline='\n')
    print('test ranking',sorted(scores.items(),key=lambda x:-x[1])[:5])


if __name__=='__main__':
    main()
