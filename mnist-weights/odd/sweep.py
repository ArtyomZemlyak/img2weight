"""Find a sensitive bit on train only. Evaluate a single preselected change on test."""
from lab import HERE,decoder,torch,np,extra_data,CACHE,test_data,evaluate,csv

name='nano-code-8-2-2'
original=(HERE/(name+'.bin')).read_bytes()
p=torch.tensor(np.load(HERE/(name+'-weights.npy')))
torch.testing.assert_close(p[40:-10],decoder(original,8,2,2).flatten(),atol=0,rtol=0)
assert len(original)==120
models={'original':(p,4)}
for i in range(len(original)*8):
    data=bytearray(original)
    data[i//8]^=1<<(i%8)
    q=p.clone()
    q[40:-10]=decoder(data,8,2,2).flatten()
    models[str(i+1)]=(q,4)
train=evaluate(models,extra_data())
with (HERE/'sweep.csv').open('w',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(['bit_one_based','train_correct'])
    writer.writerows(train.items())
best=min(list(train)[1:],key=train.get)
print('Most damaging single bit on first 10000 train:',best,train[best])
pred={}
print('Test:',evaluate({s:models[s] for s in ('original',best)},test_data(CACHE),pred))
print('Changed predictions:',int((pred['original']!=pred[best]).sum()))
print('Counts',np.bincount(pred['original'],minlength=10),np.bincount(pred[best],minlength=10))
