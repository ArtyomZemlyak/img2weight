"""Use just the final PNG and compare against the deployed TorchScript model."""
from pathlib import Path
import sys
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='2'
import numpy as np
import torch

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from experiment import read_rgb,test_data

rgb=read_rgb(root/'selected.png')
assert rgb.shape==(50,157,3) and np.all(rgb[:,:,1]==0)
q=(rgb[:,:,0].astype(np.int16)-rgb[:,:,2]).reshape(10,785)
params=q.astype(np.float32)/255
W,b=params[:,1:],params[:,0]
model=torch.jit.load(str(root/'selected.pt')).eval()
weights,bias=list(model.parameters())
np.testing.assert_array_equal(W,weights.detach().numpy())
np.testing.assert_array_equal(b,bias.detach().numpy())
images,labels=test_data(root.parent.parent/'cache/mnist-test')
x=images.astype(np.float32)/255
scores=x.reshape(-1,784)@W.T+b
with torch.no_grad():
    replay=model(torch.from_numpy(x[:,None])).numpy()
np.testing.assert_allclose(scores,replay,atol=.0002,rtol=.0001)
np.testing.assert_array_equal(scores.argmax(1),replay.argmax(1))
assert (scores.argmax(1)==labels).sum()==8089
np.savez(root/'selected.npz',W=W,b=b)
print('OK: 7840 weights, 10 biases, 8089/10000, PNG and TorchScript agree.')
