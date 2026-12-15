"""Optional, explicitly supervised comparison. Never feed test to chart()."""
import sys
import hashlib
import tarfile
from maps import np,torch,ROOT,bank,features,chart,summary
sys.path.insert(0,str(ROOT/'pets'))
from data import ARCHIVE, MD5


def split():
    with ARCHIVE.open("rb") as f:
        assert hashlib.file_digest(f,'md5').hexdigest()==MD5
    with tarfile.open(ARCHIVE,'r:gz') as f:
        data=np.vstack([np.frombuffer(f.extractfile(f'cifar-10-batches-bin/data_batch_{i}.bin').read(),
                                      np.uint8).reshape(10000,3073) for i in range(1,6)])
    x=torch.tensor(np.stack([data[data[:,0]==i,1:] for i in (3,5)])).reshape(2,5000,3,32,32)
    return x[:,:4000]/255.-.5, x[:,4000:]/255.-.5


def reference(x,k):
    z=features(x.flatten(0,1),k).reshape(2,-1,8,5,5)
    return z


if __name__=='__main__':
    x,_=split()
    z=reference(x,bank())
    chart(summary(z)[1],'train.png')
    print(x.shape,z.shape)
