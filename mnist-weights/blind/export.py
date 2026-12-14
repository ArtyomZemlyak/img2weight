"""Lossless parameter PNGs from the original evaluated tensors, no inference."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'direct'))
from parameters import np,serialize,read_rgb,signed


def export(name,parts,shape):
    with np.load(ROOT/(name+'.npz')) as tensors:
        flattened=np.concatenate([tensors[key].flatten() for key,_ in parts])
        scales=np.concatenate([np.full(tensors[key].size,s) for key,s in parts])
    q=np.rint(flattened*scales)
    assert np.abs(q).max()<=255
    path=ROOT/(name+'.png')
    serialize(path,q.astype(np.int16).reshape(shape))
    decoded=(signed(read_rgb(path)).flatten()/scales).astype(np.float32)
    np.testing.assert_array_equal(decoded,flattened)
    print(name,len(decoded),'parameters identical')


if __name__=='__main__':
    export('linear',[('1.weight',50),('1.bias',4)],(50,157))
    export('cnn',[('0.weight',200),('0.bias',200),('4.weight',50),('4.bias',10)],(30,67))
