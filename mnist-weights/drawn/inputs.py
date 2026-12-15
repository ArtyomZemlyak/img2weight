"""Plot measured activation tensors directly as grayscale data, before any readout."""
import sys
from pathlib import Path
import struct
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'features'))
from build import (torch, np, PROVIDERS, kernels, register, oriented, integrate,
                   variants, pool)


def responses():
    g = torch.cat([oriented(p) for p in PROVIDERS])
    h = integrate(variants(register(g,integrate(g)[:,0]),vector=True))
    h = (h / h.flatten(1).amax(1)[:,None,None,None].clamp_min(.001)*1.5).clamp_max(1)
    k = kernels("imagegen")
    return pool(h,k,4).reshape(90,4,10,4,7,7), k


def plot(path, x, scale):
    # N x 10 x 4 x 7 x 7. Single scale across classes and all four channels.
    a = torch.zeros(len(x),10,15,15)
    for c in range(4):
        row,col = c//2*8,c%2*8
        a[:,:,row:row+7,col:col+7] = x[:,:,c]
    v = a.reshape(-1,5,15,15).transpose(1,2).reshape(-1,75)
    data = torch.round(255*v/v.max()).byte().numpy().repeat(scale,0).repeat(scale,1)
    def chunk(tag, b):
        return struct.pack('>I',len(b))+tag+b+struct.pack('>I',zlib.crc32(tag+b))
    header = struct.pack('>IIBBBBB',data.shape[1],data.shape[0],8,0,0,0,0)
    scan = b''.join(b'\0'+row.tobytes() for row in data)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',header)+
                     chunk(b'IDAT',zlib.compress(scan,9))+chunk(b'IEND',b''))


if __name__ == '__main__':
    z,k = responses()
    assert z.shape == (90,4,10,4,7,7)
    np.testing.assert_array_equal(k.flatten().numpy(),np.load(HERE.parent/'features/relief-weights.npy')[:36])
    plot(HERE/'styles.png', z.mean(0), 8)
    plot(HERE/'means.png', z.mean((0,1), keepdim=False)[None], 12)
    print(z.shape, z.min().item(), z.max().item())
