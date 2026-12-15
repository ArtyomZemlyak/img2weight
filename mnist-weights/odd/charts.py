"""Plot quantitative references from synthetic CNN activity. No MNIST calls here."""
import sys
import struct
import zlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'drawn'))
from inputs import np, torch, responses
from build import F, read_rgb, pack, digest

OUT = HERE.parents[1]/'cache/odd'
MODES = ('rivals','chroma','sound','phase')


def plot(name, a, scale):
    # Numerical chart as unlabelled RGB cells; a single scale for the entire chart.
    b = (255*a.clamp(0,1)).round().byte().numpy().repeat(scale,0).repeat(scale,1)
    def chunk(tag, data):
        return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data))
    header = struct.pack('>IIBBBBB',b.shape[1],b.shape[0],8,2,0,0,0)
    scan = b''.join(b'\0'+row.tobytes() for row in b)
    (HERE/(name+'.png')).write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',header)+
                   chunk(b'IDAT',zlib.compress(scan,9))+chunk(b'IEND',b''))


def data():
    z,k=responses()
    base=torch.tensor(np.load(HERE.parent/'drawn/nano-gain-weights.npy'))
    assert torch.equal(k.flatten(),base[:36])
    a=z.mean((0,1))
    w,b=base[40:-10].view(10,196),base[-10:]
    logits=F.linear(z.reshape(-1,196),w,b).view(-1,10,10)
    # Row = true synthetic class, column = rival. Show average rival pressure.
    rivals=torch.softmax(logits,dim=-1).mean(0)
    rivals.fill_diagonal_(0.)
    rivals=(rivals+rivals.T)/2
    rivals=(rivals/rivals.max()).sqrt()
    curves=torch.fft.rfft(a,dim=-2,norm="ortho")
    phase=torch.fft.fftshift(torch.fft.fft2(a,norm="ortho"),dim=(-2,-1))
    return k,base,a,rivals,curves,phase


def atlas(t):
    # 10 x bands x 7 x RGB -> two rows of five classes each
    return t.reshape(2,5,-1,7,3).transpose(1,2).reshape(-1,35,3)


def fields():
    k,base,a,rivals,curves,phase=data()
    plot('rivals',rivals[...,None].expand(-1,-1,3),50)
    l,r,u,d=a.unbind(1)
    # X, Y and total amplitude. No class-dependent scaling.
    rgb=torch.stack([.5+.5*(l-r)/a.max(),.5+.5*(u-d)/a.max(),
                     a.sum(1)/a.sum(1).max()],-1)
    plot('chroma',atlas(rgb),22)
    s=(curves.abs()/curves.abs().max()).sqrt()
    plot('sound',atlas(s[...,None].expand(-1,-1,-1,-1,3)),18)
    amp=(phase.abs()/phase.abs().max()).sqrt()
    rgb=torch.stack([.5+.5*phase.angle().cos(),.5+.5*phase.angle().sin(),amp],-1)
    plot('phase',atlas(rgb),12)
    return k,base,a,rivals,curves,phase


if __name__=='__main__':
    fields()
