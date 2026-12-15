"""Numerical references for the two image generators. No CIFAR input here."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'web/pets/fur'
NAMES=('imagegen','nano')


def raster(name,role,n):
    path=OUT/(name+'-'+role+('.png' if name=='imagegen' else '.jpg'))
    if role=='kernels':
        path=ROOT/'web/sources/features'/path.name
    rgb=torch.tensor(np.asarray(Image.open(path).convert('RGB')).copy()).permute(2,0,1)/255.
    return F.interpolate(rgb[None],n,mode='area')[0]


def direct(name):
    r,_,b=raster(name,'blind',16)
    tiles=(r-b).view(2,8,2,8).transpose(1,2).reshape(4,8,8)
    return tiles[:3], tiles[3,1:-1,1:-1]


def bank(name='imagegen'):
    def unpack(x):
        return x.reshape(2,3,2,3).transpose(1,2).reshape(4,3,3)
    r,_,b=raster(name,'kernels',6)
    k=torch.cat([unpack(r-b),unpack(direct(name)[1])])
    # Each kernel sees luminance. Remove the DC response and equalize edge gains.
    k=k-k.mean((1,2),keepdim=True)
    k=k/k.square().sum((1,2),keepdim=True).sqrt().clamp_min(1e-8)
    return k[:,None]*torch.tensor([.299,.587,.114])[None,:,None,None]


def synthetic(name):
    x=raster(name,'photo',(6*32,8*32)).view(3,6,32,8,32)
    return x.permute(1,3,0,2,4).reshape(2,24,3,32,32)-.5


def features(x,k):
    return torch.cat([F.avg_pool2d(F.relu(F.conv2d(b,k)),6) for b in x.split(48)])


def samples():
    x=torch.cat([synthetic(p) for p in NAMES],1)
    x=torch.cat((x,x.flip(-1)),1)
    k=bank()
    z=features(x.flatten(0,1),k).reshape(2,-1,8,5,5)
    return x,k,z


def summary(z):
    a=z.mean(1)
    return a.mean(0), a[1]-a[0]


def chart(w,filename='contrast.png'):
    # A numerical plot. Top half = standardized contrast, bottom = complex DFT.
    u=w/w.abs().max().clamp_min(1e-8)
    v=torch.stack((u.relu(),u*0,(-u).relu()),-1)
    f=torch.fft.fftshift(torch.fft.fft2(w),dim=(-2,-1))
    g=torch.stack(((1+f.angle().cos())/2,(1+f.angle().sin())/2,(f.abs()/f.abs().max()).sqrt()),-1)
    a=torch.cat([v,g]).view(4,4,5,5,3).transpose(1,2).reshape(20,20,3)
    Image.fromarray((a*255).round().byte().numpy().repeat(32,0).repeat(32,1)).save(OUT/filename)


if __name__=='__main__':
    x,k,z=samples()
    print(x.shape,k.shape,z.shape)
    chart(summary(z)[1])
