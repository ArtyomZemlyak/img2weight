"""Only the earlier Nano Banana normal map supplies synthetic handwriting."""
from pathlib import Path
import importlib.util
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from sample import WEB, ROOT, example

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('trace_previous', HERE/'evaluate.py')
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
sys.path.insert(0,str(HERE.parent/'features'))
from build import oriented,integrate,register,variants


def synthetic():
    g=oriented('nano')
    h=integrate(variants(register(g,integrate(g)[:,0]),vector=True))
    h=(h/h.flatten(1).amax(1)[:,None,None,None].clamp_min(.001)*1.5).clamp_max(1)
    assert h.shape==(1800,1,28,28)
    return h[:,0].double()


def features(x,k):
    return torch.cat([F.avg_pool2d(F.conv2d(b[:,None],k[:,None],padding=1).relu(),4)
                      for b in x.split(128)])


def tile(w):
    # 10x4x7x7 -> 30x75. Each 15x15 tile contains 4 maps and a central cross.
    a=torch.zeros(10,15,15,dtype=w.dtype)
    for i in range(4):
        y,x=8*(i//2),8*(i%2)
        a[:,y:y+7,x:x+7]=w[:,i]
    return a.reshape(2,5,15,15).transpose(1,2).reshape(30,75)


def quadrants(a):
    return a.reshape(2,2,7,7).transpose(1,2).reshape(14,14)


def chart(name,a,scale):
    buf=(a.clamp(0,1)*255).round().byte().numpy()
    Image.fromarray(buf.repeat(scale,0).repeat(scale,1)).save(WEB/name)


def make_inputs(k):
    z=features(synthetic(),k).reshape(180,10,4,7,7)
    avg=z.mean(0)
    chart('responses.png',tile(avg)/avg.max(),16)
    contrast=avg[9]-avg[:9].mean(0)
    v=quadrants(contrast)/contrast.abs().max().clamp_min(.0001)
    chart('difference.png',torch.stack([v.relu(),0*v,(-v).relu()],-1),48)
    return avg


if __name__=='__main__':
    _,(_,k,_,_)=previous.read_form(WEB/'nano-revise.jpg')
    print(k.int().view(4,-1))
    make_inputs(k)
