"""Numerical comparison of the drawn activations with the real CNN output."""
from evaluate import read_form, WEB, example, torch, F, Image

if __name__ == '__main__':
    _,(_,k,pred,_) = read_form(WEB/'nano-math.jpg')
    x = torch.tensor(example()[1]).double()/255
    z = F.conv2d(x[None,None], k[:,None], padding=1).relu()[0]
    maps = torch.cat([pred,z])
    maps /= maps.amax((1,2),keepdim=True).clamp_min(1e-10)
    grid = maps.reshape(2,4,28,28).transpose(1,2).reshape(56,112)
    Image.fromarray((grid*255).round().byte().numpy().repeat(8,0).repeat(8,1)).save(WEB/'feedback.png')
