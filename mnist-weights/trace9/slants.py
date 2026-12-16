"""Two additional output banks. Split by measured slant on synthetic examples only."""
from extended import extended
from atlas import WEB, previous,features,torch,F,tile,chart


def groups(k):
    x=extended()
    z=features(x,k).view(-1,10,196)
    # Estimate horizontal displacement per row on the synthetic mass.
    axis=torch.arange(28).double()
    p=x/x.sum((1,2),keepdim=True).clamp_min(1e-10)
    cx=(p*axis).sum((1,2))
    cy=(p*axis[:,None]).sum((1,2))
    a=axis-cx[:,None]
    b=axis-cy[:,None]
    slope=(p*b[:,:,None]*a[:,None,:]).sum((1,2))/(p*b[:,:,None].square()).sum((1,2)).clamp_min(.01)
    order=slope.view(-1,10).argsort(0)
    maps=[]
    for name,i in [('lean',order[:420]),('back',order[-420:])]:
        v=z[i,torch.arange(10)]
        w=F.normalize(F.normalize(v,dim=2).mean(0),dim=1).view(10,4,7,7)
        maps.append((name,w))
    return maps


if __name__=='__main__':
    _,(_,k,_,_)=previous.read_form(WEB/'nano-revise.jpg')
    for n,w in groups(k):
        chart(n+'.png',tile(w)/w.max(),16)
