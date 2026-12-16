"""Second round with 12 synthetic Nano Banana styles plus the two earlier normals."""
from atlas import WEB,ROOT,previous,register,variants,synthetic,torch,Image,np,F,features,tile,chart
from layers import ten, factors

SOURCES=['series/nano-styles-source.jpg','series/nano-repeat-source.jpg','layers/nano-wn-source.jpg']


def extended():
    images=[]
    for src in SOURCES:
        image=Image.open(ROOT/'mnist-weights'/src).convert('RGB')
        red=torch.tensor(np.array(image)[:,:,0]).float()/255
        digits=F.adaptive_avg_pool2d(red[None],(224,140)).view(8,28,5,28).transpose(1,2).reshape(40,1,28,28)
        images.append(digits)
    g=torch.cat(images)
    v=variants(register(g,g[:,0]))[:,0]
    return torch.cat((synthetic(),v.double()))


def means(k):
    z=features(extended(),k).reshape(1260,10,196)
    return F.normalize(z,dim=2).mean(0)


if __name__=='__main__':
    _,(_,k,_,_)=previous.read_form(WEB/'nano-revise.jpg')
    avg=F.normalize(means(k),dim=1).view(10,4,7,7)
    chart('expanded.png',tile(avg)/avg.max(),16)
    print(avg.shape)
