"""Describe each frozen convolution channel without using MNIST."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'series'))
from evaluate import np, torch, F, signed, read_rgb

def filters():
    raw=signed(read_rgb(ROOT.parent/'series/all-cnn.png')).reshape(240,785)
    return torch.tensor(raw,dtype=torch.float32)/255

def features(x,k):
    a=F.conv2d(F.pad(x,(2,2,2,2))-.35,k[:,1:].reshape(-1,1,28,28),k[:,0])
    return a.amax((2,3)).relu()

@torch.no_grad()
def main():
    k=filters()
    # Other generated maps as proxy inputs. Exclude the channel under test.
    h=features(k[:,1:].clamp_min(0).reshape(-1,1,28,28),k)
    means=h.reshape(24,10,240).sum(0).T.contiguous()
    ix=torch.arange(240)
    means[ix,ix%10]-=h.diag()
    count=torch.full_like(means,24)
    count[ix,ix%10]-=1
    means/=count
    blank=features(torch.zeros(1,1,28,28),k)[0]
    rows=[]
    for i in range(240):
        row=[i//10,i%10,round(float(k[i,1:].norm()),1),round(float(blank[i]),1)]
        row.extend(round(float(v),1) for v in means[i])
        rows.append(','.join(map(str,row)))
    template=(ROOT/'request.txt').read_text(encoding='utf-8')
    (ROOT/'prompt.txt').write_text(template.strip()+'\n'+'\n'.join(rows)+'\n',encoding='utf-8')
    print(len(rows),rows[0],rows[-1],(ROOT/'prompt.txt').stat().st_size)

if __name__=='__main__':
    main()
