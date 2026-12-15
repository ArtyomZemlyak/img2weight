"""CNN readouts from generated rivalry, color, frequency and phase fields."""
import hashlib
import json
import sys
import csv
from charts import HERE,OUT,MODES,data,torch,F,np,read_rgb,digest,pack
from build import evaluate,test_data,extra_data,CACHE

PROVIDERS=('source','imagegen','nano')


def raster(mode,provider):
    if provider=='source':
        return HERE/(mode+'.png')
    return HERE/(provider+'-'+mode+('.png' if provider=='imagegen' else '.jpg'))


def grid(mode,provider):
    rgb=torch.tensor(read_rgb(raster(mode,provider)).copy(),dtype=torch.float32)/255
    shape={'rivals':(10,10),'chroma':(14,35),'sound':(32,35),'phase':(56,35)}[mode]
    q=F.adaptive_avg_pool2d(rgb.permute(2,0,1),shape)
    if mode=='rivals':
        return q[0]
    return q.reshape(3,2,-1,5,7).transpose(2,3).reshape(3,10,-1,7)


def frequencies(radius):
    # Positive half-plane in (vertical, horizontal) order, excluding DC.
    return [(v,h) for v in range(4) for h in range(-3,4)
            if (v>0 or h>0) and v*v+h*h<=radius]


def encode(phi,radius,bits,shift=False):
    # Circular average of each pair of conjugate coefficients.
    phases=[]
    for v,h in frequencies(radius):
        a,b=phi[...,3+v,3+h],phi[...,3-v,3-h]
        phases.append(torch.atan2(a.sin()-b.sin(),a.cos()+b.cos()))
    angles=torch.stack(phases,-1)
    n=2**bits
    q=torch.round(angles*n/(2*torch.pi)-(.5 if shift else 0)).long()%n
    binary=(q.flatten()[:,None]>>torch.arange(bits))&1
    return np.packbits(binary.numpy().astype("u1"),bitorder="little").tobytes()


def unpack(code,radius,bits):
    freq=frequencies(radius)
    binary=np.unpackbits(np.frombuffer(code,dtype="u1"),bitorder="little")
    assert len(binary)==40*len(freq)*bits
    idx=binary.reshape(-1,bits) @ (1<<np.arange(bits))
    return torch.tensor(idx,dtype=torch.float64).view(10,4,len(freq))*(2*torch.pi/(2**bits))


def decoder(code,radius,bits,order=3,shift=False):
    freq=frequencies(radius)
    angles=unpack(code,radius,bits)+((torch.pi/2**bits) if shift else 0.)
    # Inverse DFT. Same constant DC for all outputs cancels in argmax.
    y,x=torch.meshgrid(torch.arange(7,dtype=torch.float64),torch.arange(7,dtype=torch.float64),indexing='ij')
    a=torch.zeros(10,4,7,7,dtype=torch.float64)
    for j,(v,h) in enumerate(freq):
        scale=(1+v*v+h*h)**(-order/2)
        a+=2/7*scale*(2*torch.pi*(v*y+h*x)/7+angles[:,:,j,None,None]).cos()
    return a.float()


def aperture(p):
    data=torch.tensor(read_rgb(raster('lens',p)).copy(),dtype=torch.float32)/255
    return F.adaptive_avg_pool2d(data.mean(2)[None],(7,7))[0]


def generate(partial=False):
    k,base,a,rivals,curves,phase=data()
    z=base[40:-10].view(10,196)
    bias=base[-10:]
    models={'baseline':(base,4)}
    def add(key,w,b=None):
        d=torch.zeros(10) if b is None else b
        models[key]=(pack(k,w.flatten(1),d),4)
    def readings(prefix,w):
        w=w.flatten(1)
        add(prefix+'-raw',w)
        add(prefix,F.normalize(w))
        if not prefix.startswith('source-'):
            add(prefix+'-blend',(F.normalize(w)+F.normalize(z))/2)
    for provider in PROVIDERS:
        for mode in MODES:
            path=raster(mode,provider)
            if not path.exists() and partial:
                continue
            q=grid(mode,provider)
            key=provider+'-'+mode
            if mode=='rivals':
                matrix=(q+q.T)/2
                matrix.fill_diagonal_(0.)
                m=F.normalize(matrix,p=1,dim=1)
                eye=torch.eye(10)
                for suffix,s in [('weak',.25),('mid',.5),('strong',1.)]:
                    transform=eye-s*m
                    add(key+'-'+suffix,transform@z,transform@bias)
                rng=np.random.default_rng(20261215)
                for j in range(20):
                    order=torch.tensor(rng.permutation(10))
                    shuffled=m[order][:,order]
                    t=eye-.5*shuffled
                    add(key+'-shuffle'+str(j),t@z,t@bias)
            elif mode=='chroma':
                x,y,b=q
                dx=(x-.5)*a.max()
                dy=(y-.5)*a.max()
                avg=b*a.sum(1).max()/4
                fields=torch.stack([avg+dx,avg-dx,avg+dy,avg-dy],1)
                readings(key,fields)
                readings(key+'-direction',fields-avg[:,None])
                readings(key+'-energy',avg[:,None].expand_as(fields))
            elif mode=='sound':
                mag=q[0].reshape_as(curves.real).square()
                def synth(ph):
                    return torch.fft.irfft(torch.polar(mag,ph),n=7,dim=-2,norm="ortho")
                readings(key,synth(curves.angle()))
                readings(key+'-mute',synth(torch.zeros_like(mag)))
                readings(key+'-drift',synth(curves.roll(1,0).angle()))
            else:
                r,g,b=q.reshape(3,10,4,7,7)
                phi=torch.atan2(g-.5,r-.5)
                def inv(mag,ang):
                    f=torch.polar(mag,ang)
                    return torch.fft.ifft2(torch.fft.ifftshift(f,dim=(-2,-1)),norm="ortho").real
                readings(key,inv(b.square(),phi))
                readings(key+'-angle',inv(phase.abs(),phi))
                readings(key+'-amp',inv(b.square(),phase.angle()))
                readings(key+'-flat',inv(torch.ones_like(b),phi))
                # A fixed optical transfer function, independent of digit and data.
                fy=torch.arange(-3,4,dtype=torch.float32)
                r2=fy[:,None]**2+fy**2
                gauge=torch.atan2((g-.5).sign(),(r-.5).sign())
                for order in (.5,1.,2.,3.):
                    profile=(1+r2).pow(-order/2)
                    tag=str(int(2*order))
                    readings(key+'-pink'+tag,inv(profile,phi))
                    readings(key+'-bits'+tag,inv(profile,gauge))
                for power in (.25,.5,.75):
                    readings(key+'-root'+str(int(power*100)),inv(b.pow(2*power),phi))
                # Destroy phase information while retaining the exact drawn amplitudes.
                readings(key+'-noise',inv(b.square(),phi.roll(1,0)))
                for lens in ('imagegen','nano'):
                    if partial and not raster('lens',lens).exists():
                        continue
                    ap=aperture(lens)
                    for power in (1,2,3):
                        add(key+'-lens-'+lens+str(power),inv(ap.pow(power),phi))
                for radius in (1,2,4,5,8,10,18):
                    for bits in (1,2,3,4,6):
                        code=encode(phi,radius,bits)
                        for exponent in (2,3,4):
                            add(f'{provider}-code-{radius}-{bits}-{exponent}',decoder(code,radius,bits,exponent))
                for exponent in (4,5,6):
                    add(key+'-pink'+str(2*exponent)+'-raw',inv((1+r2).pow(-exponent/2),phi))
                # A rotated quantizer uses midpoints as the phase alphabet.
                for radius in (2,4,5,8):
                    for bits in (2,3):
                        code=encode(phi,radius,bits,True)
                        for order in (1,2,3):
                            add(f'{provider}-shift-{radius}-{bits}-{order}',decoder(code,radius,bits,order,True))
                # One-bit detector on each of the real and imaginary axes.
                # Test lost-color robustness and aggressive phase clipping.
                for name,angle in [('red',torch.atan2(torch.zeros_like(r),r-.5)),
                                   ('green',torch.atan2(g-.5,torch.zeros_like(g))),
                                   ('scramble',phi.roll((2,2),dims=(-2,-1)))]:
                    add(key+'-'+name,inv((1+r2).pow(-1.5),angle))
                # A single spectral aperture shared by every class, generated or analytic.
                # Exceptional directional energy is assessed independently of class IDs.
                for cutoff in (1.,2.,3.,4.):
                    add(key+'-fog'+str(int(cutoff)),inv(torch.exp(-r2/cutoff),phi))
    # Extreme quantization of the prior generated head, including a one-bit stencil.
    for count in (12,24,36,49,64):
        q=(z>=z.topk(count,1).values[:,-1:]).float()
        add('stencil-'+str(count),q)
        add('negative-'+str(count),1-q)
    # Spatially repel nearby positive synapses, or balance opposite detector pairs.
    for tag in ('baseline','source-phase-pink8-raw','imagegen-phase-pink8-raw','nano-phase-pink8-raw'):
        if tag not in models:
            continue
        w=models[tag][0][40:-10].view(10,4,7,7)
        for coeff in (.15,.35,.55):
            s=str(int(100*coeff))
            add(tag+'-opposite'+s,(w-coeff*w[:,[1,0,3,2]]))
            add(tag+'-retina'+s,(w-coeff*F.avg_pool2d(w,3,1,1)))
            for origin in PROVIDERS:
                if not raster('rivals',origin).exists():
                    continue
                q=grid('rivals',origin)
                adj=(q+q.T)/2
                adj.fill_diagonal_(0.)
                m=F.normalize(adj,p=1,dim=1)
                # Recenter, suppress competitors and normalize each result.
                shadow=(torch.eye(10)-coeff*m)@w.flatten(1)
                add(tag+'-echo-'+origin+s,F.normalize(shadow))
    # Phase and amplitude from entirely different drawings.
    if all(raster('phase',p).exists() for p in PROVIDERS):
        for p,q in (('nano','imagegen'),('imagegen','nano')):
            phase_rgb=grid('phase',p).view(3,10,4,7,7)
            ang=torch.atan2(phase_rgb[1]-.5,phase_rgb[0]-.5)
            amplitude=grid('phase',q)[2].view(10,4,7,7).square()
            readings(p+'-cross',inv(amplitude,ang))
        # Standardized model average in parameter space, still just one FC.
        for p in ('nano','imagegen'):
            phi=F.normalize(models[p+'-phase-pink8-raw'][0][40:-10].view(10,196))
            for other in ('nano','imagegen'):
                for name in ('chroma','sound','phase'):
                    alt=models[other+'-'+name][0][40:-10].view(10,196)
                    add(p+'-mix-'+other+'-'+name,(phi+alt)/2)
    return models
