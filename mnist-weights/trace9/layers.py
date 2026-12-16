"""Decode the generated 10x4x7x7 layer at fixed positions. No registration search."""
from atlas import WEB, torch, np, F, Image


def color(name,size):
    rgb=torch.tensor(np.array(Image.open(WEB/name).convert('RGB'))).double()/255
    # A square export can contain a centered 5:2 canvas on solid black.
    h,w=rgb.shape[:2]
    if name in ('nano-lean.jpg','nano-back.jpg') and h==w:
        bands=torch.cat([rgb[:h//5],rgb[-(h//5):]])
        if bands.mean()<.005:
            rgb=rgb[h//2-w//5:h//2+w//5]
    return F.adaptive_avg_pool2d(rgb.permute(2,0,1),size)


def ten(key='ten'):
    r,_,b=color('nano-'+key+'.jpg',(30,75))
    tiles=(r-b).view(2,15,5,15).transpose(1,2).reshape(10,15,15)
    w=torch.stack([tiles[:,y:y+7,x:x+7] for y in (0,8) for x in (0,8)],1)
    return torch.cat((w.flatten(1),tiles[:,7,7:8]),1)


def dedicated():
    r,_,b=color('nano-nine.jpg',(14,14))
    return (r-b).view(2,7,2,7).transpose(1,2).reshape(4,7,7)


def factors(key='scale'):
    return .5+color('nano-'+key+'.jpg',(2,5)).mean(0).flatten()


if __name__=='__main__':
    import sys
    second='--wide' in sys.argv
    norms=ten('wide' if second else 'ten').norm(dim=1)
    values=[round(x,3) for x in norms.tolist()]
    target=round(float(norms.median()),3)
    print(values,target)
    prompt=f"""Produce a NEW image of exactly TEN flat uniform grayscale squares in 5 columns by 2 rows, 5:2 landscape. Entire canvas filled edge to edge, NO GAPS, no digits or text, no marks, no dividing lines, no borders, no icons, no gradients. Each cell has one carefully chosen constant neutral gray shade, no hue. This is a tiny machine-readable numerical file.
The reference is your previous output weight atlas with 10 groups of 4 submaps. Create its separate scalar gain layer. Each output square controls the gain of one entire corresponding class group from the reference. The reference itself must NOT be visible at all. Decide the precise ten brightness intensities yourself. Measured full-vector norms for the top 5 groups, left to right: {values[:5]}. For the bottom 5 groups: {values[5:]}. Choose multipliers that make all ten output norms as equal as possible, aiming for a common norm around {target}. The gain for each square is 0.5 + gray intensity divided by 255, so middle gray means unity, white is x1.5, black x0.5. Output only the flat grayscale data grid."""
    (WEB/('balance.txt' if second else 'scale.txt')).write_text(prompt+'\n',newline='\n')
