"""Rebuild compressed browser tensors from the archived experiments, offline."""
from pathlib import Path
import gzip
import json
import sys
import shutil

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'mnist-weights'
DATA = ROOT / 'web/data'
sys.path.insert(0,str(A/'average'))
from compare import np, sources, signed, read_rgb, torch

catalog = []
DATA.mkdir(exist_ok=True,parents=True)

def jsonfile(path):
    return json.loads((A/path).read_text(encoding='utf-8-sig'))

def pack(key, title, source, kind, n, rows, arrays, correct, group, center=0, views=1, ref=None, pool=0):
    data = np.concatenate([a.flatten() for a in arrays]).astype('<f4')
    assert np.isfinite(data).all()
    (DATA/(key+'.gz')).write_bytes(gzip.compress(data.tobytes(),mtime=0))
    catalog.append(dict(id=key,title=title,source=source,kind=kind,n=n,rows=rows,
                        length=len(data),correct=correct,group=group,center=center,
                        views=views,ref=ref,pool=pool))

blind_runs = [('blind', 'Antigravity'), ('astra-63', 'GPT-6.3-Astra')]
for ref, source in blind_runs:
    report = jsonfile(f'{ref}/results.json')
    for name,title,kind,n,rows in [('linear','Линейная',0,28,10),('cnn','CNN · ядра 3×3',4,3,4)]:
        if 'invalid' in report[name]:
            continue
        with np.load(A/ref/f'{name}.npz') as z:
            pack(f'{ref}-{name}',title,source,kind,n,rows,list(z.values()),
                 report[name]['correct'],'Один ответ',ref=ref,pool=4 if kind==4 else 0)

for key, result in jsonfile('native/results.json').items():
    provider, arch = key.split('-')
    source = {'imagegen': 'ImageGen', 'nano': 'Nano Banana'}[provider]
    cnn = arch == 'cnn'
    shape = (4,3,4) if cnn else (0,28,10)
    flat = np.load(A/'native'/f'{key}-weights.npy')
    rgb = np.load(A/'native'/f'{key}-rgb.npy')
    (DATA/f'native-{key}-rgb.gz').write_bytes(gzip.compress(rgb.tobytes(),mtime=0))
    pack('native-'+key, ('CNN' if cnn else 'Линейная')+' · 1 пиксель', source, *shape,
         [flat], result['correct'], 'Прямое чтение', ref='native', pool=4 if cnn else 0)
    catalog[-1]['native'] = {k:result[k] for k in ('file','format','width','height','cols','rows','strict')}

odd = jsonfile('odd/results.json')
for key,(mode,title) in jsonfile('odd/catalog.json').items():
    provider = key.split('-')[0]
    source = {'imagegen':'ImageGen','nano':'Nano Banana','source':'Контроль',
              'stencil':'Nano Banana','negative':'Nano Banana'}[provider]
    if mode=='echo':
        source='Nano Banana + ImageGen'
    result=odd[key]
    p=np.load(A/'odd'/f'{key}-weights.npy')
    pack('odd-'+key,title,source,4,3,4,[p],result['correct'],'Спектр и цвет',ref='odd',pool=4)
    catalog[-1]['odd']=dict(provider=provider,mode=mode,codec=result.get('codec'))
    if 'codec' in result:
        shutil.copyfile(A/'odd'/f'{key}.bin',DATA/f'odd-{key}.bin')
shutil.copyfile(A/'odd/kernels.bin',DATA/'odd-kernels.bin')

drawn = jsonfile('drawn/validation.json')
performance = jsonfile('drawn/results.json')
titles = dict(styles='Четыре почерка', means='Средние отклики', latent='Без имён классов',
              soft='Мягкие веса', balance='Коррекция яркости', refine='Повторная коррекция',
              equal='Коррекция яркости', gain='Веса и усиление')
for key in drawn['publish']:
    provider,mode = key.removesuffix('-unit').split('-')
    source = {'imagegen':'ImageGen','nano':'Nano Banana'}[provider]
    if key=='imagegen-gain':
        source = 'Nano Banana + ImageGen'
    title = titles[mode]+(' · L2' if key.endswith('-unit') else '')
    p = np.load(A/'drawn'/f'{key}-weights.npy')
    pack('drawn-'+key,title,source,4,3,4,[p],performance[key]['correct'],
         'Нарисованный выход',ref='drawn',pool=4)
    catalog[-1]['drawn'] = dict(provider=provider,mode=mode,unit=key.endswith('-unit'),
                                gains=drawn['gains'][provider] if mode=='gain' else None)

features = jsonfile('features/results.json')
choices = jsonfile('features/catalog.json')
for slug,result in features.items():
    key = result['key']
    assert choices[key][0] == slug
    source = ('ImageGen' if key.startswith(('imagegen-', 'activation-')) else
              'Nano Banana' if key.startswith('nano-') else 'ImageGen + Nano Banana')
    shape = (4,3,4) if result['pool'] else (0,28,10)
    p = np.load(A/'features'/f'{slug}-weights.npy')
    pack('features-'+slug, choices[key][1], source, *shape, [p], result['correct'],
         'Карты направлений', ref='features', pool=result['pool'])
    catalog[-1]['feature'] = slug
for slug,source in [('free-ig','ImageGen'),('free-nb','Nano Banana')]:
    p = np.load(A/'features'/f'{slug}-weights.npy')
    result = jsonfile('features/free-results.json')[slug]
    pack('features-'+slug,'CNN · свободные ядра '+source,'ImageGen + Nano Banana',
         4,3,4,[p],result['correct'],'Карты направлений',ref='features',pool=4)
    catalog[-1]['feature'] = slug
trace = np.load(A/'features/vectors.npy')
assert trace.shape == (2,20,3,28,28)
(DATA/'features-vectors.gz').write_bytes(gzip.compress(trace.tobytes(),mtime=0))

def png(path):
    return signed(read_rgb(A/path)).reshape(-1,785)/255

for key,title,correct,center,group in [
    ('average/selected','Линейная · 16 карт',8089,0,'С валидацией'),
    ('series/all-linear','Линейная · 6 карт',7401,.35,'Усреднение'),
    ('average/both8','Линейная · 16 карт',5702,.35,'Усреднение'),
    ('average/signed-plain','Линейная · выравнивание',7999,0,'Усреднение'),
    ('average/aligned-trim','Усечённое среднее',7462,.35,'Усреднение')]:
    p=png(key+'.png')
    pack(key.split('/')[1],title,'ImageGen + Nano Banana',0,28,10,[p[:,1:],p[:,0]],correct,group,center)

q=sources().reshape(16,40,785)
(DATA/'bank.gz').write_bytes(gzip.compress(q.astype('<i2').tobytes(),mtime=0))
p=png('series/all-cnn.png')
head=np.load(A/'readout/linear.npz')
for mode,title,kind,scores in [('readout','CNN · слой Antigravity',8,[6912,7261]),
                                ('mean','CNN · 6 групп',6,[8437,8888]),
                                ('equal','CNN · 240 каналов',7,[7876,8539])]:
    for j,views in enumerate([1,9]):
        pack(mode+str(views),title+(' · ×9' if j else ''),'ImageGen + Nano Banana',kind,28,240,
             [p[:,1:],p[:,0]]+([head['W'],head['b']] if kind==8 else []),
             scores[j],'Объединение CNN',.35,views,'readout' if kind==8 else None)

for provider,source in [('imagegen','ImageGen'),('nano','Nano Banana')]:
    for method,title,kind in [('linear','Линейная',0),('dense','Линейная · центр',0),
                              ('cnn','CNN · 28×28',5),('wn','CNN · норма',9),('center','CNN · центр',5)]:
        key=provider+'-'+method
        z=np.load(A/f'layers/{key}.npz')
        pack(key,title,source,kind,28,len(z['b']),[z['V' if kind==9 else 'W'],z['b']],
             jsonfile('layers/results.json')[key]['correct'],'Изображения',.35 if method in ('dense','center') else 0,
             ref=method)
    z=torch.jit.load(str(A/f'series/{provider}-local.pt'))
    pack(provider+'-local','CNN · ядра 3×3',source,4,3,4,[t.numpy() for t in (z.kernel,z.b1,z.W2,z.b2)],
         jsonfile('series/local-results.json')['test'][provider]['correct'],'Изображения',pool=2,ref='small')
    for key,title,n,kind in [('', 'Линейная · 8×8',8,0),('-distance','Радиальная',28,1),
                             ('-cosine','Косинусная',14,2),('-maxout','Maxout',28,0),
                             ('-mlp','MLP · ReLU',8,3),('-head','MLP · по слоям',8,3)]:
        name=('nanobanana' if provider=='nano' else provider)+key
        z=np.load(A/f'direct/{name}.npz')
        arrays=[z[t] for t in (['W1','b1','W2','b2'] if kind==3 else ['W','b'])]
        pack(name+'-direct',title,source,kind,n,len(arrays[1]),arrays,
             jsonfile('direct/results.json')[name]['correct'],'Пиксельные веса',ref='prompt'+key)
with np.load(A/'imagegen.npz') as z:
    for key in z.files:
        w=z[key].reshape(-1,784)
        pack('first-'+key,'Maxout · '+key,'ImageGen',10,28,len(w),[w,np.zeros(len(w))],
             jsonfile('imagegen.json')['metrics'][key]['correct'],'Первые опыты')
for f in [*[f'{ref}/{file}.txt' for ref,_ in blind_runs for file in ('prompt','answer')],
          'readout/prompt.txt','readout/reply.txt',
          'series/small.txt','series/repeat.txt','series/styles.txt',
          *[str(p.relative_to(A).as_posix()) for folder in ['layers','direct','average']
            for p in (A/folder).glob('*.txt')]]:
    shutil.copyfile(A/f,DATA/f.replace('/','-'))
(DATA/'catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2),encoding='utf-8')
print(len(catalog),'models. Browser data:',sum(f.stat().st_size for f in DATA.iterdir()),'bytes')
