"""Display the same numbers as a series of kernels and as serialized weights."""
from base64 import b64encode
from pathlib import Path
import json

root = Path(__file__).resolve().parent
sources = [
    root.parent/"layers/imagegen-cnn.png",
    root/"imagegen-styles.png",
    root/"all-cnn.png",
    root/"all-linear.png",
]
strings = [b64encode(p.read_bytes()).decode() for p in sources]
page = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MNIST · Один и тот же массив весов</title>
<style>
body{background:#121419;color:#eef2f8;font:16px/1.5 system-ui;margin:auto;max-width:980px;padding:20px}
section{display:grid;grid-template-columns:1fr 1fr;gap:22px}
h1{font-size:clamp(22px,4vw,32px);margin:0}h2{font-size:17px}
select,button,a{font:inherit;background:#262b35;border:0;border-radius:8px;color:inherit;padding:9px;max-width:100%;text-decoration:none}
nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
canvas{max-width:100%;width:100%;image-rendering:pixelated;display:block;cursor:crosshair}
#filter{max-width:390px}output{color:#92e2cc;font:16px monospace;display:block;margin:16px 0}
button,select{cursor:pointer}p{color:#bfc7d6}
@media(max-width:680px){section{grid-template-columns:1fr}}
</style>
<h1>Один массив весов в двух раскладках</h1>
<p>Слева параметры упакованы по пять строк на фильтр. Справа те же 784 веса одного фильтра в координатах входа. Первое число каждого блока — смещение b.</p>
<nav><select id="source" aria-label="Источник">
<option>Первый скриншот · ImageGen</option><option>Второй скриншот · ImageGen</option>
<option>Шесть карт · CNN</option><option>Усреднение · линейный слой</option>
</select><button id="prev" aria-label="Предыдущий фильтр">←</button><select id="which" aria-label="Фильтр"></select><button id="next" aria-label="Следующий фильтр">→</button></nav>
<output></output>
<section><div><h2 id="size"></h2><canvas id="pack" aria-label="Упакованные веса"></canvas></div>
<div><h2>Веса 28 × 28</h2><canvas id="filter" width="28" height="28" aria-label="Матрица весов"></canvas></div></section>
<p>Выберите точку на любой карте. Красный кодирует положительные значения, синий — отрицательные. Индексы столбцов и строк начинаются с нуля.</p>
<a id="download">Скачать PNG параметров</a>
<script>
const sources=DATA;
const get=s=>document.querySelector(s), sel=get('#source'),which=get('#which'),pack=get('#pack'),filter=get('#filter');
let q,group=0,count=0;
const num=i=>q[i*4]-q[i*4+2];
function show(g,k){
 group=(g+count)%count;which.value=group;
 const start=785*group,ctx=filter.getContext('2d'),im=ctx.createImageData(28,28);
 im.data.set(q.subarray((start+1)*4,(start+785)*4));ctx.putImageData(im,0,0);
 const pc=pack.getContext('2d');
 pc.putImageData(new ImageData(q,157),0,0);
 const frame=(c,x,y,w,h)=>{c.strokeStyle='#92e2cc';c.lineWidth=.25;c.strokeRect(x+.125,y+.125,w-.25,h-.25)};
 frame(pc,0,group*5,157,5);
 if(k)frame(ctx,(k-1)%28,Math.floor((k-1)/28),1,1);
 const label=k?'W['+group+', '+Math.floor((k-1)/28)+', '+((k-1)%28)+']':'b['+group+']';
 get('output').textContent=label+' = '+num(start+k)+'/255 = '+(num(start+k)/255).toFixed(5)+'  ·  b = '+(num(start)/255).toFixed(5);
}
function load(){
 const img=new Image(),index=sel.selectedIndex;
 img.onload=()=>{
 if(index!==sel.selectedIndex)return;
 pack.width=157;pack.height=img.naturalHeight;count=pack.height/5;
 const ctx=pack.getContext('2d');ctx.drawImage(img,0,0);q=ctx.getImageData(0,0,157,pack.height).data;
 which.replaceChildren(...Array.from({length:count},(_,i)=>new Option('№ '+i+' · класс '+i%10,i)));
 get('#size').textContent=(785*count).toLocaleString('ru')+' параметров';
 get('#download').href=img.src;get('#download').download=['imagegen-cnn','imagegen-styles','all-cnn','all-linear'][index]+'.png';
 show(0,index===1?385:212);
 };
 img.src='data:image/png;base64,'+sources[index];
}
for(const c of [pack,filter])c.onpointerdown=e=>{
 const r=c.getBoundingClientRect(),x=Math.min(c.width-1,Math.floor((e.clientX-r.left)*c.width/r.width)),y=Math.min(c.height-1,Math.floor((e.clientY-r.top)*c.height/r.height));
 if(c===pack)show(Math.floor(y/5),157*(y%5)+x);else show(group,1+y*28+x);
};
sel.onchange=load;which.onchange=()=>show(+which.value,0);get('#prev').onclick=()=>show(group-1,0);get('#next').onclick=()=>show(group+1,0);load();
</script></html>"""
(root/"inspect.html").write_text(page.replace("=DATA;", "="+json.dumps(strings)+";"), encoding="utf-8")
