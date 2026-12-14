"""Build a self-contained offline viewer for the parameter PNGs."""
from base64 import b64encode
from pathlib import Path
import json

root = Path(__file__).resolve().parent
results = json.loads((root / "results.json").read_text())
controls = json.loads((root / "controls.json").read_text())
data = {name: [stats["correct"], b64encode((root / (name+".png")).read_bytes()).decode(), controls.get(name)]
        for name, stats in results.items()}
page = """<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MNIST · Параметры сети</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101217;color:#f2f4f8;font:16px/1.45 system-ui,sans-serif}
main{max-width:1070px;margin:auto;padding:28px 24px}h1{font-size:clamp(25px,4vw,36px);margin:0 0 4px;letter-spacing:-.03em}
p,footer{margin:0 0 16px;color:#b9c1cf}nav,.line,header{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
nav{margin:20px 0}button,a{color:inherit;text-decoration:none;background:#242935;padding:9px 14px;border:0;border-radius:8px;font:inherit;cursor:pointer}
nav button{font-size:14px}select{font:inherit;background:#242935;color:#a5edd9;border:1px solid #454c58;padding:6px;border-radius:6px;margin:0 0 14px 6px}
button[aria-pressed=true]{color:#11151b;background:#a5edd9}button:hover,a:hover{box-shadow:0 0 0 1px #a5edd9}
header,.line{justify-content:space-between}h2{font-size:19px;margin:0}section{display:grid;grid-template-columns:1fr 1fr;gap:16px}
article{background:#1b1e26;border:1px solid #323844;padding:16px;border-radius:14px;min-width:0}
strong{color:#a5edd9;font-size:21px;font-variant-numeric:tabular-nums}
.pic{position:relative;margin:14px auto;cursor:crosshair;outline:1px solid #454c58;touch-action:manipulation}
.pic:focus-visible{outline:2px solid #a5edd9}img{width:100%;image-rendering:pixelated;display:block}
i{position:absolute;box-shadow:0 0 0 1.5px white,0 0 0 3px #010203;pointer-events:none}
code{font:15px/1.5 Consolas,monospace}.line{margin:6px 0}.chip{width:15px;height:15px;border-radius:3px;box-shadow:0 0 0 1px #717886;display:inline-block;margin-right:8px}
small{color:#b9c1cf}.legend{width:150px;display:inline-block;height:11px;background:linear-gradient(90deg,blue,black,red);margin:0 8px}
footer{margin:17px 0 0;font-size:14px}a{padding:4px 8px;font-size:13px}
@media(max-width:720px){main{padding:18px 12px}section{grid-template-columns:1fr}button{font-size:14px}}
</style>
<main><h1>MNIST · Пиксели весов и смещений</h1>
<p>Один пиксель хранит одно число. Точность измерена на 10 000 примерах без обучения.</p>
<nav><button>750 · Один PNG</button><button>640 · Линейная</button><button>31 360 · Maxout</button><button>750 · По слоям</button><button>3 920 · Косинус</button><button>31 360 · Расстояние</button></nav>
<p id="desc"></p>
<label hidden>Формула отклика <select id="rule">
<option value="linear">Скалярное произведение + b</option>
<option value="distance">b − квадрат расстояния</option>
<option value="cosine">10 × косинус + b</option>
<option value="shift">10 × косинус + b, максимум по 9 сдвигам</option>
</select></label>
<section></section>
<footer><div class="line"><span>−1 <span class="legend"></span> +1</span><code>v = (R − B) / 255</code></div>
Наведите курсор или коснитесь пикселя для сравнения одного и того же параметра. Стрелки перемещают выделение. Координаты и индексы начинаются с нуля.</footer></main>
<script>
const data=DATA;
const modes=[
 ['-mlp',25,30,'63 → 10 ReLU → 10. Каждые три строки содержат 63 веса W₁, смещение b₁, 10 весов W₂ и смещение b₂.'],
 ['',40,16,'63 → 10. В каждом блоке 8 × 8 первый пиксель хранит b, остальные 63 хранят W. Блоки идут по классам от 0 до 9.'],
 ['-maxout',140,224,'783 → 40 → 10. В каждом блоке 28 × 28 первый пиксель хранит b, остальные 783 хранят W. Из четырёх откликов класса берётся максимальный.'],
 ['-head',25,30,'63 → 10 ReLU → 10. Первые 640 параметров взяты из линейной сети того же генератора. Ещё 110 параметров получены отдельным запросом. Формат совпадает с вариантом «Один PNG».'],
 ['-cosine',70,56,'195 → 20 → 10. Два нейрона на цифру. В каждом блоке 14 × 14 первый пиксель хранит b. По умолчанию используется косинусное сходство.'],
 ['-distance',140,224,'783 → 40 → 10. Четыре нейрона на цифру. Каждый блок 28 × 28 кодирует b и координаты центра. По умолчанию используется квадрат расстояния.']
];
const rule=document.querySelector('#rule');
function refresh(){
 for(const p of panels){
  const count=p.control?p.control[rule.value]:p.correct;
  p.result.textContent=(count/100).toFixed(2).replace('.',',')+'%';
 }
}
rule.onchange=refresh;
let width,height,px,py,panels=[],mode;
const buttons=[...document.querySelectorAll('button')];
function address(x,y){
 if(width===25){
   const i=Math.floor(y/3), k=(y%3)*25+x;
   return k<63?'W₁['+i+', '+k+']':k===63?'b₁['+i+']':k<74?'W₂['+i+', '+(k-64)+']':'b₂['+i+']';
 }
 const n=width/5, i=Math.floor(y/n)*5+Math.floor(x/n),k=(y%n)*n+x%n;
 return k?'W['+i+', '+(k-1)+']':'b['+i+']';
}
function select(x,y){
 px=Math.max(0,Math.min(width-1,x));py=Math.max(0,Math.min(height-1,y));
 for(const panel of panels){
  if(!panel.rgb)continue;
  const idx=4*(py*width+px),r=panel.rgb[idx],b=panel.rgb[idx+2];
  Object.assign(panel.mark.style,{left:px*100/width+'%',top:py*100/height+'%',width:100/width+'%',height:100/height+'%'});
  panel.coord.textContent='('+px+', '+py+')';
  panel.value.textContent=address(px,py)+' = '+((r-b)/255).toFixed(6);
  panel.color.textContent='RGB ('+r+', 0, '+b+')';
  panel.chip.style.background='rgb('+r+',0,'+b+')';
 }
}
function show(m){
 mode=m;
 const [suffix,w,h,desc]=modes[m];width=w;height=h;
 rule.parentElement.hidden=w===25;
 rule.options[3].disabled=w<70;
 rule.value=m===5?'distance':m===4?'cosine':'linear';
 buttons.forEach((v,i)=>v.setAttribute('aria-pressed',String(m===i)));
 document.querySelector('#desc').textContent=desc;
 const section=document.querySelector('section');section.replaceChildren();panels=[];
 for(const [key,label] of [['imagegen','ImageGen'],['nanobanana','Nano Banana']]){
  const article=document.createElement('article');
  if(!data[key+suffix]){article.textContent=label+' · Нет результата генерации';section.append(article);continue}
  const [correct,encoded,control]=data[key+suffix];
  article.innerHTML='<header><h2></h2><strong></strong></header><div class="pic" tabindex="0"><img><i></i></div><div class="line"><code></code><small></small></div><div class="line"><small><span class="chip"></span><span class="color"></span></small><a>Скачать PNG</a></div>';
  section.append(article);
  const q=s=>article.querySelector(s),pic=q('.pic'),img=q('img');
  q('h2').textContent=label;q('strong').textContent=(correct/100).toFixed(2).replace('.',',')+'%';
  pic.style.maxWidth=w>h?'100%':w===25?'340px':'310px';
  const panel={correct,control,result:q('strong'),mark:q('i'),coord:q('small'),value:q('code'),chip:q('.chip'),color:q('.color')};panels.push(panel);
  img.onload=()=>{
   const c=document.createElement('canvas');c.width=w;c.height=h;
   const ctx=c.getContext('2d');ctx.drawImage(img,0,0);panel.rgb=ctx.getImageData(0,0,w,h).data;select(px,py);
  };
  img.alt=label+' · '+w+' × '+h;
  img.src='data:image/png;base64,'+encoded;q('a').href=img.src;q('a').download=key+suffix+'.png';
  pic.onpointerdown=pic.onpointermove=e=>{const box=pic.getBoundingClientRect();select(Math.floor((e.clientX-box.left)*w/box.width),Math.floor((e.clientY-box.top)*h/box.height))};
  pic.onkeydown=e=>{const delta={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[e.key];if(delta){e.preventDefault();select(px+delta[0],py+delta[1])}};
 }
 refresh();
 select(w===25?13:0,w===25?2:0);
}
buttons.forEach((b,i)=>b.onclick=()=>show(i));show(3);
</script></html>"""
(root / "compare.html").write_text(page.replace("=DATA;", "="+json.dumps(data)+";"), encoding="utf-8")
