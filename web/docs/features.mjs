import {bitLab} from './bits.mjs';
import {Network,get,unpack,argmax,sample} from '../engine.mjs';
import {el,pixels,$} from '../view.mjs';
import {fmt,percent} from '../models.mjs';

const url=path=>new URL('../'+path,import.meta.url);
const data=name=>unpack(url('data/'+name+'.gz'));
const mode=$('demo-mode'),digit=$('demo-digit'),next=$('demo-next');
const grid=$('demo-grid'),state=$('demo-state');
function pic(name,values,n,ink=false){
  const c=el('canvas');
  c.setAttribute('aria-label',name);
  pixels(c,values,n,values.reduce((v,x)=>Math.max(v,Math.abs(x)),0),ink);
  return c;
}
async function start(){
  const [module,models,rawX,rawY]=await Promise.all([
    get(url('lab.wasm')).then(r=>r.arrayBuffer()).then(b=>WebAssembly.compile(b)),
    get(url('data/catalog.json')).then(r=>r.json()),
    data('t10k-images-idx3-ubyte'),data('t10k-labels-idx1-ubyte')
  ]);
  const images=new Uint8Array(rawX,16),labels=new Uint8Array(rawY,8);
  bitLab({module,images,labels,models}).catch(e=>{$('bit-state').textContent=e.message;});
  const nets=new Map();
  await Promise.all([...mode.options].map(async opt=>{
    const spec=models.find(m=>m.feature===opt.value||m.id===opt.value);
    const weights=new Float32Array(await data(spec.id));
    nets.set(opt.value,new Network(module,spec,weights));
  }));
  for(let i=0;i<10;i++)digit.add(new Option('Цифра '+i,i));
  digit.value='9';
  let index=labels.indexOf(+digit.value);
  function show(){
    const goal=+digit.value,net=nets.get(mode.value),x=sample(images,index);
    const logits=net.predict(x,true),win=argmax(logits),w=net.weights;
    state.textContent='№ '+(index+1)+' · сеть выбрала '+win+' · оценка класса '+goal+' равна '+fmt(logits[goal])+
      ' · точность сети '+percent(net.spec.correct);
    const gain=net.spec.drawn?.gains?.[goal];
    $('demo-bias').textContent='Смещение класса '+goal+' равно '+fmt(w[2000+goal])+
      (gain?'. Веса и смещение уже умножены на '+fmt(gain):'');
    grid.replaceChildren(pic('Вход MNIST',x,28,true));
    for(const text of ['Ядро 3×3','ReLU','Вес для '+goal,'Вклад'])grid.append(el('span','',text));
    const edges=['Слева','Справа','Сверху','Снизу'];
    for(let i=0;i<4;i++){
      const label=edges[i],v=40+196*goal+49*i;
      const weight=w.subarray(v,v+49);
      const contribution=weight.reduce((a,b,j)=>a+b*net.h[49*i+j],0);
      grid.append(el('span','',label),pic(label+' · ядро',w.subarray(i*9,i*9+9),3),
        pic(label+' · отклик',net.maps.subarray(784*i,784*i+784),28,true),
        pic(label+' · веса выхода',weight,7),
        el('strong','',(contribution>0?'+':'')+fmt(contribution)));
    }
  }
  digit.onchange=()=>{index=labels.indexOf(+digit.value);show();};
  next.onclick=()=>{
    index=labels.indexOf(+digit.value,index+1);
    if(index<0)index=labels.indexOf(+digit.value);
    show();
  };
  mode.onchange=show;
  $('try-gain').onclick=()=>{mode.value='drawn-nano-gain';show();};
  show();
}
start().catch(e=>{state.textContent='Ошибка загрузки примера. '+e.message;});
