import {Network,moduleFile,get,dataset,argmax,sample} from './engine.mjs';
import {grouped,fmt,percent,weights,structure,parseJSON,exportJSON,average} from './models.mjs';
import {$,el,button,pixels,bars,icons} from './view.mjs';
import {inspector} from './inspector.mjs';

import {networkRibbon,builderRibbon,getBank,keepImport} from './mnist-flow.mjs';
import {provenance} from './provenance.mjs';
import {fromImage} from './image.mjs';
icons();
let module,models,images,labels,bank,activePage,idx=0,custom=false,slot=0;
const version=[0,0];
const x=new Float32Array(784), nets=[], base=[],history=[], edits=new Map();
const inspect=inspector(changed=>{
  if(changed){
    const net=nets[0];
    if(net.spec.dirty) edits.set(net.spec.id,net.weights.slice());else edits.delete(net.spec.id);
    $('differences').hidden=true;
  }
  render();
});
const showError=err=>{$('error').hidden=false;$('error').textContent=err.message || String(err)};
window.addEventListener('unhandledrejection',e=>showError(e.reason));
const nameOf=m=>m.title+' · '+m.source;
const origin=()=>custom?'Свой рисунок':'MNIST № '+fmt(idx+1);
const chooseIndex=i=>{history.length=0;custom=false;idx=(i+labels.length)%labels.length;sample(images,idx,x);render();strip()};
const random=()=>chooseIndex(Math.floor(Math.random()*labels.length));
function strip(){
  const target=$('strip');target.replaceChildren();
  const start=Math.min(Math.floor(idx/16)*16,labels.length-16);
  for(let i=start;i<start+16;i++){
    const b=button('',()=>chooseIndex(i),'thumb'+(i===idx&&!custom?' selected':''));
    const c=el('canvas');pixels(c,sample(images,i),28,1,true);
    b.append(c);b.title='№ '+(i+1)+' · '+labels[i];b.setAttribute('aria-label',b.title);target.append(b);
  }
  $('index').value=idx+1;
}
function render(){
  const net=nets[0],m=net.spec;
  if(nets[1] && nets[1].spec.id===m.id)nets[1].weights.set(net.weights);
  if(activePage==='compare')return compare();
  if(activePage!=='lab')return;
  const scores=net.predict(x,true),winner=argmax(scores);
  const second=Array.from(scores.keys()).sort((a,b)=>scores[b]-scores[a])[1];
  $('group').textContent=m.source+'   /   '+m.group+(m.dirty?'   /   изменена':'');
  $('name').textContent=m.title;
  $('arch').textContent=structure(m)+'   ·   '+fmt(m.length)+' параметров'+(m.views>1?'   ·   9 входов':'');
  $('baseline').textContent=m.dirty?'—':percent(m.correct);
  $('verdict').textContent=custom?'':labels[idx]===winner?'✓ Верно':'Ошибка';
  $('verdict').className=!custom && labels[idx]!==winner?'wrong':'';
  $('winner').textContent=winner;$('winnerTitle').textContent='Цифра '+winner;
  $('runner').textContent='Второе место — '+second;
  $('origin').textContent=origin();$('truth').textContent=custom?'':'Метка '+labels[idx];
  $('undo').disabled=!history.length;
  pixels($('input'),x,28,1,true);
  inspect.draw(winner);
  bars($('scores'),scores,winner);
}
async function setNetwork(m,i=0){
  const token=++version[i];
  const original=await weights(m);
  if(token!==version[i])return;
  const net=new Network(module,m,edits.get(m.id)||original);
  base[i]=original;nets[i]=net;
  if(!i){inspect.setup(net,original);networkRibbon($('flow'),net,x,origin,original);}
  $('differences').hidden=true;
  $('error').hidden=true;
  if(activePage)render();
}
function catalog(){
  const q=$('query').value.toLowerCase().trim();
  const found=models.filter(m=>(nameOf(m)+' '+m.group+' '+m.id).toLowerCase().includes(q));
  const box=$('list');box.replaceChildren();
  if(!found.length)box.textContent='Подходящих моделей нет';
  for(const g of grouped(found,'group')){
    box.append(el('h3','',g));
    for(const m of found.filter(m=>m.group===g)){
      const b=button('',async()=>{
        $('catalog').close();await setNetwork(m,slot);
      },nets[slot]?.spec===m?'chosen':'');
      b.append(el('span','',m.title),el('span','muted',m.source),el('span','spacer'),el('strong','',m.dirty?'изменена':percent(m.correct)));box.append(b);
    }
  }
}
function selectModel(i){
  slot=i;$('query').value='';catalog();$('catalog').showModal();$('query').focus();
}
$('choose').onclick=()=>selectModel(0);$('query').oninput=catalog;
$('details').onclick=()=>{
  const m=nets[0].spec;
  const plan=provenance(m);
  const desc={
    'Спектр и цвет':plan.rule,
    'Нарисованный выход':plan.rule,
    'Карты направлений':plan.rule,
    'Прямое чтение':plan.rule,
    'Один ответ':`${m.source} получила задание на две сети. Веса и смещения взяты из единственного ответа без обучения, подбора и доступа к тестовым примерам.`,
    'С валидацией':'16 карт выровнены и усреднены с разными ширинами и наклонами. Геометрия выбрана по размеченной части train из 24 вариантов. На отдельных 30 000 примерах точность 79,27%.',
    'Усреднение':'Слой построен из карт двух генераторов. Для исходного среднего каждая цифра представлена четырьмя фильтрами на генерацию. Варианты с обработкой проверялись после первых замеров.',
    'Объединение CNN':'240 фильтров из трёх генераций ImageGen и трёх Nano Banana. Сравнение способов объединения выполнялось на одних и тех же фильтрах.',
    'Первые опыты':'Веса получены из яркости изображений ImageGen и нормированы. В augmented использованы 75 преобразований каждой карты. Варианты исследовались на одном тесте.',
    'Изображения':'Цвет кодирует знак и величину коэффициента. Красный канал увеличивает значение, синий уменьшает. В вариантах 3×3 выходной слой получен отдельной генерацией.',
    'Пиксельные веса':plan.rule+' Верхний левый пиксель входа исключён. Входы 8×8 и 14×14 получены усреднением по площади.',
    'Свои модели':'Эта модель доступна в текущей вкладке. Сохраните её в JSON перед перезагрузкой.'
  };
  const notes=$('notes');
  notes.replaceChildren(el('p','',nameOf(m)),el('p','',desc[m.group]),el('p','',structure(m)+'. Вход x = яркость / 255'+(m.center?' − '+fmt(m.center):'')+'.'));
  if(m.views===9)notes.append(el('p','','Для каждой цифры взят максимум по девяти входам. В инспекторе показан вариант, давший победившую оценку.'));
  notes.append(el('p','','Оценки — выходы сети до softmax. Побеждает наибольшее число. Цвет веса зависит от его знака. Для изменения выберите карту, укажите ячейку на увеличении и подтвердите новое число.'));
  if(m.dirty)notes.append(el('p','','Исходная точность больше не относится к этой копии. Запустите проверку заново.'));
  const docs=new Map();
  for(const s of plan.sources){
    if(s.prompt)docs.set(s.prompt,'Задание · '+s.prompt);
    if(s.raw&&s.type==='text')docs.set(s.raw,'Ответ · '+s.name);
  }
  for(const [path,title] of docs){
    const a=el('a','',title+' ↗');a.href='sources/'+path;a.target='_blank';a.rel='noopener';notes.append(a);
  }
  $('about').showModal();
};

function compare(){
  pixels($('shared'),x,28,1,true);
  $('sharedName').textContent=origin()+(custom?'':' · Метка '+labels[idx]);
  $('pair').replaceChildren();
  nets.forEach((net,i)=>{
    const m=net.spec,scores=net.predict(x),w=argmax(scores);
    const card=el('article');
    const result=el('div','result');
    result.append(el('strong','',w),el('span','',custom?'Ответ сети':labels[idx]===w?'Верно':'Ошибка'));
    const chart=el('div','bars');bars(chart,scores,w);
    card.append(button(nameOf(m)+'  ▾',()=>selectModel(i)),el('p','muted',structure(m)+' · '+(m.dirty?'изменена':percent(m.correct))),result,chart);
    const entry=el('div','flow-entry');
    networkRibbon(entry,net,x,origin,base[i]);card.append(entry);
    $('pair').append(card);
  });
}
function route(){
  activePage=['compare','builder'].includes(location.hash.slice(1))?location.hash.slice(1):'lab';
  for(const page of ['lab','compare','builder']) $(page).hidden=page!==activePage;
  for(const a of document.querySelectorAll('nav a'))a.classList.toggle('active',a.hash==='#'+activePage);
  if(activePage==='builder')builder();else render();
  window.scrollTo(0,0);
}
function add(modelsToAdd){
  for(const m of modelsToAdd)new Network(module,m,m.values);
  models.unshift(...modelsToAdd);
  location.hash='lab';setNetwork(modelsToAdd[0]);
}
$('export').onclick=()=>{
  const net=nets[0],blob=new Blob([exportJSON(net.spec,net.weights)],{type:'application/json'});
  const a=el('a');a.href=URL.createObjectURL(blob);a.download=net.spec.id+'.json';a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
$('import').onclick=$('own').onclick=()=>{$('badImport').textContent='';$('importer').showModal()};
$('format').onchange=()=>{
  const mode=$('format').value,json=mode==='json';
  $('file').value='';$('badImport').textContent='';
  $('file').accept=json?'.json,.txt':(mode.startsWith('atlas')||mode.startsWith('native'))?'.png,.jpg,.jpeg':'.png';
  $('offset').hidden=json||mode.startsWith('blind')||mode.startsWith('native');
  $('offset').value=mode.endsWith('cnn')?'0.35':'0';
  $('raw').hidden=!json;$('fileTip').hidden=json;
  $('fileTip').textContent=mode.startsWith('native')?'Каждый вес или смещение равен (R − B) / 255. Для большого файла читаем пиксель в центре каждой ячейки. JPEG может отличаться от архивного декодирования.':mode.startsWith('atlas')?'PNG или JPEG без полей. Порядок классов 0–9. Первый пиксель каждой карты разделён между b и W.':'Используйте исходный PNG нужного размера без масштабирования.';
};
$('file').onchange=async()=>{
  if($('format').value!=='json')return;
  const file=$('file').files[0];
  if(!file)return;
  if(file.size>140000000){$('badImport').textContent='Файл больше 140 МБ';return;}
  $('raw').value=await file.text();
};
$('accept').onclick=async()=>{
  try{
    const format=$('format').value,raw=$('raw').value,file=$('file').files[0];
    const list=format==='json'?parseJSON(raw):[await fromImage(file,format,+$('offset').value)];
    add(keepImport(list,format,file,raw));$('importer').close();$('raw').value='';$('file').value='';
  } catch(e){$('badImport').textContent=e.message;}
};

const chosen=new Set([0,1,2,8,9,10]);
function updateBank(){
  [...$('bank').querySelectorAll('button')].forEach((b,i)=>b.setAttribute('aria-pressed',String(chosen.has(i))));
  $('chosen').textContent='Карт '+chosen.size+' · на цифру '+4*chosen.size;
  $('build').disabled=!chosen.size || !bank;
  builderRibbon($('buildFlow'),$('build').disabled?null:average(bank,[...chosen],$('trim').checked),bank);
}
async function builder(){
  if(bank)return;
  $('build').disabled=true;
  bank=await getBank();
  for(const [j,title] of ['ImageGen','Nano Banana'].entries()){
    const row=el('div','bankRow');$('bank').append(el('h3','',title),row);
    for(let i=8*j;i<8*(j+1);i++){
      const b=button('№ '+(i%8+1),()=>{if(chosen.has(i))chosen.delete(i);else chosen.add(i);updateBank()});
      const c=el('canvas');const offset=40*785*i+1;
      pixels(c,bank.subarray(offset,offset+784),28,255);
      b.prepend(c);b.title='Фильтр класса 0 · генерация '+(i%8+1);row.append(b);
    }
  }
  updateBank();
}
for(const [id,ids] of [['six',[0,1,2,8,9,10]],['all',Array.from({length:16},(_,i)=>i)],['none',[]]]){
  $(id).onclick=()=>{chosen.clear();ids.forEach(i=>chosen.add(i));updateBank()};
}
$('trim').onchange=updateBank;
$('build').onclick=()=>add([average(bank,[...chosen],$('trim').checked)]);

$('prev').onclick=()=>chooseIndex(idx-1);$('next').onclick=()=>chooseIndex(idx+1);
$('shuffle').onclick=$('another').onclick=random;
$('index').onchange=()=>chooseIndex(Math.min(10000,Math.max(1,Math.trunc(+$('index').value)))-1);
$('width').oninput=()=>$('diameter').textContent=fmt(+$('width').value)+' px';
let erasing=false,point,frame=0;
function save(){
  if(history.length>=40)history.shift();history.push([x.slice(),custom]);custom=true;strip();
}
$('draw').onclick=$('erase').onclick=e=>{
  erasing=e.currentTarget.id==='erase';
  $('draw').setAttribute('aria-pressed',String(!erasing));$('erase').setAttribute('aria-pressed',String(erasing));
};
$('clear').onclick=()=>{save();x.fill(0);render()};
$('undo').onclick=()=>{if(history.length){const [prev,state]=history.pop();x.set(prev);custom=state;strip();render()}};
$('grid').onclick=()=>$('grid').setAttribute('aria-pressed',String(!$('surface').classList.toggle('off')));
function paint(e){
  const rect=$('input').getBoundingClientRect();
  const u=(e.clientX-rect.left)*28/rect.width-.5,v=(e.clientY-rect.top)*28/rect.height-.5;
  const radius=+$('width').value/2+.5+(erasing?.7:0);
  const [a,b]=point||[u,v],steps=Math.max(1,Math.ceil(Math.hypot(u-a,v-b)*2));
  for(let step=1;step<=steps;step++){
    const xx=a+(u-a)*step/steps,yy=b+(v-b)*step/steps;
    for(let j=0;j<28;j++)for(let i=0;i<28;i++){
      const d=Math.hypot(i-xx,j-yy),p=i+28*j;
      const intensity=Math.min(1,Math.max(0,radius-d));
      x[p]=erasing?Math.min(x[p],1-intensity):Math.max(x[p],intensity);
    }
  }
  point=[u,v];
  if(!frame)frame=requestAnimationFrame(()=>{frame=0;render()});
}
$('input').onpointerdown=e=>{
  if(!e.isPrimary || e.button!==0)return;
  $('input').setPointerCapture(e.pointerId);save();point=null;paint(e);
};
$('input').onpointermove=e=>{if($('input').hasPointerCapture(e.pointerId))paint(e)};
$('input').onlostpointercapture=()=>{point=null};
window.addEventListener('keydown',e=>{
  if(activePage!=='lab'||document.querySelector('dialog[open]')||e.target.matches('input,textarea,select'))return;
  if(['ArrowLeft','ArrowRight'].includes(e.key))chooseIndex(idx+(e.key==='ArrowRight'?1:-1));
});

import {testPanel} from './test-panel.mjs';
async function start(){
  const [compiled,data,list]=await Promise.all([moduleFile(),dataset(),get('data/catalog.json').then(r=>r.json())]);
  module=compiled;images=data.images;labels=data.labels;models=list;
  const requested=new URLSearchParams(location.search).get('model');
  const first=models.find(m=>m.id===requested)??models[0];
  await setNetwork(first);
  await setNetwork(first===models[1]?models[0]:models[1],1);
  testPanel(nets,images,labels,chooseIndex);
  sample(images,idx,x);strip();route();
  $('runtime').textContent='Rust / WASM';$('loading').hidden=true;$('app').hidden=false;
  window.addEventListener('hashchange',route);
}
start().catch(e=>{$('loading').hidden=true;showError(e)});
