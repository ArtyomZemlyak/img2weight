import {petRibbon} from './flow.mjs';
import {get,unpack} from '../engine.mjs';
import {recipes,decodeQuant,quantName} from './quant.mjs';
import {group,groups,decodePhase,quantModels} from './fur.mjs';
import {Pets,names,modelName,label,animal,stats,score} from './net.mjs';

const $=id=>document.getElementById(id);
function el(tag,text,cls){
  const n=document.createElement(tag);
  if(text!==undefined)n.textContent=text;
  if(cls)n.className=cls;
  return n;
}
const fmt=x=>Number(x.toPrecision(5)).toString().replace('.',',');
const pct=n=>(n/20).toFixed(2).replace('.',',')+'%';
const flip=()=>$('flip').checked;
let data,weights,reference,module,net,scores,metrics,custom,selected,index=0,list=[];
const sample=i=>data.subarray(3073*i+1,3073*(i+1));
const photo=()=>custom||sample(index);
const status=text=>{ $('status').hidden=!text; $('status').textContent=text; };
const fail=e=>{status('Ошибка · '+e.message);$('rerun').disabled=false;};
const kind=()=>selected.split('-')[1];
function draw(c,rgb){
  c.width=c.height=32;
  const ctx=c.getContext('2d'),im=ctx.createImageData(32,32);
  for(let i=0;i<1024;i++){
    for(let k=0;k<3;k++)im.data[i*4+k]=rgb[k*1024+i];
    im.data[i*4+3]=255;
  }
  ctx.putImageData(im,0,0);
}
function options(id,values){
  const old=$(id).value;
  $(id).replaceChildren(...values.map(([value,name])=>new Option(name,value)));
  if(values.some(([v])=>v===old))$(id).value=old;
}
function choose(id){
  selected=id;
  const m=quantModels[id];
  $('quantInfo').hidden=!m;
  if(m){
    $('quantLevels').textContent=quantName(m)+' · уровней на выходе '+m.levels;
    $('quantBytes').textContent=m.bytes+' Б + 4 Б смещения';
    $('quantDownload').href='quant/'+m.file;
    $('quantDownload').textContent='Скачать '+(m.bytes+4)+' Б';
    $('quantNote').textContent='Ненулевых весов выхода '+m.nonzero+' из 200. '+
      (m.bank==='common'?'Общие ядра ImageGen хранятся отдельно. ':'В файл входят 72 веса ядер 3 × 3. ')+
      'Смещение вычислено по синтетике. Вход и отклики остаются вещественными.';
  }
  const keys=id.startsWith('mean-')?['astra-'+kind(),'antigravity-'+kind()]:[id];
  options('part',keys.map(k=>[k,modelName(k).split(' · ')[0]]));
  $('part').hidden=keys.length===1;
  options('channel',kind()==='cnn'?Array.from({length:8},(_,i)=>[String(i),'Фильтр '+(i+1)]):
    ['Красный','Зелёный','Синий'].map((s,i)=>[String(i),s]));
  $('author').textContent=modelName(id);
  filter();
}
function filter(){
  const mode=$('subset').value;
  if(!$('rerun').disabled)status('');
  const all=Object.values(scores);
  list=[];
  for(let i=0;i<2000;i++){
    const dog=!!animal(data,i);
    if(mode==='cat'&&dog||mode==='dog'&&!dog)continue;
    if(mode==='wrong'&&dog===(score(scores[selected],i,flip())>0))continue;
    if(mode==='split'&&all.every(a=>(score(a,i,flip())>0)===(score(scores[selected],i,flip())>0)))continue;
    list.push(i);
  }
  if(!list.length){$('subset').value='all';filter();status('Нет подходящих фото. Показаны все примеры.');return;}
  if(!list.includes(index))index=list[0];
  render();
}
function show(i){index=i;custom=null;render();}
function move(n){show(list[(list.indexOf(index)+n+list.length)%list.length]);}
$('next').onclick=()=>move(1);
$('prev').onclick=()=>move(-1);
$('subset').onchange=()=>{custom=null;filter();};
$('flip').onchange=filter;
$('part').onchange=$('channel').onchange=inspect;
$('upload').onclick=()=>$('file').click();
$('file').onchange=async()=>{
  const f=$('file').files[0];
  if(!f)return;
  $('file').value='';
  try{
    const img=await createImageBitmap(f);
    const c=el('canvas'),s=Math.min(img.width,img.height);
    c.width=c.height=32;
    const ctx=c.getContext('2d');
    ctx.fillStyle='white';ctx.fillRect(0,0,32,32);
    ctx.drawImage(img,(img.width-s)/2,(img.height-s)/2,s,s,0,0,32,32);
    img.close();
    const pix=ctx.getImageData(0,0,32,32).data;
    custom=Uint8Array.from({length:3072},(_,i)=>pix[(i%1024)*4+Math.floor(i/1024)]);
    status('');render();
  }catch(e){fail(e);}
};

function render(){
  const pos=list.indexOf(index);
  $('counter').textContent=custom?'32 × 32':(pos+1)+' / '+list.length;
  $('truth').textContent=custom?'Своё фото':label(animal(data,index))+' №'+(index+1);
  draw($('photo'),photo());
  $('thumbs').replaceChildren();
  const start=Math.floor(pos/10)*10;
  for(const i of list.slice(start,start+10)){
    const b=el('button'),c=el('canvas');
    draw(c,sample(i));b.append(c);
    b.setAttribute('aria-current',String(!custom&&index===i));
    b.setAttribute('aria-label','Фото '+(i+1));
    b.onclick=()=>show(i);$('thumbs').append(b);
  }
  const values={};
  $('rows').replaceChildren();
  for(const [id,arr] of Object.entries(scores)){
    if(!custom)values[id]=score(arr,index,flip());
    else if(weights[id]){
      net.load(weights[id]);
      const direct=net.predict(custom);
      values[id]=flip()?(direct+net.predict(custom,true))/2:direct;
    }else{
      const k=id.split('-')[1];
      values[id]=(values['astra-'+k]+values['antigravity-'+k])/2;
    }
    const value=values[id],dog=Number(value>0);
    const result=metrics[id][flip()?'flip':'plain'];
    const tr=el('tr',undefined,id===selected?'active':''),cell=el('td');
    const [name,arch]=modelName(id).split(' · ');
    const btn=el('button',name);btn.append(el('small',arch));cell.append(btn);
    btn.setAttribute('aria-pressed',String(id===selected));
    tr.onclick=()=>choose(id);
    tr.append(cell,el('td',label(dog),custom?'':dog===animal(data,index)?'ok':'miss'),
      el('td',fmt(value)),el('td',pct(result.correct)));
    $('rows').append(tr);
    if(id!==selected)continue;
    $('matrixTitle').textContent=modelName(id);
    $('confusion').replaceChildren(el('span',''),el('span','Кошка'),el('span','Собака'));
    for(let i=0;i<2;i++){
      $('confusion').append(el('span',label(i)));
      result.confusion[i].forEach((n,j)=>$('confusion').append(el('strong',n,i===j?'ok':'miss')));
    }
    $('hint').textContent='Верно '+result.correct+' из 2 000 · '+(flip()?'с отражением':'исходный вход')+' · случайный уровень 50%';
  }
  inspect();
  petRibbon($('flow'),selected,()=>{
    const input=el('canvas');draw(input,photo());
    return {net,weights,rgb:photo(),flip:flip(),input,inputName:$('truth').textContent,part:$('part').value};
  });
}

function heat(name,values,n){
  const card=el('figure'),c=el('canvas'),ctx=c.getContext('2d');
  c.width=c.height=n;
  const scale=Math.max(1e-14,...values.map(Math.abs));
  values.forEach((v,i)=>{
    const t=Math.abs(v)/scale;
    ctx.fillStyle=v>=0?'rgb('+(15+240*t)+','+(16+60*t)+','+(30+45*t)+')':
      'rgb('+(15+34*t)+','+(16+108*t)+','+(30+225*t)+')';
    ctx.fillRect(i%n,Math.floor(i/n),1,1);
  });
  const point=e=>{
    const r=c.getBoundingClientRect();
    const cell=x=>Math.min(n-1,Math.max(0,Math.floor(x*n)));
    const x=cell((e.clientX-r.left)/r.width),y=cell((e.clientY-r.top)/r.height);
    $('value').textContent=name+' ['+y+', '+x+'] = '+values[y*n+x];
  };
  c.onpointermove=c.onclick=point;
  card.append(c,el('figcaption',name));$('maps').append(card);
}
function inspect(){
  const key=$('part').value,p=weights[key],cnn=kind()==='cnn',j=+$('channel').value;
  const n=cnn?5:8,len=n*n,i=j*len;
  net.load(p);
  let value=net.predict(photo());
  const features=net.features.slice(i,i+len),terms=net.terms.slice(i,i+len);
  if(flip()){
    value=(value+net.predict(photo(),true))/2;
    for(let k=0;k<len;k++){
      features[k]=(features[k]+net.features[i+k])/2;
      terms[k]=(terms[k]+net.terms[i+k])/2;
    }
  }
  $('maps').replaceChildren();
  if(cnn)['Ядро R','Ядро G','Ядро B'].forEach((s,c)=>{
    const start=j*27+c*9;
    heat(s,p.slice(start,start+9),3);
  });
  const offset=(cnn?224:0)+i;
  heat(cnn?'Признак':'Вход',features,n);
  heat(cnn?'Веса V':'Веса W',p.slice(offset,offset+len),n);
  heat('Вклад',terms,n);
  $('value').textContent=(cnn?'Веса V':'Веса W')+' [0, 0] = '+p[offset];
  $('summary').textContent=(cnn?'Смещение фильтра '+p[216+j]+' · ':'')+'Сумма вкладов канала '+fmt(terms.reduce((a,b)=>a+b,0))
    +' · Смещение выхода '+p.at(-1)+' · Итог сети '+fmt(value);
}

let active,worker,editWorker;
const tiny='synnanobits-cnn';
function editor(blob,report){
  const copy=blob.slice(),buttons=[];
  function edit(channel=report.bit>>3){
    const edited=decodePhase(copy,weights[tiny]);
    $('editedChannel').textContent='Карта фильтра '+(channel+1);
    for(const [id,p] of [['before',weights[tiny]],['after',edited]]){
      const ctx=$(id).getContext('2d');
      for(let j=0;j<25;j++){
        const w=p[224+25*channel+j],v=Math.round(Math.abs(w)*255*25/8);
        ctx.fillStyle=w>0?'rgb('+v+',0,0)':'rgb(0,0,'+v+')';
        ctx.fillRect(j%5,Math.floor(j/5),1,1);
      }
    }
    buttons.forEach((b,i)=>{
      const bit=copy[i>>3]>>(i%8)&1;
      b.textContent=String(bit);
      b.setAttribute('aria-pressed',String(!!bit));
    });
    editWorker?.terminate();
    editWorker=null;
    const out=$('bitScore');
    if(copy.every((b,i)=>b===blob[i])){
      out.textContent='Исходная точность · '+pct(reference.models[tiny].plain.correct);
      return;
    }
    out.textContent='Пересчитываем…';
    const current=editWorker=new Worker('worker.mjs',{type:'module'});
    current.onerror=()=>{if(current===editWorker)out.textContent='Ошибка пересчёта';};
    current.onmessage=({data:r})=>{
      if(!r.scores||current!==editWorker)return;
      const a=r.scores[tiny],m=stats(a,data,false);
      let changed=0;
      for(let i=0;i<2000;i++)if((a[i]>0)!==(scores[tiny][i]>0))changed++;
      out.textContent='Точность · '+pct(m.correct)+' · изменений ответов '+changed+' из 2 000';
      current.terminate();editWorker=null;
    };
    current.postMessage({module,data,weights:{[tiny]:edited}});
  }
  for(let i=0;i<64;i++){
    const b=el('button');
    b.title='Бит № '+i+' · фильтр '+(1+(i>>3));
    b.setAttribute('aria-label',b.title);
    b.onclick=()=>{copy[i>>3]^=1<<(i%8);edit(i>>3);};
    buttons.push(b);$('bits').append(b);
  }
  $('sensitive').textContent='Пример с битом № '+report.bit;
  $('sensitive').onclick=()=>{copy.set(blob);buttons[report.bit].click();};
  $('resetBits').onclick=()=>{copy.set(blob);edit();};
  edit();
}

async function run(){
  worker?.terminate();
  $('rerun').disabled=true;
  $('ready').hidden=true;
  status('Вычисляем прогнозы…');
  const current=worker=new Worker('worker.mjs',{type:'module'});
  current.onerror=e=>{current.terminate();if(worker===current)fail(e);};
  current.onmessage=({data:r})=>{
    if(current!==worker)return;
    if(!r.scores){status(modelName(r.id)+' · проверено '+r.n+' из 2 000');return;}
    current.terminate();
    try{
      scores=r.scores; metrics={};
      for(const [id,arr] of Object.entries(scores)){
        metrics[id]={plain:stats(arr,data,false),flip:stats(arr,data,true)};
        if(JSON.stringify(metrics[id])!==JSON.stringify(reference.models[id]))throw Error('Разница с архивом · '+id);
      }
      $('rerun').disabled=false;$('ready').hidden=false;status('');
      const start=active==='old'?'astra-cnn':Object.keys(scores)[0];
      choose(scores[selected]?selected:start);
    }catch(e){fail(e);}
  };
  if(active==='quant'){
    const family=$('quantMethod').value;
    $('quantRule').textContent=recipes[family][1];
    try{
      const items=Object.entries(quantModels).filter(([,m])=>m.family===family);
      const subset=await Promise.all(items.map(async ([id,m])=>{
        if(!weights[id]){
          const raw=await (await get('quant/'+m.file)).arrayBuffer();
          weights[id]=decodeQuant(new Uint8Array(raw),m,weights['synsource-cnn']);
        }
        return [id,weights[id]];
      }));
      if(current===worker)current.postMessage({module,weights:Object.fromEntries(subset),data});
    }catch(e){current.terminate();if(current===worker)fail(e);}
    return;
  }
  const subset=Object.fromEntries(Object.entries(weights).filter(([id])=>group(id)===active));
  current.postMessage({module,weights:subset,data});
}
function changeGroup(which){
  active=which;
  $('quant').hidden=active!=='quant';
  $('resetBits').click();
  $('phase').hidden=active!=='phase';
  $('method').textContent=groups[active][1];
  for(const b of $('series').children)b.setAttribute('aria-pressed',String(b.value===active));
  run();
}
async function boot(){
  const [wasm,raw,w,r,f,c,b,q]=await Promise.all([get('../lab.wasm'),unpack('test.gz'),get('weights.json'),
    get('results.json'),get('fur/models.json'),get('fur/catalog.json'),get('fur/phase.bin'),get('quant/models.json')]);
  module=await WebAssembly.compile(await wasm.arrayBuffer());
  const extra=await f.json();
  Object.assign(names,await c.json());
  net=new Pets(module);data=new Uint8Array(raw);weights={...await w.json(),...extra.weights};
  reference=await r.json();Object.assign(reference.models,extra.models);
  Object.assign(quantModels,await q.json());
  for(const [id,m] of Object.entries(quantModels)){
    names[id]=quantName(m);reference.models[id]=m.metrics;
  }
  options('quantMethod',Object.entries(recipes).map(([v,[label]])=>[v,label]));
  $('quantMethod').value='pair';
  $('quantMethod').onchange=run;
  const bytes=new Uint8Array(await b.arrayBuffer());
  weights[tiny]=decodePhase(bytes,weights[tiny]);
  editor(bytes,extra.tiny);
  for(const [id,[title]] of Object.entries(groups)){
    const tab=el('button',title);tab.value=id;
    tab.onclick=()=>{if(active!==id)location.hash=id;};
    $('series').append(tab);
  }
  const route=()=>changeGroup(Object.hasOwn(groups,location.hash.slice(1))?location.hash.slice(1):'syn');
  window.addEventListener('hashchange',route);
  $('rerun').onclick=run;route();
}
boot().catch(fail);
