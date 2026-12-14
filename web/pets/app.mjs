import {petRibbon} from './flow.mjs';
import {get,unpack} from '../engine.mjs';
import {Pets,modelName,label,animal,stats,score} from './net.mjs';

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
  const a=scores['astra-'+kind()],b=scores['antigravity-'+kind()];
  list=[];
  for(let i=0;i<2000;i++){
    const dog=!!animal(data,i);
    if(mode==='cat'&&dog||mode==='dog'&&!dog)continue;
    if(mode==='wrong'&&dog===(score(scores[selected],i,flip())>0))continue;
    if(mode==='split'&&(!a||!b||(score(a,i,flip())>0)===(score(b,i,flip())>0)))continue;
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

function run(){
  $('rerun').disabled=true;
  const worker=new Worker('worker.mjs',{type:'module'});
  worker.onerror=e=>{worker.terminate();fail(e);};
  worker.onmessage=({data:r})=>{
    if(!r.scores){status(modelName(r.id)+' · проверено '+r.n+' из 2 000');return;}
    worker.terminate();
    try{
      scores=r.scores; metrics={};
      for(const [id,arr] of Object.entries(scores)){
        metrics[id]={plain:stats(arr,data,false),flip:stats(arr,data,true)};
        if(JSON.stringify(metrics[id])!==JSON.stringify(reference.models[id]))throw Error('Разница с архивом · '+id);
      }
      $('rerun').disabled=false;$('ready').hidden=false;status('');
      choose(selected||Object.keys(scores).find(id=>id.endsWith('cnn'))||Object.keys(scores)[0]);
    }catch(e){fail(e);}
  };
  worker.postMessage({module,weights,data});
}
async function boot(){
  const [wasm,raw,w,r]=await Promise.all([get('../lab.wasm'),unpack('test.gz'),get('weights.json'),get('results.json')]);
  module=await WebAssembly.compile(await wasm.arrayBuffer());
  net=new Pets(module);data=new Uint8Array(raw);weights=await w.json();reference=await r.json();
  $('rerun').onclick=run;run();
}
boot().catch(fail);
