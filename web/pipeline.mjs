import {el,button,pixels} from './view.mjs';
import {fmt} from './models.mjs';

const archive=path=>new URL('sources/'+path,import.meta.url).href;
const original=s=>s.url||archive(s.raw);
const asset=(url,name)=>{
  const a=el('a','',name+' ↗');a.target='_blank';a.rel='noopener';a.href=url;
  return a;
};
const caption=(num,title)=>el('h3','flow-step',num+'   '+title);
const img=(url,name)=>{
  const i=el('img');i.src=url;i.alt=name;return i;
};
function picker(label,items){
  const select=el('select');
  select.setAttribute('aria-label',label);
  items.forEach((v,i)=>select.add(new Option(v,i)));
  return select;
}

// The compact entry point stays in sync with the current model, even after edits.
export function ribbon(host,key,plan,open,end='Прогноз'){
  if(host.dataset.model===key){host.firstChild.onclick=open;return;}
  host.dataset.model=key;
  const src=plan.sources[0];
  const b=button('',open,'flow-ribbon');
  const cover=src.type==='image'?img(original(src),src.name):el('code','','{ }');
  const label=plan.sources.length>1?'Исходники · '+plan.sources.length:src.type==='image'?'Исходная картинка':'Численный ответ';
  b.append(cover,el('strong','',label));
  for(const name of (end?['Веса',end]:['Веса']))b.append(el('span','arrow','→'),el('span','flow-way',name));
  b.append(el('span','spacer'),el('span','flow-link','Показать этапы ↗'));
  host.replaceChildren(b);
}

export function map(name,data,n,bias,skip=0){
  return {name,data,n,bias,skip};
}
function mapsView(maps,mark){
  const box=el('div','flow-matrix');
  const pick=picker('Карта весов или активаций',maps.map(m=>m.name));
  const c=el('canvas'),side=el('div'),value=el('output'),bias=el('div','small');
  c.tabIndex=0;
  const hint=el('div','muted small','Красный + / синий −. Яркость относительно максимума карты. Выберите ячейку или используйте стрелки.');
  const frame=el('div','flow-frame'),spot=el('span','flow-spot'),linked=el('div','flow-linked','Рамка на оригинале показывает область чтения.');
  frame.append(c,spot);
  side.append(value,bias,hint,linked);box.append(pick,frame,side);
  let current,cell;
  function show(i){
    const {n,skip,data}=current;
    cell=Math.min(n*n-1,Math.max(0,i));
    const actual=data[cell-skip];
    value.textContent='['+Math.floor(cell/n)+', '+cell%n+']  '+(actual===undefined?'нет веса':'= '+actual);
    c.setAttribute('aria-label',current.name+' '+value.textContent);
    Object.assign(spot.style,{width:100/n+'%',height:100/n+'%',left:cell%n*100/n+'%',top:Math.floor(cell/n)*100/n+'%'});
    const area=actual!==undefined&&current.area?current.area(cell):null;
    linked.textContent=current.describe?current.describe(cell):'Рамка на оригинале показывает область чтения.';
    linked.hidden=!area;mark(area);
  }
  function draw(){
    current=maps[+pick.value];
    const {data,n,skip}=current,a=new Float32Array(n*n);
    a.set(data,skip);
    const scale=a.reduce((s,v)=>Math.max(s,Math.abs(v)),0);
    pixels(c,a,n,scale);
    bias.textContent=current.bias===undefined?'':'Смещение '+current.bias+(current.biasInfo?' · '+current.biasInfo:'');
    show(a.findIndex(v=>Math.abs(v)===scale));
  }
  c.onpointermove=c.onclick=e=>{
    const r=c.getBoundingClientRect(),n=current.n;
    const pos=v=>Math.min(n-1,Math.max(0,Math.floor(v*n)));
    show(pos((e.clientY-r.top)/r.height)*n+pos((e.clientX-r.left)/r.width));
  };
  c.onkeydown=e=>{
    const step={ArrowLeft:-1,ArrowRight:1,ArrowUp:-current.n,ArrowDown:current.n}[e.key];
    if(step){e.preventDefault();show(cell+step);}
  };
  pick.onchange=draw;draw();
  return box;
}

function sourcePanel(plan,initial,choose){
  const left=el('div','flow-left'),sources=plan.sources;
  const pick=picker('Исходная генерация',sources.map((s,i)=>(i+1)+' / '+sources.length+'   '+s.name));
  pick.value=String(initial);
  const pager=el('div','flow-pager');
  function move(delta){pick.value=String((+pick.value+delta+sources.length)%sources.length);change();}
  const back=button('←',()=>move(-1)),next=button('→',()=>move(1));
  back.setAttribute('aria-label','Предыдущий исходник');next.setAttribute('aria-label','Следующий исходник');
  if(sources.length>1)pager.append(back,pick,next);
  else pager.append(el('h3','',sources[0].name));
  const controls=el('div','flow-controls'),viewer=el('div','flow-viewer'),meta=el('div','flow-meta');
  const prompt=button('01  Задание',()=>display(true)),answer=button('',()=>display(false));
  controls.append(prompt,answer);
  left.append(pager,controls,viewer,meta);
  let version=0,area=null,paint=null;
  function mark(rect){area=rect;paint?.();}
  function outline(a,pic){
    // SVG uses the same centered "meet" transform as object-fit:contain.
    const ns='http://www.w3.org/2000/svg';
    const svg=document.createElementNS(ns,'svg'),rect=document.createElementNS(ns,'rect');
    svg.setAttribute('aria-hidden','true');
    svg.setAttribute('viewBox','0 0 '+pic.naturalWidth+' '+pic.naturalHeight);
    rect.setAttribute('vector-effect','non-scaling-stroke');
    svg.append(rect);a.append(svg);
    paint=()=>{
      svg.style.display=area?'block':'none';
      if(area)['x','y','width','height'].forEach((key,i)=>rect.setAttribute(key,area[i]*(i%2?pic.naturalHeight:pic.naturalWidth)));
    };
    paint();
  }
  async function display(task){
    paint=null;
    const id=++version,s=sources[+pick.value];
    const url=task?archive(s.prompt):original(s);
    const isImage=!task&&s.type==='image';
    prompt.setAttribute('aria-pressed',String(task));answer.setAttribute('aria-pressed',String(!task));
    const size=el('span','muted small');
    meta.replaceChildren(size,asset(url,isImage?'Полный размер':'Исходный текст'));
    if(isImage){
      const a=asset(url,''),pic=img(url,s.name);
      a.replaceChildren(pic);
      pic.onload=()=>{if(id!==version)return;outline(a,pic);size.textContent=pic.naturalWidth+' × '+pic.naturalHeight+' · '+(s.raw||s.name).split('.').pop().toUpperCase()};
      pic.onerror=()=>{size.textContent='Не удалось открыть изображение'};
      viewer.replaceChildren(a);
    }else{
      const pre=el('pre','','Загрузка…');
      viewer.replaceChildren(pre);
      try{
        const res=await fetch(url);
        if(!res.ok)throw Error('HTTP '+res.status);
        const raw=await res.text();
        if(id!==version)return;
        size.textContent=fmt(raw.length)+' зн.';
        pre.textContent=raw;
        if(!task){
          try{
            const data=JSON.parse(raw.trim().replace(/^```(?:json)?\s*|\s*```$/gi,''));
            const readable=Object.entries(data).map(([k,v])=>'"'+k+'": '+JSON.stringify(v)).join(',\n\n');
            const toggle=button('По полям',()=>{
              const split=toggle.textContent==='По полям';
              pre.textContent=split?'{\n'+readable+'\n}':raw;
              toggle.textContent=split?'Как в ответе':'По полям';
              pre.scrollTop=0;
            });
            meta.insertBefore(toggle,meta.lastChild);
          }catch{/* Non-JSON replies remain verbatim. */}
        }
      }catch(e){if(id===version)pre.textContent='Не удалось загрузить текст · '+e.message;}
    }
    viewer.scrollTop=0;
  }
  function change(){
    const s=sources[+pick.value];
    prompt.hidden=!s.prompt;
    answer.textContent=s.type==='image'?'02  Оригинал':'02  Ответ целиком';
    area=null;display(false);choose(s,+pick.value,mark);
  }
  pick.onchange=change;change();
  return left;
}

export function pipeline({title,plan,trace,initial=0}){
  const dialog=el('dialog','flow-dialog');
  dialog.setAttribute('aria-label','От генерации до прогноза');
  const top=el('div','flow-top'),head=el('div');
  head.append(el('div','eyebrow','От генерации до прогноза'),el('h2','',title));
  const close=button('×',()=>dialog.close());
  close.setAttribute('aria-label','Закрыть');
  top.append(head,close);
  const grid=el('div','flow-grid'),right=el('div','flow-right');
  let generation=0;
  const left=sourcePanel(plan,initial,async(s,i,mark)=>{
    const token=++generation;
    right.replaceChildren(caption('03','Как получены веса'),el('p','',plan.rule));
    try{
      const result=await trace(s,i);
      if(token!==generation||!dialog.isConnected)return;
      if(result.note)right.append(el('div','flow-note',result.note));
      right.append(mapsView(result.maps,mark));
      if(plan.packed?.length){
        const links=el('div','flow-packed');
        for(const path of plan.packed){
          const a=asset(archive(path),plan.packed.length===1?'PNG параметров':path.includes('readout')?'PNG выхода':'PNG ядер');
          a.prepend(img(a.href,'Упакованные веса'));links.append(a);
        }
        right.append(links);
      }
      right.append(caption('04',result.output?'Расчёт на выбранном входе':'Сборка слоя'),el('p','',result.method));
      if(result.output){
        const card=el('div','flow-result'),copy=el('div');
        copy.append(el('div','muted small',result.inputName),el('strong','',result.output));
        card.append(result.input,copy);right.append(card);
      }
    }catch(e){right.append(el('p','',e.message));}
  });
  grid.append(left,right);
  dialog.append(top,grid);
  document.body.append(dialog);
  dialog.onclose=()=>{generation++;dialog.remove()};
  dialog.showModal();
}
