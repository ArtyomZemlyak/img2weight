'use strict';
const byId=id=>document.getElementById(id);
const fmt=(x,n=2)=>x.toFixed(n).replace('.',',');
const names={
  wide:'14 почерков · без поправок',balanced:'14 почерков · множители Nano',normalized:'14 почерков · L2',
  views:'Множители Nano · 9 входов',lean:'Наклон A · L2',back:'Наклон Б · L2',
  slants:'Три выхода · L2',slantViews:'Три выхода · L2 · 9 входов',
  control:'Контроль · L2',controlViews:'Контроль · L2 · 9 входов',controlSlants:'Контроль · 3 выхода · L2',
  controlSlantViews:'Контроль · 3 выхода · L2 · 9 входов',
  raw:'2 почерка · без поправок',gain:'2 почерка · множители Nano',unit:'2 почерка · L2',source:'Контроль · 2 почерка · L2'
};
const select=byId('variant'),channel=byId('channel'),W=chain.weights;
let digit=9;
function plot(parent,caption,a,n,signed=false){
  const fig=document.createElement('figure'),canvas=document.createElement('canvas');
  canvas.width=n;
  canvas.height=a.length/n;
  const ctx=canvas.getContext('2d'),max=Math.max(.00001,...a.map(Math.abs));
  a.forEach((v,i)=>{
    const t=Math.round(255*Math.abs(v)/max);
    ctx.fillStyle=signed?(v<0?'rgb(0,0,'+t+')':'rgb('+t+',0,0)'):'rgb('+t+','+t+','+t+')';
    ctx.fillRect(i%n,Math.floor(i/n),1,1);
  });
  const label=document.createElement('figcaption');
  label.textContent=caption;
  fig.append(canvas,label);
  byId(parent).append(fig);
}
function predict(key,count,x){
  const a=W.nets[key];
  const weights=W.k.flat(2).concat([0,0,0,0],a.flatMap(row=>row.slice(0,196)),a.map(row=>row[196]));
  const net=new Network(layerModule,{kind:4,n:3,rows:4,pool:4,center:0,views:count},weights);
  return {key,net,scores:net.predict(x,true)};
}
function render(){
  const id=select.value,r=chain.multi[id],c=channel.selectedIndex;
  document.querySelectorAll('#results tr').forEach(t=>t.classList.toggle('active',t.dataset.key===id));
  [...byId('digits').children].forEach((el,i)=>el.setAttribute('aria-pressed',i===digit));
  byId('info').textContent=fmt(r.correct/100)+'% на MNIST · '+r.keys.length+' × '+r.views+' вариантов оценки для каждого класса';
  const x=chain.examples[digit].flat();
  const candidates=r.keys.map(key=>predict(key,r.views,x));
  const scores=Array.from({length:10},(_,i)=>Math.max(...candidates.map(m=>m.scores[i])));
  const d=argmax(scores);
  const {key,net}=candidates.find(m=>m.scores[d]===scores[d]);
  byId('answer').textContent='Метка '+digit+' → ответ '+d+' · '+(d===digit?'верно':'ошибка')+' · '+(names[key]||controls[key]).replace(' · L2','').replace('14 почерков','общая карта')+
      (r.views>1?' · вход № '+(1+net.which[d]):'');
  byId('trace').replaceChildren();
  plot('trace','Образец MNIST',x,28);
  if(r.views>1)plot('trace','Вход победителя',net.input,28);
  plot('trace','Ядро '+(c+1)+' · 3 × 3',W.k[c].flat(),3,true);
  plot('trace','После ReLU',net.maps.slice(784*c,784*(c+1)),28);
  plot('trace','Средние · 7 × 7',net.h.slice(49*c,49*(c+1)),7);
  const row=W.nets[key][d];
  plot('trace','Веса для '+d+' · b = '+fmt(row[196],3),row.slice(49*c,49*(c+1)),7,true);
  byId('logits').innerHTML=scores.map((v,i)=>'<div class="'+(i===d?'best':'')+'"><b>'+i+'</b>'+fmt(v)+'</div>').join('');
}
const controls={prototypeLean:'Контроль A',prototypeBack:'Контроль Б'};
for(const [id,title] of Object.entries(names)){
  const r=chain.multi[id];
  select.add(new Option(title,id));
  const tr=byId('results').insertRow();
  tr.dataset.key=id;
  const button=document.createElement('button');
  button.textContent=title;
  button.onclick=()=>{select.value=id;render();select.focus()};
  tr.insertCell().append(button);
  for(const s of [fmt(r.correct/100)+'%',r.tp,fmt(r.margin.auc,3),r.margin.hits])tr.insertCell().textContent=s;
}
for(let i=0;i<4;i++)channel.add(new Option('Канал '+(i+1),i));
for(let i=0;i<10;i++){
  const el=document.createElement('button');
  el.textContent=i;
  el.onclick=()=>{digit=i;render()};
  byId('digits').append(el);
}
select.value='slantViews';
channel.onchange=select.onchange=render;
render();
const sheet=chain.worksheet;
for(let i=0;i<4;i++){
  const pair=sheet.pred[i].map((row,j)=>row.concat([0],sheet.actual[i][j]));
  plot('compare','Канал '+(i+1)+' · r = '+fmt(sheet.correlation[i],3),pair.flat(),57);
}
const {before,revised,direct}=chain.binary;
byId('nine').textContent='Слева — прогноз Nano, справа — вычисленная карта. ROC AUC отдельного детектора девятки снизилась с '+fmt(before.auc,3)+' до '+fmt(revised.auc,3)+'. После перерисовки выхода по откликам на 1 800 синтетических примерах она достигла '+fmt(direct.auc,3)+'.';
const gallery=[
 ['form.png','Бланк и девятка из train'],['nano-math.jpg','Первое заполнение','math'],
 ['feedback.png','Прогноз и настоящая свёртка'],['nano-revise.jpg','Исправленные фильтры','revise'],
 ['sources/nano-normal.jpg','Карта нормалей · 2 почерка'],
 ['difference.png','Отклик на 9 минус остальные'],['nano-nine.jpg','Выход для девятки','nine'],
 ['responses.png','Отклики на 1 800 примерах'],['nano-ten.jpg','Выход для десяти классов','ten'],
 ['nano-scale.jpg','Множители классов','scale'],
 ['sources/nano-styles-source.jpg','Ещё 4 почерка'],['sources/nano-repeat-source.jpg','Ещё 4 почерка'],
 ['sources/nano-wn-source.jpg','Последние 4 почерка'],['expanded.png','Отклики на 12 600 примерах'],
 ['nano-wide.jpg','Общий выход','wide'],['nano-balance.jpg','Новые множители','balance'],
 ['lean.png','Наклон A · 4 200 примеров'],['nano-lean.jpg','Выход A','lean'],
 ['back.png','Наклон Б · 4 200 примеров'],['nano-back.jpg','Выход Б','back']
];
for(const [file,title,prompt] of gallery){
  const fig=document.createElement('figure');
  fig.innerHTML='<a href="'+file+'"><img loading="lazy" src="'+file+'" alt="'+title+'"></a><figcaption>'+title+
      (prompt?' · <a href="'+prompt+'.txt">Запрос</a>':'')+'</figcaption>';
  byId('gallery').append(fig);
}
