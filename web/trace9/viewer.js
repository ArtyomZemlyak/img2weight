const $=id=>document.getElementById(id);
const fmt=x=>x.toFixed(3).replace('.',',');
const sum=a=>a.flat().reduce((s,x)=>s+x,0);
const upper=a=>(100*sum(a.slice(0,14))/sum(a)).toFixed(1).replace('.',',')+'%';
const tableRow=cells=>'<tr>'+cells.map(t=>'<td>'+t+'</td>').join('')+'</tr>';
let m,channel=3;
function plot(label,data,signed=false){
  const fig=document.createElement('figure'),c=document.createElement('canvas'),cap=document.createElement('figcaption');
  c.width=c.height=data.length;
  const g=c.getContext('2d'),max=Math.max(...data.flat().map(Math.abs),1e-10);
  data.forEach((row,y)=>row.forEach((v,x)=>{
    const l=Math.round(255*Math.abs(v)/max);
    g.fillStyle=!signed?'rgb('+[l,l,l]+')':v<0?'rgb('+[0,0,l]+')':'rgb('+[l,0,0]+')';
    g.fillRect(x,y,1,1);
  }));
  cap.textContent=label;c.setAttribute('aria-label',label);
  fig.append(c,cap);$('plots').append(fig);
}
function show(i){
  channel=i;
  [...$('channels').children].forEach((b,j)=>b.setAttribute('aria-pressed',String(j===i)));
  $('plots').replaceChildren();
  const actual=m.actual[i],pred=m.pred[i];
  const pooled=m.weights[i].map((r,y)=>r.map((_,x)=>sum(actual.slice(y*4,4*y+4).map(t=>t.slice(4*x,4*x+4)))/16));
  plot('1. Вход',run.ref);
  plot('2. Важная деталь по мнению модели',m.masks[i]);
  plot('3. Нарисованное ядро',m.kernels[i],true);
  plot('4. Модель ожидает',pred);
  plot('5. Реальная свёртка + ReLU',actual);
  plot('6. Среднее по блокам 4 × 4',pooled);
  plot('7. Нарисованные веса выхода',m.weights[i],true);
  plot('8. Вклад в оценку',m.contrib[i],true);
  $('kernel').innerHTML=m.kernels[i].map(r=>tableRow(r.map(fmt))).join('');
  $('note').textContent='Канал '+(i+1)+'　 /　 корреляция '+fmt(m.corr[i][i])+'　 /　 вклад '+fmt(sum(m.contrib[i]))+'　 /　 итог четырёх каналов '+fmt(m.contrib.map(sum).reduce((a,b)=>a+b,0));
  $('tail').textContent='Доля отклика в верхней половине изображения по рисунку модели составляет '+upper(pred)+', по расчёту — '+upper(actual)+'.';
  $('match').innerHTML=tableRow(['Канал','Ядро 1','Ядро 2','Ядро 3','Ядро 4','Копирование'])+
    m.corr.map((r,j)=>tableRow(['<button>'+ (j+1)+'</button>',...r.map((x,t)=>t===j?'<strong>'+fmt(x)+'</strong>':fmt(x)),fmt(m.copy[j])])).join('');
  [...$('match').querySelectorAll('button')].forEach((b,j)=>{
    if(i===j)b.closest('tr').className='active';
    b.onclick=()=>show(j);
  });
  $('mean').textContent='Средняя корреляция с собственным ядром '+fmt(m.mean)+', с переставленными ядрами '+fmt(m.shuffled)+', с копией входа '+fmt(m.copy.reduce((a,b)=>a+b)/4)+'.';
}
let mode='math',provider='Nano Banana';
const sets={trace:run.models,...run.forms};
const modes=Object.keys(sets);
function select(name,variant=mode){
  mode=variant;provider=name;m=sets[mode][name];
  for(const id of ['ig','nb'])$(id).setAttribute('aria-pressed',String($(id).textContent===name));
  for(const id of modes)$(id).setAttribute('aria-pressed',String(id===mode));
  $('raw').href=$('sheetLink').href=$('sheet').src=m.file;
  $('sheet').className=mode==='trace'?'square':'';
  $('sheet').alt=name+' · '+$(mode).textContent;
  $('task').href=mode+'.txt';
  $('about').textContent=mode==='trace'?'Первая серия. Генератор получил входную девятку и текстовое описание сетки.':
    'Та же девятка в бланке. Слева маски, ядра, прогноз откликов и веса выхода. '+(mode==='math'?'Справа расчёты модели и итоговая формула.':'Правая часть оставлена пустой для сравнения.');
  $('check').hidden=!m.checks;
  if(m.checks){
    const c=m.checks;
    $('count').textContent='Совпало весов в матрицах и на рисунке — '+c.matches+' из 36. Верных вычислений — '+c.count+' из 8.';
    $('probes').innerHTML=tableRow(['Ядро','A · ответ → проверка','B · ответ → проверка'])+
      c.answers.map((r,j)=>tableRow(['K'+(j+1),...r.map((v,t)=>{
        const exact=c.expected[j][t],ok=v===exact;
        return '<span class="'+(ok?'ok':'miss')+'">'+v+' → '+exact+(ok?' ✓':' ×')+'</span>';
      })])).join('');
  }
  $('scores').innerHTML=tableRow(['Режим','Модель','Корреляция','ROC AUC','Девяток в топ-100'])+
    modes.map(key=>Object.entries(sets[key]).map(([n,s])=>
      tableRow(['<button>'+$(key).textContent+'</button>',n,fmt(s.mean),fmt(s.auc),s.hits])).join('')).join('')+
    tableRow(['Контроль','Скалярное произведение','—',fmt(run.base.auc),run.base.hits]);
  [...$('scores').querySelectorAll('button')].forEach((b,j)=>{
    const row=b.closest('tr'),key=modes[Math.floor(j/2)],n=Object.keys(sets[key])[j%2];
    row.onclick=()=>select(n,key);
    if(key===mode&&n===provider)row.className='active';
  });
  $('registered').textContent=m.fixed?'В таблице границы строк определены по тёмной рамке бланка. При чтении строго по исходным координатам у выбранного варианта ROC AUC '+fmt(m.fixed.auc)+', девяток в первой сотне — '+m.fixed.hits+'.':'В опыте без бланка изображение делится на равные четверти по обеим осям.';
  show(channel);
}
for(const id of modes)$(id).onclick=()=>select(provider,id);
for(const id of ['ig','nb'])$(id).onclick=()=>select($(id).textContent);
for(let i=0;i<4;i++){
  const b=document.createElement('button');b.textContent=i+1;b.onclick=()=>show(i);$('channels').append(b);
}
select('Nano Banana');
