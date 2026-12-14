import {$,el,button,pixels} from './view.mjs';
import {fmt} from './models.mjs';
import {sample} from './engine.mjs';

export function testPanel(nets,images,labels,choose){
  let tasks=[],worker,completed=[];
  const dialog=$('report'),progress=$('progress'),reports=$('reports');
  function open(count){
    tasks=nets.slice(0,count);
    completed=[];
    $('tested').textContent=tasks.map(n=>n.spec.title+' · '+n.spec.source).join(' / ');
    $('tested').hidden=false;$('limits').hidden=false;
    reports.replaceChildren();progress.replaceChildren();
    dialog.showModal();
  }
  $('test').onclick=()=>open(1);
  $('compareTest').onclick=()=>open(2);
  dialog.onclose=()=>{worker?.terminate();worker=null};
  function showExamples(box,ids,caption){
    box.replaceChildren(el('p','muted',caption+' · '+fmt(ids.length)));
    const group=el('div','errors');box.append(group);
    for(const i of ids.slice(0,12)){
      const b=button('',()=>{dialog.close();location.hash='lab';choose(i)},'thumb');
      const c=el('canvas');pixels(c,sample(images,i),28,1,true);
      b.append(c,el('span','','№ '+(i+1)));box.title='Открыть пример';group.append(b);
    }
  }
  function show(data,net){
    const {correct,done,matrix,predictions}=data;
    const title=net.spec.title+' · '+net.spec.source;
    const card=el('div'),grid=el('div','matrix'),details=el('div');
    card.append(el('h3','',title),el('p','',fmt(correct)+' из '+fmt(done)+'  ·  '+(100*correct/done).toFixed(2).replace('.',',')+'%'),
      el('div','small','Строки — метки, столбцы — ответы. Выберите ячейку, чтобы увидеть примеры.'),grid,details);
    const index=Array.from(predictions.keys());
    for(let i=-1;i<10;i++)for(let j=-1;j<10;j++){
      if(i<0||j<0){grid.append(el('span','',Math.max(i,j)<0?'':Math.max(i,j)));continue;}
      const n=matrix[10*i+j],total=matrix.slice(i*10,i*10+10).reduce((a,b)=>a+b,0);
      const b=button(n,()=>showExamples(details,index.filter(k=>labels[k]===i&&predictions[k]===j),'Метка '+i+' → ответ '+j));
      b.disabled=!n;b.title='Метка '+i+', ответ '+j;
      b.setAttribute('aria-label',b.title+' · '+n);
      const opacity=total?Math.sqrt(n/total):0;
      b.style.backgroundColor='rgba('+(i===j?'86,65,215':'218,64,52')+','+opacity+')';
      if(opacity>.62)b.style.color='white';
      grid.append(b);
    }
    const wrong=index.filter(k=>labels[k]!==predictions[k]);
    if(wrong.length)showExamples(details,wrong,'Ошибки');
    reports.append(card);
    completed.push(predictions);
    if(completed.length===2){
      const ids=index.filter(i=>completed[0][i]!==completed[1][i]);
      const diff=el('article');
      showExamples(diff,ids,'Разные ответы');
      $('differences').replaceChildren(diff);$('differences').hidden=false;
      reports.prepend(el('h3','','Разных ответов — '+fmt(ids.length)+' из '+fmt(done)));
    }
  }
  function run(){
    const net=tasks[completed.length];
    if(!net){progress.replaceChildren();return;}
    const meter=el('progress'),status=el('p');
    const limit=+$('limit').value;
    meter.max=limit;meter.value=0;
    status.textContent='Подготовка…';progress.replaceChildren(status,meter,button('Остановить',()=>dialog.close()));
    worker=new Worker(new URL('./test-worker.mjs',import.meta.url),{type:'module'});
    worker.onmessage=({data})=>{
      if(data.error){progress.textContent=data.error;worker.terminate();return}
      status.textContent=net.spec.title+' · '+fmt(data.done)+' из '+fmt(limit);
      meter.value=data.done;
      if(data.matrix){worker.terminate();worker=null;show(data,net);run();}
    };
    worker.onerror=e=>{progress.textContent='Ошибка расчёта. '+e.message;worker?.terminate()};
    const {values,...spec}=net.spec;
    worker.postMessage({spec,weights:net.weights.slice(),images,labels,limit});
  }
  $('start').onclick=()=>{$('limits').hidden=true;$('tested').hidden=true;run()};
}
