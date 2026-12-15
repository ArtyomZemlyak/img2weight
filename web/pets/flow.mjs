import {group,furPlan} from './fur.mjs';
import {pipeline,map,ribbon} from '../pipeline.mjs';
import {modelName,label} from './net.mjs';

export function petMaps(net,p,rgb,flip){
  net.load(p);
  const a=net.predict(rgb);
  const features=net.features.slice(), terms=net.terms.slice();
  const b=flip?net.predict(rgb,true):a;
  if(flip)for(let i=0;i<features.length;i++){
    features[i]=(features[i]+net.features[i])/2;
    terms[i]=(terms[i]+net.terms[i])/2;
  }
  const cnn=net.cnn,n=cnn?5:8,len=n*n;
  const colors=['R','G','B'],maps=[];
  for(let i=0;i<(cnn?8:3);i++){
    const name=cnn?'Фильтр '+(i+1):colors[i];
    if(cnn)for(let c=0;c<3;c++){
      const start=i*27+c*9;
      maps.push(map(name+' · ядро '+colors[c],p.slice(start,start+9),3,p[216+i]));
    }
    const start=(cnn?224:0)+len*i;
    maps.push(map(name+' · веса '+(cnn?'V':'W'),p.slice(start,start+len),n,p.at(-1)),
      map(name+(cnn?' · после пулинга':' · вход'),features.slice(i*len,(i+1)*len),n),
      map(name+' · вклад',terms.slice(i*len,(i+1)*len),n));
  }
  return {maps,score:(a+b)/2};
}

export function petRibbon(host,selected,open){
  const kind=selected.split('-')[1],cnn=kind==='cnn';
  const ids=selected.startsWith('mean-')?['astra-'+kind,'antigravity-'+kind]:[selected];
  const sources=ids.map(id=>({name:modelName(id),type:'text',raw:'../pets/'+id.split('-')[0]+'.txt',prompt:'../pets/prompt.txt'}));
  const rule=cnn?'Из K берём восемь RGB-ядер 3 × 3, из a — восемь смещений. V содержит восемь карт по 5 × 5. d — смещение выхода. Всего 425 чисел.':
    'Из W берём три цветовых канала по 8 × 8, из b — смещение. Всего 193 числа. Каждый канал записан по строкам.';
  const plan=group(selected)!=='old'?furPlan(selected):{sources,rule:rule+' Оба набора выданы одним ответом для каждой системы.'};
  ribbon(host,selected,plan,()=>{
    const {net,weights,rgb,flip,input,inputName,part}=open();
    const results=ids.map(id=>petMaps(net,weights[id],rgb,flip));
    const total=results.reduce((s,r)=>s+r.score,0)/ids.length;
    const method='RGB / 255 − 0,5 → '+(cnn?'свёртка → ReLU → среднее по блокам 6 × 6 → V·z + d.':'среднее по блокам 4 × 4 → W·x + b.')+
      (flip?' Берём среднее оригинала и отражения.':'')+
      (ids.length>1?' Среднее двух сетей ('+results.map(r=>r.score.toFixed(5)).join(' + ')+') / 2.':'')+' Оценка выше нуля означает собаку.';
    pipeline({title:modelName(selected),plan,initial:Math.max(0,ids.indexOf(part)),trace:(_,i)=>({
      method,input,inputName,output:label(total>0)+' · '+total.toFixed(5),maps:results[ids.length===1?0:i].maps
    })});
  });
}
