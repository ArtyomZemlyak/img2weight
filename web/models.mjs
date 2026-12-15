import {unpack,get} from './engine.mjs';
import {decodePhase} from './phase.mjs';

export const grouped = (list,key)=>[...new Set(list.map(m=>m[key]))];
export const length1 = m=>m.kind===4 ? 9 : m.n*m.n-(m.kind<4 && !(m.kind===0 && m.n===28 && m.rows===10) ? 1:0);
export const head = m=>m.rows*(length1(m)+1);
export const hidden = m=>m.kind===4 ? 4*(28/m.pool)**2:m.rows;
export const hasHead = m=>[3,4,8].includes(m.kind);
export const fmt=n=>(n||0).toLocaleString('ru-RU',{maximumFractionDigits:4});
export const percent=n=>n==null?'—':(n/100).toFixed(2).replace('.',',')+'%';
export function structure(m){
  if(m.kind===4) return 'Conv 3×3 × 4 → ReLU → AvgPool '+m.pool+' → '+hidden(m)+' → 10';
  if(m.kind>=5 && m.kind<=9) return 'Conv 28×28 × '+m.rows+' → MaxPool → '+({5:'Maxout',6:'Maxout → среднее',7:'среднее',8:'Linear',9:'Maxout'}[m.kind]);
  const l=length1(m);
  return l+' → '+m.rows+({1:' → расстояние',2:' → косинус',3:' → ReLU → 10'}[m.kind] || (m.rows>10?' → Maxout':''));
}
export async function weights(m){
  if(m.values) return m.values;
  if(m.odd?.codec){
    const [blob,kernels]=await Promise.all([m.id,'odd-kernels'].map(key=>get('data/'+key+'.bin').then(r=>r.arrayBuffer())));
    return decodePhase(new Uint8Array(blob),m.odd.codec,new Float32Array(kernels));
  }
  return new Float32Array(await unpack('data/'+m.id+'.gz'));
}
function valid(ok,where){
  if(!ok) throw Error('Проверьте формат и размеры массива '+where);
}
function list(a,n,k){
  valid(Array.isArray(a) && a.length===n,k);
  return a;
}
function numbers(a,n,k){
  valid(list(a,n,k).every(Number.isFinite),k);
  return a;
}
function patch(p,n,k){
  valid(Array.isArray(p) && p.length>=3,k);
  const [y,x,...rows]=p;
  valid(Number.isInteger(y)&&Number.isInteger(x)&&y>=0&&x>=0&&y+rows.length<=n,k);
  const a=Array(n*n).fill(0);
  rows.forEach((s,j)=>{
    valid(typeof s==='string' && /^[0-9]+$/.test(s) && x+s.length<=n,k);
    for(let i=0;i<s.length;i++) a[(j+y)*n+x+i]=Number(s[i])-5;
  });
  return a;
}
export function imported(title,spec,data){
  const values=Float32Array.from(data);
  valid(values.every(x=>Number.isFinite(x) && Math.abs(x)<=1000000),'Float32');
  return {...spec,id:crypto.randomUUID(),title,group:'Свои модели',source:'Локально',length:values.length,correct:null,values};
}
export function parseJSON(raw){
  const r=JSON.parse(raw);
  if(r.format==='mnist-weight-lab/1'){
    const {kind,n,rows,pool,center,views}=r;
    valid([kind,n,rows,pool,views].every(x=>Number.isInteger(x)&&x>=0&&x<=6000)&&Number.isFinite(center)&&Math.abs(center)<100,'модели');
    return [imported(String(r.title||'Моя сеть').slice(0,65),{kind,n,rows,pool,center,views},numbers(r.weights,r.weights.length,'weights'))];
  }
  const w=list(r.W,10,'W').flatMap(p=>patch(p,28,'W'));
  const k=list(r.K,4,'K').map(row=>numbers(row,10,'K'));
  const v=list(r.V,10,'V').flatMap(g=>list(g,4,'V').flatMap(p=>patch(p,7,'V')));
  return [
    imported('Линейная · JSON',{kind:0,n:28,rows:10,pool:0,center:0,views:1},w.concat(numbers(r.b,10,'b'))),
    imported('CNN · JSON',{kind:4,n:3,rows:4,pool:4,center:0,views:1},
      k.flatMap(row=>row.slice(0,9)).concat(k.map(row=>row[9]),v,numbers(r.d,10,'d')))
  ];
}
export function exportJSON(m,values){
  const {kind,n,rows,pool,center,views,title}=m;
  return JSON.stringify({format:'mnist-weight-lab/1',title,kind,n,rows,pool,center,views,weights:Array.from(values)});
}
export function roundEven(n){
  const a=Math.floor(n);
  return (n-a===.5 && a%2===0 ? a:Math.round(n)) || 0;
}
export function average(bank,ids,trim){
  valid(ids.length>0,'генераций');
  const w=new Float32Array(7850);
  const cut=trim?Math.floor(ids.length*4/8):0;
  for(let i=0;i<7850;i++){
    const a=[];
    for(const k of ids) for(let j=0;j<4;j++) a.push(bank[(4*k+j)*7850+i]);
    if(cut) a.sort((a,b)=>a-b);
    const group=cut?a.slice(cut,-cut):a;
    const c=Math.floor(i/785),idx=i%785;
    w[idx?c*784+idx-1:7840+c]=roundEven(group.reduce((s,v)=>s+v,0)/group.length)/255;
  }
  return imported((trim?'Усечённое среднее':'Среднее')+' · '+ids.length+' карт',
    {kind:0,n:28,rows:10,pool:0,center:.35,views:1,bankIds:[...ids],trim},w);
}
