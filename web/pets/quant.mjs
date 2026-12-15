// All parameters below are decoded from packed bytes. No CIFAR images enter the decoder.
export const recipes={
  draw:['Нарисованный выход','Две генерации на одинаковых откликах для каждой палитры. Одна карта на генератор.'],
  round:['Округление выхода','Берём прежнюю карту выходного слоя каждого генератора и округляем её коэффициенты.'],
  full:['Округление всей CNN','Упакованы и 72 коэффициента свёртки, и 200 весов выхода. Из-за округления некоторые ядра могут полностью обнулиться.'],
  swap:['Новые ядра','Берём ядра, нарисованные сразу для 1 и 4 бит. Переносим на них низкоразрядный выход из первого опыта.'],
  pair:['Новые ядра и выход','Каждый генератор получил карту откликов своих новых фильтров и по ней нарисовал выходные веса.'],
  fit:['Подбор знаков','Отдельный контроль. Меняем знаки по одному, чтобы приблизить оценки к исходным на 96 синтетических снимках и их отражениях.']
};
const labels={'1':'1 бит','4':'4 бита','8':'8 бит',t:'−1, 0, +1'};
const title={imagegen:'ImageGen',nano:'Nano Banana'};
export const quantName=m=>title[m.provider]+', '+labels[m.kind];
const root='../pets/quant/';
export function quantPlan(m){
  const {provider:p,family:f,kind}=m;
  const src=(role,name)=>({name:name+' · '+title[p],type:'image',
    raw:root+p+'-'+role+(p==='nano'?'.jpg':'.png'),prompt:root+role+'.txt'});
  const old=(who,role,name)=>({name:name+' · '+title[who],type:'image',
    raw:'../pets/fur/'+who+'-'+role+(who==='nano'?'.jpg':'.png'),prompt:'../pets/fur/'+role+'.txt'});
  const sources=[f==='pair'?src('pair','Новый выход'):['swap','draw'].includes(f)?
    src('q'+kind,'Выход'):old(p,'readout','Исходный выход')];
  if(f==='pair'){
    sources.push({name:'Отклики новых ядер',type:'image',raw:root+p+'-input.png',prompt:root+'input.txt'});
  }else{
    sources.push({name:'Отклики на синтетике',type:'image',raw:'../pets/fur/contrast.png',prompt:'../pets/fur/chart.txt'});
  }
  if(f==='swap'||f==='pair')sources.push(src('kern','Ядра 3 × 3'));
  if(f!=='pair'){
    sources.push({name:'Исходные ядра 1–4',type:'image',raw:'features/imagegen-kernels.png',prompt:'features/kernels.txt'},
      old('imagegen','blind','Исходные ядра 5–8'));
  }
  for(const name of ['imagegen','nano'])sources.push(old(name,'photo','Синтетические фото'));
  const how=f==='pair'||f==='swap'?'В новой сетке 12 × 12 верхняя половина кодирует ядра в 1 бит, нижняя в 4 бита. ':
    'Ядра взяты из первого опыта с синтетическими фото. ';
  const rule=recipes[f][1]+' '+how+'Выход содержит 8 карт 5 × 5. Формат «'+labels[kind]+'». '+
    (kind==='t'?'Пять значений упакованы в байт. ':'Коды равномерно распределены от −1 до +1. ')+
    'Смещение обнуляет оценку на среднем синтетическом отклике, занимает ещё 4 байта.';
  return {sources,rule};
}

export function decodeQuant(bytes,m,previous){
  const joint=m.bank!=='common',n=joint?272:200;
  const trits=m.kind==='t',base=trits?3:2**Number(m.kind),per=trits?5:8/Number(m.kind);
  if(!['1','4','8','t'].includes(m.kind)||m.bytes!==Math.ceil(n/per)||bytes.length!==m.bytes+4)
    throw Error('Неверный формат весов');
  const w=[];
  for(let i=0;i<m.bytes;i++){
    let b=bytes[i];
    for(let j=0;j<per&&w.length<n;j++){
      w.push((b%base)*(2/(base-1))-1);b=Math.floor(b/base);
    }
    if(b)throw Error('Лишние разряды в весах');
  }
  const bank=[];
  if(joint){
    for(let i=0;i<8;i++)for(const c of [.299,.587,.114])for(let j=0;j<9;j++)bank.push(w[9*i+j]*c);
    bank.push(...Array(8).fill(0));
  }else bank.push(...previous.slice(0,224));
  const bias=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength).getFloat32(m.bytes,true);
  return bank.concat(w.slice(-200),bias);
}
