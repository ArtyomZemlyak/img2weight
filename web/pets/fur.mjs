// The site reads the original, unmodified rasters from the same directory as the weights.
const base='../pets/fur/';
const title={imagegen:'ImageGen',nano:'Nano Banana'};
const img=(who,role,name)=>({
  name:name+' · '+title[who],type:'image',
  raw:(role==='kernels'?'features/':base)+who+'-'+role+(who==='nano'?'.jpg':'.png'),
  prompt:(role==='kernels'?'features/':base)+role+'.txt'
});
import {quantPlan} from './quant.mjs';
export const quantModels={};
export const groups={
  quant:['1 / 4 / 8 бит','Сравнение разрядности весов на тех же 2 000 изображениях CIFAR-10.'],
  syn:['Синтетика','96 сгенерированных фотографий и их отражения. Выходные веса получены из карт откликов.'],
  direct:['Напрямую','Линейные веса из RGB-карт, прототипы и CNN с нулевым смещением выхода.'],
  phase:['Фазы и биты','Проверяем, сколько информации сохраняют знак, амплитуда и фаза.'],
  transfer:['Перенос ядер','Меняем ядра ImageGen на Nano Banana. Последняя сеть использует статистику 8 000 фото без меток.'],
  real:['С метками','8 000 размеченных фото CIFAR-10 train. Регрессия обучена на откликах и служит контролем.'],
  old:['Astra и Antigravity','Исходный опыт. Каждый агент выдал обе сети за один запрос.']
};

export function group(id){
  if(id.startsWith('q'))return 'quant';
  if(/^(mean|astra|antigravity)-/.test(id))return 'old';
  if(id.startsWith('real'))return 'real';
  if(/^(bank|white)/.test(id))return 'transfer';
  if(id.endsWith('linear')||id.includes('raw-'))return 'direct';
  return /phase|sound|bits|sign|inverted/.test(id)?'phase':'syn';
}

export function furPlan(id){
  if(quantModels[id])return quantPlan(quantModels[id]);
  const sources=[],roles=[];
  const both=['imagegen','nano'];
  const photos=()=>sources.push(...both.map(p=>img(p,'photo','Синтетические фото')));
  const plan=()=>({sources,rule:roles.join(' ')});
  if(id.endsWith('linear')){
    if(id==='proto-linear'){
      photos();
      roles.push('Усредняем RGB по блокам 4 × 4. Веса равны разности средних прототипов собак и кошек. Порог проходит между прототипами.');
    }else{
      for(const p of both)if(id.startsWith(p)||id.startsWith('blend'))sources.push(img(p,'blind','Линейные веса'));
      roles.push('Сетка 16 × 16. Верхние два квадрата и нижний левый задают W для R, G и B. Читаем красный минус синий, b = 0.');
      if(sources.length===2)roles.push('Складываем карты после нормировки по L2.');
    }
    return plan();
  }
  const real=id.startsWith('real'),alt=id.startsWith('bank'),p=alt?'nano':'imagegen';
  const generated=!/source|ridge/.test(id);
  const role=real?'train':'readout';
  if(generated)for(const who of both){
    if(id.includes(who)||/mix|blend|inverted/.test(id))sources.push(img(who,role,'Веса выхода'));
  }
  if(!alt||generated)sources.push({name:real?'Отклики на CIFAR-10 train':'Отклики на синтетике',type:'image',
    raw:base+(real?'train':'contrast')+'.png',prompt:base+'chart.txt'});
  if(!real)photos();
  function kernels(who){
    sources.push(img(who,'kernels','Ядра 1–4'),img(who,'blind','Ядра 5–8'));
  }
  kernels(p);
  if(alt&&generated)kernels('imagegen');
  roles.push('Берём четыре ядра 3 × 3 из опыта MNIST и ещё четыре из центра правой нижней плитки 8 × 8. Убираем среднее, нормируем по L2 и применяем к яркости RGB.');
  if(alt&&generated)roles.push('На вход генератору поданы отклики ImageGen. Готовый выход перенесён на ядра Nano Banana.');
  roles.push(real?'Отклики получены на 8 000 размеченных фото train.':'Для карт использованы 96 синтетических фото и их отражения.');
  if(!generated)roles.push(id.includes('ridge')?'Выход обучен гребневой регрессией на метках, λ = 0,01 от средней дисперсии.':'Веса равны разности средних откликов на собак и кошек.');
  else if(/phase|bits|sound/.test(id)){
    roles.push('Читаем нижние восемь плиток 5 × 5. Выполняем обратное преобразование Фурье.');
    if(id.includes('bits'))roles.push('На канал оставляем четыре угла по два бита и зеркальные частоты, всего 8 байт.');
    else if(id.includes('sound'))roles.push('Амплитуда равна B², фаза берётся из исходных откликов.');
    else roles.push('Угол равен atan2(G − 0,5, R − 0,5), амплитуда единичная.');
  }else{
    roles.push('Считываем красный минус синий из верхних восьми плиток 5 × 5.');
    if(id.includes('top50'))roles.push('Сохраняем 50 наибольших по модулю весов.');
    if(id.includes('sign'))roles.push('Берём только знак каждого веса.');
    if(/blend|mix|inverted/.test(id))roles.push('Усредняем нормированные карты двух генераторов.');
    if(id.includes('mix'))roles.push('Складываем это среднее и исходную разность откликов после нормировки обоих по L2.');
    if(id.includes('inverted'))roles.push('Меняем все знаки на противоположные.');
    if(id.startsWith('white'))roles.push('Корректируем веса обратной регуляризованной ковариацией откликов на 8 000 фото train без меток.');
  }
  roles.push(/raw|bits/.test(id)?'Смещение нулевое.':'Смещение обнуляет оценку на среднем отклике выборки для расчёта весов.');
  return plan();
}

export function decodePhase(bytes,original){
  if(bytes.length!==8||original.length!==425)throw Error('Размер фазового кода');
  const w=original.slice(0,224);
  const freq=[[0,1],[1,-1],[1,0],[1,1]];
  for(const byte of bytes)for(let y=0;y<5;y++)for(let x=0;x<5;x++){
    let sum=0;
    for(const [j,[v,h]] of freq.entries()){
      const angle=(byte>>(j*2)&3)*Math.PI/2;
      sum+=2*Math.cos(angle+2*Math.PI*(v*y+h*x)/5)/25;
    }
    w.push(sum);
  }
  return w.concat(0);
}
