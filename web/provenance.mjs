import {nativeRule} from './native.mjs';
// Paths in archive are relative to mnist-weights. Only these files are staged.
const text=(name,raw,prompt)=>({name,raw,prompt,type:'text'});
const image=(name,raw,prompt)=>({name,raw,prompt,type:'image'});
const ext=p=>p==='imagegen'?'.png':'.jpg';
const provider=p=>p==='imagegen'?'ImageGen':'Nano Banana';
const six=[0,1,2,8,9,10];
const all=Array.from({length:16},(_,i)=>i);
const atlas='В каждом блоке 28 × 28 первая ячейка разделена между b и первым весом. Усредняем R − B по площади, округляем и делим на 255.';
const digitCode='В строках W и V вес равен цифре минус 5. Например, 2 даёт −3, 5 даёт 0. Вне записанных участков стоят нули. Ядра и смещения записаны напрямую.';

export function bankSource(i){
  const n=i%8+1, p=i<8?'imagegen':'nano',name=provider(p)+' №'+n;
  const pass=['center','repeat','styles'][n-1];
  const dir=n===1?'layers/':'series/';
  const src=n<=3?image(name,dir+p+'-'+pass+'-source'+ext(p),dir+pass+'.txt'):
    image(name,'average/'+p+n+ext(p),'average/p'+n+'.txt');
  return {...src,bank:i};
}

export function provenance(m){
  if(m.original)return m.original;
  const {id,ref,source}=m;
  if(m.odd){
    const {provider:p,mode:f,codec}=m.odd, sources=[];
    const labels={phase:'Фаза и амплитуда',sound:'Спектрограмма',rivals:'Конкуренция',chroma:'Карта RGB',lens:'Маска 7×7'};
    const add=(what,who=p)=>{
      if(who!=='source')sources.push(image(provider(who)+' · '+labels[what],'odd/'+who+'-'+what+ext(who),'odd/'+what+'.txt'));
      if(what!=='lens')sources.push(image('Вход · '+labels[what],'odd/'+what+'.png','odd/chart.txt'));
    };
    if(['rivals','chroma','sound'].includes(f))add(f);
    else if(f==='mute')add('sound');
    else if(!['negative','stencil'].includes(f))add('phase');
    if(f==='echo'||f==='control')add('rivals',f==='echo'?'imagegen':'source');
    if(f==='lens')add('lens');
    if(['negative','stencil','rivals','echo','control'].includes(f)){
      sources.push(image('Nano Banana · базовые веса','drawn/nano-soft.jpg','drawn/soft.txt'),
                   image('Nano Banana · усиление','drawn/nano-gain.jpg','drawn/gain.txt'));
    }
    sources.push({...image('ImageGen · ядра 3×3','features/imagegen-kernels.png','features/kernels.txt'),role:'kernels'});
    const echo='Фаза задаёт выходные веса с затуханием (1 + r²)⁻². Затем вычитаем 35% взвешенного голоса конкурентов и нормируем строки.';
    const rule=codec?('В '+codec.size+' байтах хранятся фазы по '+codec.bits+' бит. Из них восстанавливаем 40 карт 7×7 обратным преобразованием Фурье. Ядра занимают ещё 144 байта. Смещения нулевые.'):({
      echo,control:'Берём исходные карты до перерисовки. '+echo,
      fade:'Берём только фазу из R и G. Амплитуда (1 + r²)⁻² общая для всех 40 карт. Восстанавливаем веса обратным преобразованием Фурье.',
      flat:'Амплитуда равна единице на всех частотах. R и G задают фазу. Обратное преобразование Фурье даёт веса.',
      phase:'R и G задают фазу, B² задаёт амплитуду. После обратного преобразования Фурье нормируем строки.',
      scramble:'Сдвигаем фазу по двум осям на две ячейки перед обратным преобразованием с фиксированным затуханием.',
      lens:'Фаза из цветной картинки, амплитуда из общей маски 7×7. Обратное преобразование Фурье даёт веса.',
      sound:'Красный в квадрате задаёт амплитуду. Сохраняем исходную фазу и выполняем обратное преобразование по вертикали. Нормируем строки.',
      mute:'Амплитуда из спектрограммы, фаза обнулена. Восстанавливаем карту по вертикали и нормируем строки.',
      chroma:'R и G задают разности противоположных направлений. B задаёт их общую силу. После восстановления четырёх каналов нормируем строки.',
      rivals:'Из оценки класса вычитаем половину среднего взвешенного голоса его конкурентов. Связи задаёт симметризованная красная карта без диагонали.',
      stencil:'Для каждого класса оставляем 49 сильнейших связей с весом 1. Остальные веса и все смещения обнуляем.',
      negative:'Для каждого класса обнуляем 49 сильнейших связей. Остальные веса равны 1, смещения нулевые.'
    })[f];
    return {sources,rule};
  }
  if(m.drawn){
    const {mode,provider:p,unit,gains}=m.drawn;
    const pass=(who,step,label,role)=>({...image(provider(who)+' · '+label,
      'drawn/'+who+'-'+step+ext(who),'drawn/'+step+'.txt'),role});
    const sources=[gains?pass('nano','soft','Веса до усиления','paint'):
      pass(p,mode,'Выходные веса','paint')];
    if(gains)sources.push(pass(p,mode,'Усиление классов','gain'));
    if(['balance','refine','equal'].includes(mode)){
      if(mode==='refine')sources.push(pass(p,'balance','Первая коррекция','prior'));
      sources.push(pass(p,'soft','До коррекции','prior'));
    }
    const styles=mode==='styles';
    sources.push(image('Вход 2 · '+(styles?'Четыре почерка':'Средние отклики'),
      'drawn/'+(styles?'styles':'means')+'.png','drawn/response.txt'),
      {...image('Вход 1 · Ядра ImageGen','features/imagegen-kernels.png','features/kernels.txt'),role:'kernels'});
    const correction=gains?' Второй рисунок задаёт усиление каждой строки вместе со смещением. Множитель равен 0,5 плюс средняя яркость квадрата, делённая на 255.':
      unit?' Делим 196 весов и смещение каждого класса на общую L2-норму этой строки.':
      ' Считываем выход без нормировки.';
    const step=['balance','refine','equal'].includes(mode)?
      ' Для коррекции генератор также видел прошлый рисунок и десять норм его строк.':'';
    return {sources,rule:'По ядрам и откликам на синтетических примерах генератор нарисовал 10 блоков. В каждом четыре поля 7×7 и смещение в центре. Ячейки читаем по среднему (R − B) / 255.'+step+correction};
  }
  if(m.feature){
    const f=m.feature;
    const pass=(p,role,label)=>({...image(provider(p)+' · '+label,'features/'+p+'-'+role+ext(p),'features/'+role+'.txt'),role,provider:p});
    const free=f.startsWith('free-');
    const kernel=pass(['one-nb','alternate','free-nb'].includes(f)?'nano':'imagegen',free?'free':'kernels','ядра 3×3');
    const normal=p=>pass(p,'normal','нормали');
    if(f==='raw'||f==='arcs'){
      const activation=pass('imagegen','activation','40 откликов');
      const process=f==='raw'?'Среднюю яркость блоков 2×2 берём как веса выхода без нормировки.':
        'Выравниваем карты, строим 90 геометрических вариантов, усредняем по блокам 2×2 и по вариантам с нормировкой.';
      return {sources:[activation,normal('imagegen'),kernel],
        rule:'ImageGen получил нормали и четыре ядра. Следующим изображением он выдал 40 карт откликов. '+process};
    }
    const sources=['one-ig','one-nb'].includes(f)?[normal(kernel.provider)]:[normal('imagegen'),normal('nano')];
    if(m.kind===4)sources.push(kernel);
    const process={
      height:'Интегрируем поле в высоту и получаем 10 строк весов линейного слоя.',
      relief:'Интегрируем поле в высоту и пропускаем её через сгенерированные ядра 3×3.',
      field:'Выравниваем по силе градиента. Направления берём прямо из нормалей.',
      flat:'Заменяем все четыре канала их средним перед сборкой выхода.',
      swap:'Меняем местами левый и правый, верхний и нижний каналы выхода.',
    }[f]||(free?'Назначение ядер генератор выбрал сам. Применяем их к высоте, восстановленной из нормалей.':
      'Выравниваем по восстановленной высоте. Для весов используем четыре направления границ.');
    const count=f==='plain'?'Используем исходные почерки без дополнительных наклонов.':'Строим 90 вариантов на каждый почерк.';
    const method=f==='ridge'?'Обучаем только линейный выход на 3 600 синтетических картах методом гребневой регрессии.':
      'Нормируем каждый вектор, усредняем по классу и снова нормируем. Без обучения.';
    return {sources,rule:'R и G задают две компоненты нормали. '+process+' '+count+' '+method+
      (m.kind===4?' Ядра считываем как среднее (R − B) / 255 в ячейках 6×6.':'')};
  }
  if(m.native){
    const {file}=m.native;
    const arch=m.kind===4?'cnn':'linear';
    return {sources:[image(source,'native/'+file,'native/'+arch+'.txt')],rule:nativeRule(m.native)};
  }
  if(m.group==='Один ответ'){
    return {sources:[text(source,ref+'/answer.txt',ref+'/prompt.txt')],rule:digitCode,packed:[ref+'/'+(m.kind===4?'cnn':'linear')+'.png']};
  }
  if(m.group==='Первые опыты'){
    const k=id.slice(6);
    const files=['signed','max','styles'].includes(k)?[k]:['max','styles'];
    const sources=files.map(key=>image('ImageGen · '+key,'imagegen-'+key+'.png','prompt'+({signed:1,max:3,styles:4})[key]+'.txt'));
    return {sources,rule:(k==='signed'?'Яркость 0 → −1, 128 → 0, 255 → 1.':'Яркость делим на 255.')+
      ' Блоки 28 × 28 приводим к единичной норме. Смещения нулевые.'+
      (k==='centered'?' Выравниваем 80 карт по центру и масштабу.':k==='augmented'?' Из 80 карт получаем 6 000 через центрирование, масштаб, 5 наклонов, 3 ширины и 5 сдвигов.':'')};
  }
  if(m.group==='Изображения'){
    const p=id.split('-')[0];
    if(ref==='small'){
      const pass=(role,k)=>image(source+' · '+role,'series/'+p+'-'+k+'-source'+ext(p),'series/'+k+'.txt');
      return {sources:[pass('ядра','small'),pass('выход',p+'out')],packed:['series/'+id+'.png'],
        rule:'Первая сетка 10 × 5 задаёт четыре ядра и все смещения. Их числа вошли в задание для второй сетки 70 × 112. Из неё получаем 10 × 4 карты по 14 × 14. Числа равны (R − B) / 255.'};
    }
    return {sources:[image(source,'layers/'+id+'-source'+ext(p),'layers/'+ref+'.txt')],rule:atlas,packed:['layers/'+id+'.png']};
  }
  if(m.group==='Пиксельные веса'){
    const key=id.replace(/-direct$/,''),p=key.split('-')[0];
    const pass=(name,k,r)=>image(name,'direct/'+k+'-source'+ext(p),'direct/'+r+'.txt');
    const split=ref==='prompt-head';
    const sources=split?[pass(source+' · вход',p,'prompt'),pass(source+' · выход',key,ref)]:[pass(source,key,ref)];
    return {sources,packed:['direct/'+key+'.png'],rule:'Усредняем R − B по площади ячейки, округляем и делим на 255. '+
      (split?'Из первой сетки берём 630 весов и 10 смещений. Вторая задаёт 100 весов и 10 смещений выхода.':
       m.kind===3?'В каждой полосе идут 63 входных веса, смещение, 10 выходных весов и смещение выхода.':
       'В каждом блоке '+m.n+' × '+m.n+' первая ячейка хранит смещение. Остальные — веса соответствующих пикселей.')};
  }
  if(m.group==='Объединение CNN'){
    const sources=six.map(bankSource),packed=['series/all-cnn.png'];
    let rule=atlas+' Шесть сеток по 40 фильтров образуют 240 каналов.';
    if(m.kind===8){
      sources.push(text('Antigravity · выход','readout/reply.txt','readout/prompt.txt'));
      packed.push('readout/linear.png');
      rule+=' Antigravity получил статистику фильтров. Из двух матриц, индексов групп и множителей разворачиваем слой 240 → 10.';
    }
    return {sources,packed,rule};
  }
  const ids=m.bankIds??(id==='all-linear'?six:all);
  const variants={
    selected:'Выравниваем по положительной части. Центр (14, 14), ширины 0,7 / 1 / 1,3 и наклоны −0,35 / 0 / 0,35 выбраны по размеченной части train из 24 вариантов. Усредняем 576 нормированных карт каждого класса и приводим норму к 8.',
    'signed-plain':'Выравниваем и сохраняем оба знака. Для 64 карт на класс берём 3 ширины и 3 наклона. Нормируем, усредняем и возвращаем норму 8.',
    'aligned-trim':'После выравнивания сортируем 64 значения каждой координаты, убираем по 8 с каждого края и усредняем остальные.'
  };
  const n=ids.length*4,cut=m.trim?Math.floor(n/8):0;
  const rule=variants[id]||('На класс берём '+n+' карт.'+(cut?' Отбрасываем по '+cut+' крайних значений с каждой стороны.':'')+' Усредняем каждую координату и смещение, округляем до шага 1/255.');
  return {sources:ids.map(bankSource),rule:atlas+' '+rule,packed:m.bankIds?[]:[(id==='all-linear'?'series/':'average/')+id+'.png']};
}

export function inference(m){
  const prep='Яркость / 255'+(m.center?' − '+String(m.center).replace('.',','):'')+'. ';
  const rules=[
    m.rows===10?'Линейный слой W·x + b.':'Максимум линейных оценок внутри класса.',
    'Оценка равна b − ‖x − W‖². Берём максимум по нейронам класса.',
    'Косинусное сходство × 10 + b, затем максимум для каждого класса.',
    '63 входа → 10 нейронов с ReLU → 10 оценок.',
    'Четыре свёртки 3 × 3 → ReLU → среднее по блокам '+m.pool+' × '+m.pool+' → линейный выход.',
    'Свёртки → ReLU → максимум по 25 положениям и четырём каналам класса.',
    'В каждой из шести групп берём максимум класса, затем среднее шести оценок.',
    'После максимума по 25 положениям усредняем 24 канала класса.',
    'Максимум по 25 положениям и ReLU → 240 признаков → линейный выход Antigravity.',
    'Нормируем ядра. После свёртки и ReLU берём максимум по положениям и каналам класса.',
    'Максимум скалярных произведений для каждого класса.'
  ];
  return prep+(m.n===8||m.n===14?'Уменьшаем до '+m.n+' × '+m.n+', пропускаем верхний левый пиксель. ':
    m.n===28&&[1,2].includes(m.kind)||m.kind===0&&m.rows>10?'Пропускаем верхний левый пиксель. ':'')+
    rules[m.kind]+(m.views===9?' Для каждого класса выбираем максимум из девяти вариантов входа.':'');
}
