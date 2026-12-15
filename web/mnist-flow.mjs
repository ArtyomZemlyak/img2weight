import {point,nativeRule} from './native.mjs';
import {argmax,unpack} from './engine.mjs';
import {fmt,head,length1,hidden,hasHead} from './models.mjs';
import {el,pixels} from './view.mjs';
import {provenance,inference} from './provenance.mjs';
import {pipeline,map,ribbon} from './pipeline.mjs';

let bank;
export async function getBank(){
  bank??=unpack('data/bank.gz').then(raw=>new Int16Array(raw));
  return bank;
}

// Rectangle in the uncropped generator response, in normalized coordinates.
export function tile(row,n,count,split=false){
  return cell=>{
    const col=cell%n, y=Math.floor(cell/n);
    const dx=1/(5*n),dy=5/(count*n);
    const half=split&&cell===0;
    return [(row%5*n+col+(half?0.5:0))*dx,(Math.floor(row/5)*n+y)*dy,half?dx/2:dx,dy];
  };
}
function linked(entry,area){
  return {...entry,area};
}
function sourceMaps(raw,i,win){
  const maps=[];
  for(let j=0;j<4;j++){
    const start=(40*i+10*j+win)*785;
    const values=Float32Array.from(raw.subarray(start+1,start+785),x=>x/255);
    maps.push(linked(map('Из исходника · '+win+' · вариант '+(j+1),values,28,raw[start]/255),tile(10*j+win,28,40,true)));
  }
  return maps;
}

// One stored RGB triplet per address, including biases. JPEG decoding can vary by browser.
function nativeLink(item,m,start,bias,rgb){
  const {width,height}=m.native;
  const describe=index=>{
    const [x,y]=point(m.native,index), [r,g,b]=rgb.subarray(3*index,3*index+3);
    return 'Пиксель ('+x+', '+y+') · RGB ('+[r,g,b].join(', ')+') · ('+r+' − '+b+') / 255';
  };
  if(rgb){
    item.describe=cell=>describe(start+cell);
    item.biasInfo=describe(bias);
  }
  item.area=cell=>{
    const [x,y]=point(m.native,start+cell);
    return [x/width,y/height,1/width,1/height];
  };
  return item;
}

let vectors;
function vectorMaps(trace,source,win,m){
  const layers=[];
  for(let style=0;style<2;style++){
    const i=win+10*style, start=((source.provider==='nano'?20:0)+i)*3*784;
    const field=c=>trace.subarray(start+c*784,start+(c+1)*784);
    const name='Класс '+win+' · почерк '+(style+1)+' · ';
    for(const [ch,sign,direction] of [[0,1,'слева'],[0,-1,'справа'],[1,1,'сверху'],[1,-1,'снизу']]){
      const data=Float32Array.from(field(ch),v=>Math.max(0,sign*v));
      layers.push(linked(map(name+direction,data,28),tile(i,28,20)));
    }
    if(m.feature!=='field')layers.push(map(name+'высота до выравнивания',field(2),28));
  }
  return layers;
}

export function networkMaps(net,win,source,bankValues,rgb,trace){
  const {spec:m,weights:w,h}=net, layers=[];
  const rowLength=length1(m);
  const local=m.kind===4, large=m.kind>=5&&m.kind<=9;
  function row(i,label){
    const item=map(label,w.subarray(i*rowLength,(i+1)*rowLength),m.n,w[rowLength*m.rows+i],m.n*m.n-rowLength);
    if(source.type!=='image'||m.dirty)return item;
    if(source.role==='kernels'||source.role==='free')return linked(item,cell=>[(i%2*3+cell%3)/6,(Math.floor(i/2)*3+Math.floor(cell/3))/6,1/6,1/6]);
    if(m.native)return nativeLink(item,m,local?9*i:785*i+1,local?36+i:785*i,rgb);
    if(large&&source.bank!=null)return linked(item,tile(i%40,28,40,true));
    if((m.group==='Изображения'||source.format?.startsWith('atlas'))&&!local)return linked(item,tile(i,m.n,m.rows,true));
    if(m.group==='Пиксельные веса'&&m.kind!==3)return linked(item,tile(i,m.n,m.rows));
    if(m.ref==='prompt-head'&&/\/(imagegen|nanobanana)-source\./.test(source.raw))
      return linked(item,tile(i,8,10));
    if(['first-max','first-signed','first-styles'].includes(m.id))return linked(item,tile(i,28,m.rows));
    if(m.id==='first-both'&&source.raw.includes(i<40?'max':'styles'))return linked(item,tile(i%40,28,40));
    if(source.raw?.includes('-small-source'))return linked(item,cell=>[cell/10,i/5,1/10,1/5]);
    return item;
  }
  if(trace&&source.role==='normal')layers.push(...vectorMaps(trace,source,win,m));
  if(source.bank!=null && !large)layers.push(...sourceMaps(bankValues,source.bank,win));
  if(local){
    for(let i=0;i<4;i++){
      const n=28/m.pool,offset=i*n*n,v=head(m)+win*hidden(m)+offset;
      const output=map('Выход '+win+' · канал '+(i+1),w.subarray(v,v+n*n),n,w[head(m)+10*hidden(m)+win]);
      if(!m.dirty&&m.drawn&&['paint','gain'].includes(source.role)){
        const gain=m.drawn.gains?.[win];
        output.area=cell=>source.role==='gain'?[win%5/5,Math.floor(win/5)/2,1/5,1/2]:
          [(win%5*15+i%2*8+cell%7)/75,(Math.floor(win/5)*15+Math.floor(i/2)*8+Math.floor(cell/7))/30,1/75,1/30];
        if(gain){
          output.describe=cell=>'Исходный вес '+fmt(output.data[cell]/gain)+' × '+fmt(gain)+' = '+fmt(output.data[cell]);
          output.biasInfo='до усиления '+fmt(output.bias/gain);
        }
      }
      if(!m.dirty&&m.feature==='raw'&&source.role==='activation')output.area=tile(i*10+win,14,40);
      if(!m.dirty&&m.native)nativeLink(output,m,v,2000+win,rgb);
      if(!m.dirty&&source.raw?.includes('out-source'))output.area=tile(i*10+win,14,40);
      layers.push(row(i,'Ядро '+(i+1)+' · 3 × 3'),
        map('ReLU · канал '+(i+1),net.maps.subarray(784*i,784*(i+1)),28),
        map('После пулинга · канал '+(i+1),h.subarray(offset,offset+n*n),n),
        output);
    }
    if(['activation','paint','gain'].includes(source.role)||source.raw?.includes('out-source'))layers.unshift(...layers.splice(3,1));
  }else if(m.kind===3){
    for(let i=0;i<10;i++)layers.push(row(i,'Скрытый нейрон '+i));
    layers.push(map('После ReLU',h,4));
  }else{
    // One bank holds 40 channels in the order (variant, class).
    const group=source.bank==null?0:(source.bank<8?source.bank:source.bank-5);
    const combined=m.kind===10&&m.rows>=80&&m.group==='Первые опыты';
    const offset=combined&&source.raw.includes('styles')?40:large?group*40:0;
    // Only an individual generator image limits this view to one block of 40.
    // A reimported JSON contains the whole network, with no bank index.
    const size=combined||(large&&source.bank!=null)?40:m.rows;
    const candidates=Array.from({length:size},(_,i)=>offset+i);
    // Each group of 80 transformed maps retains the two original sets of 40.
    if(combined&&m.rows>80){
      for(let j=0;j<size;j++)for(let i=offset+j+80;i<m.rows;i+=80){
        if(h[i]>h[candidates[j]])candidates[j]=i;
      }
    }
    const best=candidates.filter(i=>i%10===win).reduce((a,b)=>h[b]>h[a]?b:a);
    candidates.unshift(...candidates.splice(candidates.indexOf(best),1));
    for(const i of candidates){
      const label=m.kind===8?'Канал '+(i+1):'Класс '+i%10+(m.rows>10?' · карта '+(i+1):'');
      layers.push(row(i,(source.bank!=null&&!large?'Итог · ':'')+label));
      if(large)layers.push(map('ReLU · канал '+(i+1),net.maps.subarray(i*25,i*25+25),5));
    }
  }
  if(hasHead(m)&&!local){
    const len=hidden(m),start=head(m)+win*len;
    const out=map('Выход '+win+' · '+len+' связей',w.subarray(start,start+len),Math.ceil(Math.sqrt(len)),w[head(m)+10*len+win]);
    if(!m.dirty&&source.raw?.includes('-head-source'))out.area=cell=>[cell/11,win/10,1/11,1/10];
    if(source.type==='text'||source.raw?.includes('-head-source'))layers.unshift(out);
    else layers.push(out);
  }
  return layers;
}

export function networkRibbon(host,net,x,origin,base){
  const m=net.spec,plan=provenance(m);
  ribbon(host,m.id,plan,()=>{
    const scores=net.predict(x,true),win=argmax(scores);
    const input=el('canvas');
    pixels(input,x,28,1,true);
    const output='Цифра '+win+' · оценка '+fmt(scores[win]);
    let changes=0;
    if(m.dirty)net.weights.forEach((v,i)=>{if(v!==base[i])changes++});
    const note=changes?'Показан исходный ответ. В текущей сети изменено параметров — '+changes+'. Карты и итог учитывают правки.':'';
    pipeline({title:m.source+' · '+m.title,plan,trace:async s=>({
      note,method:inference(m),input,inputName:origin(),output,
      maps:networkMaps(net,win,s,s.bank!=null&&m.kind===0?await getBank():null,
        m.native&&!m.dirty?(m.rgb??new Uint8Array(await unpack('data/'+m.id+'-rgb.gz'))):null,
        s.role==='normal'&&!['raw','arcs'].includes(m.feature)?
          await (vectors??=unpack('data/features-vectors.gz').then(data=>new Float32Array(data))):null)
    })});
  });
}

export function builderRibbon(host,model,bankValues){
  if(!model){host.replaceChildren();delete host.dataset.model;return;}
  const plan=provenance(model);
  ribbon(host,model.id,plan,()=>pipeline({title:model.title,plan,trace:s=>({
    maps:[...sourceMaps(bankValues,s.bank,0),...Array.from({length:10},(_,i)=>
      map('Итог · класс '+i,model.values.subarray(i*784,i*784+784),28,model.values[7840+i]))],
    method:'784 входа и 10 выходов. Нажмите «Собрать слой» в конструкторе для проверки на текущем рисунке.'
  })}),'');
}

export function keepImport(list,format,file,raw){
  const json=format==='json';
  const url=URL.createObjectURL(json?new Blob([raw],{type:'text/plain;charset=utf-8'}):file);
  const name=json?'Ваш JSON':file.name;
  for(const m of list){
    const rule=m.native?nativeRule(m.native):json?(list.length===2?'Цифры в W и V декодируются вычитанием 5. Остальные параметры берутся напрямую.':
      'Параметры взяты из массива weights в порядке слоёв.'):
      (format.startsWith('atlas')?'Сетка разбита на блоки по 28 × 28, R − B усредняется по площади ячейки. Первый пиксель разделён между b и W.':
      format.startsWith('packed')?'Для каждого нейрона первое число — b, следующие 784 — W. Значение равно (R − B) / 255.':
      format==='blind-linear'?'Делим R − B на 50 для весов и на 4 для смещений.':
      'Делим R − B на '+(format==='blind-astra-cnn'?40:200)+' для свёртки, на 50 для выходных весов и на 10 для смещений выхода.');
    m.original={sources:[{name,url,format,type:json?'text':'image'}],rule};
  }
  return list;
}
