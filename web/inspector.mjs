import {$,el,button,pixels} from './view.mjs';
import {fmt,hasHead,head,length1,hidden} from './models.mjs';

export function inspector(onChange){
  let net,m,layer,group,selected=0,cell=-1,original,scale,items=[],auto=true;
  const pick=$('layer'),variant=$('variant'),zoom=$('zoom'),coef=$('coef'),param=$('param');
  function reset(){
    zoom.classList.remove('locked');cell=-1;selected=0;auto=true;param.value='w';
  }
  function setup(model,base){
    net=model;m=model.spec;original=base;
    pick.replaceChildren(new Option(m.kind===4?'Ядра':m.kind>=5 && m.kind<=9?'Фильтры':m.kind===3?'Скрытый слой':'Веса','W'));
    if(m.kind>=4 && m.kind<=9)pick.add(new Option('Активации','map'));
    if(m.kind===4)pick.add(new Option('После пулинга','pool'));
    if(hasHead(m))pick.add(new Option('Выходной слой','V'));
    changeLayer();
  }
  function changeLayer(){
    layer=pick.value;
    const groups=layer==='V' && m.kind===4?4:layer==='V'||m.kind===4?1:m.rows/10;
    variant.replaceChildren();
    for(let i=0;i<groups;i++) variant.add(new Option((layer==='V'?'Канал '+i:'№ '+(i+1)),i));
    variant.hidden=groups===1;
    group=0;reset();
  }
  function item(i){
    const row=(layer==='V'?0:group*10)+i;
    let n=m.n,start=row*length1(m),bias=m.rows*length1(m)+row;
    let data=net.weights,skip=0;
    if(layer==='map' || layer==='pool'){
      data=layer==='map'?net.maps:net.h;
      n=m.kind===4?(layer==='map'?28:28/m.pool):5;
      start=row*n*n;bias=-1;
    }else if(layer==='V'){
      const width=hidden(m);
      n=m.kind===4?28/m.pool:m.kind===3?4:16;
      start=head(m)+i*width+(m.kind===4?group*n*n:0);
      bias=head(m)+10*width+i;
    }else skip=n*n-length1(m);
    const len=layer==='V'?Math.min(n*n,hidden(m)):n*n-skip;
    const values=new Float32Array(n*n);
    values.set(data.subarray(start,start+len),skip);
    const title=(m.kind===4 && layer!=='V'?'Канал ':m.kind===3 && layer!=='V'?'Нейрон ':'Класс ')+i;
    return {n,start,values,bias,data,skip,len,title,row};
  }
  function draw(winner){
    const count=m.kind===4 && layer!=='V'?4:10;
    items=Array.from({length:count},(_,i)=>item(i));
    if(auto)selected=count===4||m.kind===3&&layer!=='V'?0:winner;
    const active=items[selected];
    const tiles=$('tiles');
    tiles.replaceChildren();
    tiles.classList.toggle('four',count===4);
    scale=0;
    for(const entry of items)for(const v of entry.values) scale=Math.max(scale,Math.abs(v));
    items.forEach((v,i)=>{
      const b=button('',()=>{zoom.classList.remove("locked");selected=i;auto=false;cell=-1;draw(winner)},'tile'+(i===selected?' selected':''));
      const c=el('canvas');
      pixels(c,v.values,v.n,scale);
      b.append(c,el('span','',i));
      b.setAttribute('aria-label',v.title);
      b.setAttribute('aria-current',String(i===selected));
      b.title=v.title;
      tiles.append(b);
    });
    const editable=active.bias!==-1;
    $('mapsTitle').textContent=editable?'Карты весов':'Отклики';
    $('neg').textContent=editable?'−'+fmt(scale):'0';
    $('pos').textContent='+'+fmt(scale);
    $('ramp').style.background=editable?'':'linear-gradient(90deg,#0d0e1a,#ff5344)';
    $('shape').textContent=active.len+active.skip===active.n**2?active.n+' × '+active.n:active.len+' связей';
    $('restore').hidden=!m.dirty;
    $('focusName').textContent=active.title;
    param.parentElement.hidden=!editable;
    if(cell<0) cell=Math.min(active.len+active.skip-1,Math.floor(active.n/2)*(active.n+1));
    inspect();
  }
  function inspect(){
    const a=items[selected];
    if(!a)return;
    const {n,skip,len,bias,start,values}=a;
    const isB=bias>=0 && param.value==='b';
    pixels(zoom,values,n,scale,false,isB?-1:cell);
    const valid=cell>=skip && cell<len+skip;
    const addr=isB?bias:start+cell-skip;
    const symbol=layer==='V'?'V':bias<0?'z':'W';
    const coord=layer==='V' && m.kind!==4 ? String(cell):Math.floor(cell/n)+', '+cell%n;
    $('coord').textContent=isB?'b['+a.row+']':valid?symbol+'['+coord+']'+(bias>=0?'  ·  b = '+fmt(net.weights[bias]):''):'Нет параметра';
    coef.disabled=$('apply').disabled=!isB&&!valid;
    if(document.activeElement!==coef) coef.value=coef.disabled?'':Number(net.weights[addr]?.toPrecision(9));
    let hint='';
    if(!valid&&!isB)hint='Пустая ячейка';
    else if(bias<0)hint='Отклик '+fmt(values[cell]);
    else if(isB)hint='Сдвиг оценки нейрона';
    else if(layer==='V') hint='Вклад '+fmt(net.h[(addr-head(m))%hidden(m)]*values[cell]);
    else if(m.kind===0 && m.n===28)hint='Вклад пикселя '+fmt((net.input[cell]-m.center)*values[cell]);
    else hint='Отклик '+fmt(m.kind===4?Math.max(...net.maps.subarray(a.row*784,(a.row+1)*784)):net.h[a.row]);
    $('contribution').textContent=hint;
  }
  function select(e){
    const rect=zoom.getBoundingClientRect(),n=items[selected].n;
    const x=Math.floor((e.clientX-rect.left)*n/rect.width),y=Math.floor((e.clientY-rect.top)*n/rect.height);
    if(x>=0&&y>=0&&x<n&&y<n){cell=y*n+x;inspect();}
  }
  zoom.title='Нажмите, чтобы закрепить ячейку. Повторное нажатие снимет фиксацию.';
  zoom.onpointerdown=e=>{auto=false;const prev=cell;select(e);zoom.classList.toggle('locked',prev!==cell||!zoom.classList.contains('locked'));};
  zoom.onpointermove=e=>{if(document.activeElement!==coef&&!zoom.classList.contains('locked'))select(e)};
  pick.onchange=()=>{changeLayer();onChange(false)};
  variant.onchange=()=>{group=+variant.value;reset();onChange(false)};
  param.onchange=inspect;
  $('apply').onclick=()=>{
    if(!coef.value || !coef.reportValidity()) return;
    const a=items[selected];
    const j=param.value==='b'?a.bias:a.start+cell-a.skip;
    if(a.bias<0 || coef.disabled)return;
    // Editing a coefficient can change the prediction. Keep the same neuron selected.
    auto=false;
    net.weights[j]=Number(coef.value);coef.blur();
    m.dirty=net.weights.some((v,i)=>original[i]!==v);
    onChange(true);
  };
  coef.onkeydown=e=>{if(e.key==='Enter')$('apply').click()};
  $('restore').onclick=()=>{net.weights.set(original);m.dirty=false;onChange(true)};
  return {draw,setup};
}
