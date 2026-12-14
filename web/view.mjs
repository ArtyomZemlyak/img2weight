export const $=id=>document.getElementById(id);
export function el(tag,cls='',text=''){
  const e=document.createElement(tag);e.className=cls;e.textContent=text;return e;
}
export function button(text,click,cls=''){
  const b=el('button',cls,text);b.onclick=click;return b;
}
export const paths={
  down:'M6 9l6 6 6-6',left:'M15 5l-7 7 7 7',right:'M9 5l7 7-7 7',plus:'M5 12h14M12 5v14',
  upload:'M4 15v5h16v-5M12 15V3m-5 5 5-5 5 5',download:'M4 16v4h16v-4M12 3v12m-5-5 5 5 5-5',
  undo:'M9 5l-6 6 6 6M3 11h11a6 6 0 0 1 6 6v2',
  pen:'M4 15 16 3l5 5L9 20l-6 1zM14 5l5 5',eraser:'M4 16a2 2 0 0 1 0-3L14 3l7 7-10 10H8zM9 8l7 7M10 20h11',
  trash:'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7',
  grid:'M3 3h18v18H3zM9 3v18m6-18v18M3 9h18M3 15h18',
  info:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v6M12 7h.01',
  play:'M6 4v16l14-8z',check:'M4 12l5 5L20 6',close:'M5 5l14 14M5 19 19 5',
  shuffle:'M3 6h3c6 0 6 12 12 12h3M3 18h3c6 0 6-12 12-12h3M18 3l3 3-3 3m0 6 3 3-3 3'
};
export function icons(){
  for(const node of document.querySelectorAll('[data-icon]')){
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('aria-hidden','true');
    const p=document.createElementNS(svg.namespaceURI,'path');
    for(const [k,v] of Object.entries({d:paths[node.dataset.icon],stroke:'currentColor',fill:node.dataset.icon==='play'?'currentColor':'none','stroke-width':'1.8','stroke-linecap':'round','stroke-linejoin':'round'})) p.setAttribute(k,v);
    svg.append(p);node.prepend(svg);
  }
  for(const b of document.querySelectorAll('[data-close]')) b.onclick=()=>b.closest('dialog').close();
}
export function pixels(canvas,values,n,scale=1,ink=false,selected=-1){
  canvas.width=n;canvas.height=n;
  const ctx=canvas.getContext('2d'),im=ctx.createImageData(n,n);
  for(let i=0;i<n*n;i++){
    const v=values[i],t=Math.min(1,Math.abs(v)/(scale||1)),j=i*4;
    const c=ink?[15+237*t,17+236*t,27+228*t]:v>=0?[13+242*t,14+69*t,26+42*t]:[13+43*t,14+106*t,26+229*t];
    im.data[j]=c[0];im.data[j+1]=c[1];im.data[j+2]=c[2];im.data[j+3]=255;
  }
  ctx.putImageData(im,0,0);
  if(selected>=0 && n>=7){
    ctx.fillStyle='#ffea86';ctx.fillRect(selected%n,Math.floor(selected/n),1,1);
  }
}
export function bars(target,scores,win){
  const lo=Math.min(0,...scores),hi=Math.max(0,...scores),span=hi-lo||1;
  target.replaceChildren();
  scores.forEach((v,i)=>{
    const row=el('div','score'+(i===win?' win':''));
    const track=el('div','track'),bar=el('em',v<0?'negative':''),zero=el('i');
    bar.style.left=(Math.min(0,v)-lo)*100/span+'%';bar.style.width=Math.abs(v)*100/span+'%';
    zero.style.left=-lo*100/span+'%';track.append(bar,zero);
    row.append(el('b','',i),track,el('output','',v.toLocaleString('ru-RU',{maximumFractionDigits:2,minimumFractionDigits:2,useGrouping:false})));
    target.append(row);
  });
}
export function nextTick(){
  return new Promise(resolve=>requestAnimationFrame(resolve));
}
