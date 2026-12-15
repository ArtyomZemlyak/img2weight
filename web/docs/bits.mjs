import {$,pixels,button} from '../view.mjs';
import {Network, sample, argmax, get} from '../engine.mjs';
import {percent} from '../models.mjs';
import {decodePhase} from '../phase.mjs';

export async function bitLab({module,images,labels,models}){
  const size=$('bit-size'),digit=$('bit-digit'),channel=$('bit-channel');
  const grid=$('bit-grid'),check=$('bit-check'),reset=$('bit-reset'),state=$('bit-state');
  const files=new Map();
  const raw=name=>get(new URL('../data/'+name+'.bin',import.meta.url)).then(r=>r.arrayBuffer());
  const kernels=new Float32Array(await raw('odd-kernels'));
  for(const opt of size.options){
    const spec=models.find(m=>m.odd?.mode===opt.value);
    const bytes=new Uint8Array(await raw(spec.id));
    files.set(opt.value,{spec,bytes,base:decodePhase(bytes,spec.odd.codec,kernels)});
  }
  for(let i=0;i<10;i++)digit.add(new Option('Класс '+i,i));
  let original,copy,weights,version=0;
  function paint(){
    const block=4*(+digit.value)+channel.selectedIndex;
    const start=40+block*49;
    const before=original.base.subarray(start,start+49),after=weights.subarray(start,start+49);
    const scale=Math.max(...before.map(Math.abs),...after.map(Math.abs));
    pixels($('bit-original'),before,7,scale);
    pixels($('bit-edited'),after,7,scale);
    const count=copy.length/5;
    grid.replaceChildren();
    for(let i=block*count;i<(block+1)*count;i++){
      const index=i>>3,mask=1<<(i%8);
      const b=button('',()=>{
        copy[index]^=mask;
        update();
        grid.children[i%count].focus({preventScroll:true});
      });
      const value=Boolean(copy[index]&mask);
      b.textContent=value?'1':'0';
      b.classList.toggle('changed',Boolean((copy[index]^original.bytes[index])&mask));
      b.setAttribute('aria-pressed',String(value));
      b.setAttribute('aria-label','Бит '+(i+1));
      grid.append(b);
    }
  }
  function update(){
    version++;
    check.disabled=false;
    weights=decodePhase(copy,original.spec.odd.codec,kernels);
    let flips=0;
    for(let j=0;j<copy.length;j++){
      let d=copy[j]^original.bytes[j];
      while(d){flips++;d&=d-1;}
    }
    reset.disabled=!flips;
    state.textContent='Изменено битов — '+flips+' · исходная точность '+percent(original.spec.correct);
    paint();
  }
  function load(){
    original=files.get(size.value);
    copy=original.bytes.slice();
    update();
  }
  check.onclick=()=>{
    const token=++version,net=new Network(module,original.spec,weights),x=new Float32Array(784);
    const baseline=original.spec.correct;
    let correct=0,i=0;
    check.disabled=true;
    function frame(){
      if(token!==version)return;
      const end=Math.min(i+400,labels.length);
      for(;i<end;i++)correct+=Number(argmax(net.predict(sample(images,i,x)))===labels[i]);
      if(i<labels.length){
        state.textContent='Проверено '+i+' из '+labels.length;
        window.requestAnimationFrame(frame);
      }else{
        check.disabled=false;
        state.textContent=percent(correct)+' · верных '+correct+' из '+labels.length+
          ' · изменение числа верных ответов '+(correct>baseline?'+':'')+(correct-baseline);
      }
    }
    frame();
  };
  $('bit-example').disabled=false;
  $('bit-example').onclick=()=>{
    size.value='tiny';
    digit.value='1';
    channel.selectedIndex=0;
    load();
    grid.children[1].click(); // class 1 starts at bit 97 in one-based order
    check.click();
  };
  reset.onclick=size.onchange=load;
  digit.onchange=channel.onchange=paint;
  load();
}
