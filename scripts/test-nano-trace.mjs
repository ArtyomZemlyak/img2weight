import {readFileSync as file,writeFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {strict as assert} from 'node:assert';
import {Network,argmax,sample} from '../web/engine.mjs';
import vm from 'node:vm';
const path=p=>new URL('../web/'+p,import.meta.url),read=p=>file(path(p));
const wasm=read('lab.wasm');
const src=read('engine.mjs').toString();
const runtime=src.slice(src.indexOf('function warp'),src.indexOf('export async function moduleFile')).replaceAll('export ','');
if(process.argv.includes('--bundle')){
  writeFileSync(path('trace9/runtime.js'),runtime+"\nconst layerModule = new WebAssembly.Module(Uint8Array.from(atob('"+wasm.toString('base64')+"'),c=>c.charCodeAt(0)));\n");
}
const module=await WebAssembly.compile(wasm);
const images=gunzipSync(read('data/t10k-images-idx3-ubyte.gz'));
const labels=gunzipSync(read('data/t10k-labels-idx1-ubyte.gz')).subarray(8);
const input=images.subarray(16);
const chain=vm.runInNewContext(read('trace9/chain-data.js')+';chain');
const W=chain.weights;
const archive=gunzipSync(read('../mnist-weights/trace9/predictions.gz'));
const paired={};
let position=0;
for(const [id,res] of Object.entries(chain.multi)){
  const nets=res.keys.map(key=>{
  const a=W.nets[key];
  const weights=W.k.flat(2).concat([0,0,0,0],a.flatMap(row=>row.slice(0,196)),a.map(row=>row[196]));
  return new Network(module,{kind:4,n:3,rows:4,pool:4,center:0,views:res.views},weights);
  });
  paired[id]=new Uint8Array(10000);
  let exact=0,maxDelta=0,agree=0;
  const x=new Float32Array(784);
  for(let i=0;i<10000;i++){
    sample(input,i,x);
    const candidates=nets.map(net=>net.predict(x));
    const s=candidates[0].map((_,j)=>Math.max(...candidates.map(a=>a[j])));
    let best=0;
    for(let j=0;j<10;j++){
      const expected=archive.readDoubleLE(position+8*j);
      if(expected>archive.readDoubleLE(position+8*best))best=j;
      maxDelta=Math.max(maxDelta,Math.abs(expected-s[j]));
    }
    const p=argmax(s);
    agree+=Number(p===best);
    paired[id][i]=Number(p===labels[i]);
    exact+=paired[id][i];
    position+=80;
  }
  console.log(id,exact,res.correct,agree,maxDelta.toFixed(6));
  assert(maxDelta<.0002);
  assert.equal(exact,res.correct);
  assert.equal(agree,10000);
}
assert.equal(position,archive.length);
const win=paired.slantViews.reduce((n,v,i)=>n+(v>paired.controlSlantViews[i]),0);
const loss=paired.slantViews.reduce((n,v,i)=>n+(v<paired.controlSlantViews[i]),0);
console.log('Only Nano correct',win,'only control correct',loss);
assert.equal(win-loss,chain.multi.slantViews.correct-chain.multi.controlSlantViews.correct);

if(process.argv.includes('--ui')){
  const {createRequire}=await import('node:module');
  const {JSDOM}=createRequire(new URL('../cache/dom/package.json',import.meta.url))('jsdom');
  const local=f=>read('trace9/'+f).toString();
  const {window:w}=new JSDOM(local('chain.html'),{runScripts:'outside-only'});
  w.HTMLCanvasElement.prototype.getContext=()=>({fillRect(){}});
  w.eval(local('chain-data.js')+';'+local('runtime.js')+';'+local('chain.js'));
  const $=id=>w.document.getElementById(id);
  const buttons=w.document.querySelectorAll('#results button');
  assert.equal(buttons.length,Object.keys(chain.multi).length);
  for(const link of w.document.querySelectorAll('[href],[src]'))assert(local(link.getAttribute('href')||link.getAttribute('src')).length);
  const first=Array.from({length:10},(_,i)=>labels.indexOf(i));
  for(const button of buttons){
    button.click();
    const id=$('variant').value,idx=Object.keys(chain.multi).indexOf(id);
    assert.equal(button.parentElement.parentElement.dataset.key,id);
    for(let i=0;i<10;i++){
      $('channel').selectedIndex=i%4;
      $('digits').children[i].click();
      const p=argmax(Array.from({length:10},(_,j)=>archive.readDoubleLE((idx*10000+first[i])*80+j*8)));
      assert.equal(w.document.querySelector('#logits .best b').textContent,String(p));
      assert.equal($('trace').children.length,chain.multi[id].views===1?5:6);
    }
  }
  console.log('Offline viewer passed all sample predictions and local links.');
}
