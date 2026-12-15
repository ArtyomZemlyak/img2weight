import {decodePhase} from '../web/phase.mjs';
import {Network, sample, argmax} from '../web/engine.mjs';
import {readFileSync as file} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {strict as assert} from 'node:assert';
const root=new URL('../web/',import.meta.url);
const read=name=>file(new URL(name,root));
const unpack=name=>gunzipSync(read('data/'+name+'.gz'));
const module=await WebAssembly.compile(read('lab.wasm'));
const images=unpack('t10k-images-idx3-ubyte').subarray(16);
const labels=unpack('t10k-labels-idx1-ubyte').subarray(8);
const xs=new Float32Array(784);
let failures=0;
for(const m of JSON.parse(read('data/catalog.json'))){
  const u=unpack(m.id);
  let values=new Float32Array(u.buffer,u.byteOffset,u.byteLength/4);
  if(m.odd?.codec){
    const k=read('data/odd-kernels.bin');
    const decoded=decodePhase(read('data/'+m.id+'.bin'),m.odd.codec,new Float32Array(k.buffer,k.byteOffset,36));
    assert(decoded.every((x,i)=>Math.abs(x-values[i])<1e-7));
    values=decoded;
  }
  const net=new Network(module,m,values);
  const n=process.argv.includes('--full') || (m.rows<=40 && m.views===1) ? 10000 : 20;
  const pred=new Uint8Array(n);
  let correct=0;
  for(let i=0;i<n;i++){
    const scores=net.predict(sample(images,i,xs));
    assert(scores.every(Number.isFinite));
    pred[i]=argmax(scores);
    correct+=Number(pred[i]===labels[i]);
  }
  if(m.group==='Один ответ'||m.ref==='native'){
    const prior=read('../mnist-weights/'+m.ref+'/'+m.id.slice(m.ref.length+1)+'-predictions.npy');
    for(let i=0;i<n;i++) assert.equal(pred[i],Number(prior.readBigInt64LE(prior.length-80000+i*8)));
  }
  if(m.feature||m.drawn||m.odd){
    const prior=read('../mnist-weights/'+m.ref+'/'+m.id.slice(m.ref.length+1)+'-predictions.npy').subarray(-10000);
    for(let i=0;i<n;i++)assert.equal(pred[i],prior[i],m.id+' at '+i);
  }
  console.log(m.id,correct,n, m.correct);
  if(n===10000 && correct!==m.correct) failures++;
}
assert.equal(failures,0);
