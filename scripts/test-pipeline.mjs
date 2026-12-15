import {strict as assert} from 'node:assert';
import {readFileSync as file} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {Network,sample,argmax} from '../web/engine.mjs';
import {networkMaps,tile} from '../web/mnist-flow.mjs';
import {provenance,inference} from '../web/provenance.mjs';
import {average,parseJSON,exportJSON} from '../web/models.mjs';
import {Pets,compute,score} from '../web/pets/net.mjs';
import {petMaps} from '../web/pets/flow.mjs';
import './sources.mjs';

const root=new URL('../web/',import.meta.url);
const read=name=>file(new URL(name,root));
const unpack=name=>gunzipSync(read(name)).slice();
const typed=(name,T)=>{const a=unpack(name);return new T(a.buffer,a.byteOffset,a.byteLength/T.BYTES_PER_ELEMENT)};
const module=await WebAssembly.compile(read('lab.wasm'));
const x=sample(unpack('data/t10k-images-idx3-ubyte.gz').subarray(16),0);
const bank=typed('data/bank.gz',Int16Array);
function checkMaps(maps){
  assert(maps.length);
  for(const {data,n,skip,bias,name,area} of maps){
    if(area)for(const i of [skip,skip+data.length-1]){
      const [x,y,w,h]=area(i);
      assert(x>=0 && y>=0 && w>0 && h>0 && x+w<=1.000001 && y+h<=1.000001,name);
    }
    assert(name && data.length>0 && data.length+skip<=n*n);
    assert(data.every(Number.isFinite));
    assert(bias===undefined||Number.isFinite(bias));
  }
}
assert.deepEqual(tile(0,28,40,true)(0),[1/280,0,1/280,1/224]);
const catalog=JSON.parse(read('data/catalog.json'));
const vectors=typed('data/features-vectors.gz',Float32Array);
assert.equal(vectors.length,2*20*3*784);
const built=average(bank,[0,3,7,9,13],true);
for(const m of [...catalog,built]){
  const values=m.values||typed('data/'+m.id+'.gz',Float32Array);
  const net=new Network(module,m,values);
  const win=argmax(net.predict(x,true));
  assert(!inference(m).includes('undefined'));
  if(m.rows===240){
    const imported=parseJSON(exportJSON(m,values))[0];
    const copy=new Network(module,imported,imported.values);
    assert.deepEqual(copy.predict(x,true),net.predict(x,true));
    const layers=networkMaps(copy,win,{type:'text'},null);
    const filters=layers.filter(layer=>layer.n===28);
    assert.equal(filters.length,240,m.id);
    assert.equal(layers.filter(layer=>layer.n===5).length,240,m.id);
    const last=filters.find(layer=>layer.name.endsWith(' 240'));
    assert.deepEqual(last.data,values.subarray(239*784,240*784));
  }
  const {sources}=provenance(m);
  for(const src of sources){
    const showTrace=src.role==='normal'&&!['raw','arcs'].includes(m.feature);
    const maps=networkMaps(net,win,src,bank,null,showTrace?vectors:null);
    checkMaps(maps);
    if(showTrace){
      assert(maps[0].name.includes('слева'));
      assert(maps[0].data.every((v,i)=>v===Math.max(0,vectors[((src.provider==='nano'?20:0)+win)*2352+i])));
      assert(maps[0].area(0));
    }
    if(src.role==='kernels'||src.role==='free'){
      assert.deepEqual(maps[0].area(0),[0,0,1/6,1/6]);
      assert.equal(maps.filter(t=>t.area).length,4);
    }
    if(m.drawn&&src.role==='paint'){
      for(let d=0;d<10;d++){
        const linked=networkMaps(net,d,src,bank).filter(t=>t.area);
        assert.equal(linked.length,4);
        for(let c=0;c<4;c++){
          const [x,y]=linked[c].area(0);
          assert.equal(Math.round(x*75),15*(d%5)+8*(c%2));
          assert.equal(Math.round(y*30),15*Math.floor(d/5)+8*Math.floor(c/2));
        }
      }
    }
    if(m.drawn&&src.role==='gain'){
      const raw=typed('data/drawn-nano-soft.gz',Float32Array);
      for(let i=40;i<2010;i++){
        const d=i<2000?Math.floor((i-40)/196):i-2000;
        assert.equal(values[i],Math.fround(raw[i]*m.drawn.gains[d]));
      }
    }
    if(m.native){
      const rgb=typed('data/'+m.id+'-rgb.gz',Uint8Array);
      const {cols,rows,width,height}=m.native;
      const visited=new Set();
      for(let digit=0;digit<10;digit++){
        for(const layer of networkMaps(net,digit,src,bank,rgb).filter(l=>l.area)){
          assert(layer.biasInfo.includes('RGB'));
          layer.data.forEach((v,i)=>{
            const [x,y]=layer.area(i);
            const k=Math.floor(y*rows)*cols+Math.floor(x*cols);
            assert.equal(v,Math.fround((rgb[3*k]-rgb[3*k+2])/255));
            assert(layer.describe(i).includes('('+Math.round(x*width)+', '+Math.round(y*height)+')'));
            visited.add(k);
          });
        }
      }
      assert.equal(visited.size,m.kind===4?1996:7840);
    }
    if(src.bank!=null&&m.kind===0)assert.equal(maps.length,14);
    if(src.bank!=null&&m.kind>=6){
      const offset=src.bank<8?src.bank:src.bank-5;
      const w=values.subarray(offset*40*784,(offset+1)*40*784);
      for(let j=0;j<w.length;j++){
        const k=src.bank*40*785+Math.floor(j/784)*785+1+j%784;
        assert.equal(w[j],Math.fround(bank[k]/255));
      }
    }
  }
}
assert.deepEqual(provenance(built).sources.map(s=>s.bank),built.bankIds);
const pets=new Pets(module),params=JSON.parse(read('pets/weights.json'));
const data=unpack('pets/test.gz'),scores=compute(pets,params,data);
for(const [id,p] of Object.entries(params)){
  for(const i of [0,571,1999])for(const flip of [true,false]){
    const result=petMaps(pets,p,data.subarray(i*3073+1,(i+1)*3073),flip);
    checkMaps(result.maps);
    assert.equal(result.score,score(scores[id],i,flip));
    const sum=result.maps.filter(m=>m.name.endsWith('вклад')).reduce((a,m)=>m.data.reduce((x,v)=>x+v,a),p.at(-1));
    assert(Math.abs(sum-result.score)<1e-10);
  }
}
console.log('OK: MNIST maps, 240-channel provenance, builder, RGB contributions and predictions.');
