import {strict as assert} from 'node:assert';
import {readFileSync as file} from 'node:fs';
import {createHash} from 'node:crypto';
import {gunzipSync} from 'node:zlib';
import {Pets,compute,stats} from '../web/pets/net.mjs';
const read=p=>file(new URL('../web/pets/'+p,import.meta.url));
const reference=JSON.parse(read('results.json'));
const data=gunzipSync(read('test.gz'));
assert.equal(createHash('sha256').update(data).digest('hex'),reference.test_sha256);
const net=new Pets(await WebAssembly.compile(read('../lab.wasm')));
const scores=compute(net,JSON.parse(read('weights.json')),data);
const expected=gunzipSync(read('../../pets/scores.gz'));
assert.deepEqual(Object.keys(scores),Object.keys(reference.models));
let offset=0;
for(const [id,arr] of Object.entries(scores)){
  for(const actual of arr){
    const value=expected.readDoubleLE(offset);
    assert(Math.abs(actual-value)<1e-10*(1+Math.abs(value)),id+' score differs at '+offset);
    assert.equal(actual>0,value>0);
    offset+=8;
  }
  for(const flip of [false,true]){
    const result=stats(arr,data,flip);
    assert.deepEqual(result,reference.models[id][flip?'flip':'plain']);
    console.log(id,flip?'flip':'plain',result.correct);
  }
}
assert.equal(offset,expected.length);
import {decodePhase,furPlan,group,groups} from '../web/pets/fur.mjs';
import {petMaps} from '../web/pets/flow.mjs';
const catalog=JSON.parse(read('fur/catalog.json'));
const extra=JSON.parse(read('fur/models.json'));
const tiny='synnanobits-cnn';
const blob=read('fur/phase.bin');
const decoded=decodePhase(blob,extra.weights[tiny]);
assert(decoded.every((v,i)=>Math.abs(v-extra.weights[tiny][i])<1e-12));
extra.weights[tiny]=decoded;
assert.deepEqual(Object.keys(extra.weights),Object.keys(catalog));
assert.deepEqual(read('fur/scores.csv'),read('../../pets/fur/scores.csv'));
assert.deepEqual(Object.keys(extra.models),Object.keys(catalog));
const archived=gunzipSync(read('../../pets/fur/scores.gz'));
let position=0;
for(const [id,p] of Object.entries(extra.weights)){
  assert(groups[group(id)]);
  const plan=furPlan(id);
  assert(plan.sources.length);
  for(const s of plan.sources){
    assert(read('../sources/'+s.raw).length);
    assert(read('../sources/'+s.prompt).length);
  }
  const arr=compute(net,{[id]:p},data)[id];
  for(const v of arr){
    const target=archived.readDoubleLE(position);
    assert(Math.abs(v-target)<1e-10*(1+Math.abs(target)),id+' score differs at '+position);
    assert.equal(v>0,target>0);
    position+=8;
  }
  for(const flip of [false,true]){
    assert.deepEqual(stats(arr,data,flip),extra.models[id][flip?'flip':'plain']);
    const {maps,score}=petMaps(net,p,data.subarray(1,3073),flip);
    const sum=maps.filter(m=>m.name.endsWith('вклад')).flatMap(m=>Array.from(m.data)).reduce((a,b)=>a+b,p.at(-1));
    assert(Math.abs(score-sum)<1e-10);
  }
  if(id===tiny){
    const {bit,changes,correct}=extra.tiny;
    blob[bit>>3]^=1<<(bit%8);
    const edited=compute(net,{[id]:decodePhase(blob,p)},data)[id];
    assert.equal(stats(edited,data,false).correct,correct);
    assert.equal(edited.slice(0,2000).filter((s,i)=>(s>0)!==(arr[i]>0)).length,changes);
  }
}
assert.equal(archived.length,position);
console.log('Verified',position/8,'pet scores, source links and phase edit');
