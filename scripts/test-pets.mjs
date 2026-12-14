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
