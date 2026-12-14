import {readFileSync as file} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {strict as assert} from 'node:assert';
import {parseJSON,exportJSON,average} from '../web/models.mjs';
import {fromRaster} from '../web/image.mjs';
const read=n=>file(new URL('../web/data/'+n,import.meta.url));
const unzip=(name,T=Float32Array)=>{
  const b=gunzipSync(read(name+'.gz'));
  return new T(b.buffer,b.byteOffset,b.byteLength/T.BYTES_PER_ELEMENT);
};
for(const [ref,scale,format] of [['blind',200,'blind-cnn'],['astra-63',40,'blind-astra-cnn']]){
  const models=parseJSON(read(ref+'-answer.txt').toString('utf8'));
  assert.equal(models.length,2);
  models.forEach((model,i)=>{
    const expected=unzip(ref+(i?'-cnn':'-linear'));
    assert.deepEqual(model.values,expected);
    assert.deepEqual(parseJSON(exportJSON(model,model.values))[0].values,expected);
    const png=Int16Array.from(expected,(v,j)=>Math.round(v*(i?(j<40?scale:j<2000?50:10):(j<7840?50:4))));
    assert(png.every(v=>Math.abs(v)<=255));
    assert.deepEqual(fromRaster(png,i?67:157,i?30:50,i?format:'blind-linear',0,'test').values,expected);
  });
}
assert.throws(()=>parseJSON('{"b":[]}'));
const bank=unzip('bank',Int16Array);
assert.deepEqual(average(bank,[0,1,2,8,9,10],false).values,unzip('all-linear'));
assert.deepEqual(average(bank,Array.from({length:16},(_,i)=>i),false).values,unzip('both8'));
const q=bank.slice(0,40*785);
const atlas=new Int16Array(280*224);
for(let ch=0;ch<40;ch++){
  for(let px=0;px<784;px++){
    const idx=(Math.floor(ch/5)*28+Math.floor(px/28))*280+ch%5*56+px%28*2;
    atlas[idx]=q[ch*785+px+(px===0?0:1)];
    atlas[idx+1]=q[ch*785+px+1];
  }
}
assert.deepEqual(fromRaster(q,157,200,'packed-cnn',.35,'test').values,unzip('imagegen-center'));
assert.deepEqual(fromRaster(atlas,280,224,'atlas-cnn',.35,'test').values,unzip('imagegen-center'));
console.log('OK: four blind models, round trips, packed and tiled rasters, 6- and 16-way means.');
