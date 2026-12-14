// Copy byte-identical originals for static hosting. Never export arbitrary user files.
import {readFileSync as file,mkdirSync,copyFileSync} from 'node:fs';
import {strict as assert} from 'node:assert';
import {provenance,bankSource} from '../web/provenance.mjs';
const web=new URL('../web/',import.meta.url), src=new URL('../mnist-weights/',import.meta.url);
const models=JSON.parse(file(new URL('data/catalog.json',web)));
const paths=new Set();
for(const m of models){
  const {sources,rule,packed=[]}=provenance(m);
  assert(sources.length && rule,m.id);
  for(const s of sources){
    assert(s.prompt && s.raw,m.id);
    paths.add(s.raw);paths.add(s.prompt);
  }
  for(const path of packed)paths.add(path);
}
for(let i=0;i<16;i++)assert(paths.has(bankSource(i).raw));
for(const path of paths){
  assert(/^[a-z0-9/-]+\.(txt|png|jpg)$/.test(path),path);
  const from=new URL(path,src),to=new URL('sources/'+path,web);
  if(process.argv.includes('--copy')){
    mkdirSync(new URL('.',to),{recursive:true});
    copyFileSync(from,to);
  }
  assert(file(from).equals(file(to)),path);
}
console.log(models.length,'models,',paths.size,'original files verified');
