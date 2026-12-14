// Resolve static links as a project site, including the repository subdirectory.
import {strict as assert} from 'node:assert';
import {readFileSync,statSync} from 'node:fs';
const web=new URL('../web/',import.meta.url);
const base=new URL('https://artyomzemlyak.github.io/img2weight/');
const read=name=>readFileSync(new URL(name,web),'utf8');
const models=new Map(JSON.parse(read('data/catalog.json')).map(m=>[m.id,m]));
let checked=0;
for(const page of ['index.html','pets/index.html','docs/index.html']){
  const html=read(page);
  for(const [,link] of html.matchAll(/(?:href|src)="([^"]+)"/g)){
    const target=new URL(link,new URL(page,base));
    if(target.origin!==base.origin)continue;
    assert(target.pathname.startsWith(base.pathname),link);
    const file=target.pathname.slice(base.pathname.length)+(target.pathname.endsWith('/')?'index.html':'');
    assert(statSync(new URL(file,web)).isFile(),link);
    if(target.searchParams.has('model'))assert(models.has(target.searchParams.get('model')),link);
    if(target.hash)assert(read(file).includes('id="'+target.hash.slice(1)+'"'),link);
    checked++;
  }
}
const rows=[...read('docs/index.html').matchAll(/<tr><td><a href="\.\.\/\?model=([\w-]+)"[^\n]*?<td>([\d,]+)%<\/td><\/tr>/g)];
assert(rows.length>=5);
for(const [,id,printed] of rows){
  assert.equal(printed,(models.get(id).correct/100).toFixed(2).replace('.',','),id);
}
console.log(checked,'site links and',rows.length,'reported scores verified');
