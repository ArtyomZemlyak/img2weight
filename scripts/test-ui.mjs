// Optional offline UI test. The browser build has no dependency on jsdom.
import {createRequire} from 'node:module';
const {JSDOM}=createRequire(new URL('../cache/dom/package.json',import.meta.url))('jsdom');
import {readFileSync as file} from 'node:fs';
import {strict as assert} from 'node:assert';
import {compute,Pets} from '../web/pets/net.mjs';
const pets=process.argv.includes('--pets');
const root=new URL(pets?'../web/pets/':'../web/',import.meta.url);
const read=name=>file(new URL(name,root));
const {window}=new JSDOM(read('index.html').toString(),{url:root.href,pretendToBeVisual:true});
window.scrollTo=()=>{};
const {document}=window;
Object.assign(global,{window,document,location:window.location,Option:window.Option});
window.HTMLDialogElement.prototype.showModal=function(){this.open=true;};
window.HTMLDialogElement.prototype.close=function(){this.open=false;this.dispatchEvent(new window.Event('close'));};
window.HTMLCanvasElement.prototype.getContext=function(){return {createImageData(w,h){return {data:new Uint8Array(4*w*h)}},putImageData(){},fillRect(){}}};
// Run the actual MNIST worker handler with in-process message delivery.
global.onmessage=null;
await import('../web/test-worker.mjs');
const runTest=global.onmessage;
global.Worker=class {
  postMessage(message){
    if(message.spec){
      global.postMessage=data=>this.onmessage({data});
      runTest({data:message});
      return;
    }
    const {module,data,weights}=message;
    this.onmessage({data:{scores:compute(new Pets(module),weights,data)}});
  }
  terminate(){}
};
const nativeFetch=global.fetch; global.fetch=async p=>String(p).startsWith('blob:')?nativeFetch(p):new Response(read(p));
const q=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)];
const wait=async f=>{for(let i=0;i<200;i++){if(f())return;await new Promise(r=>setTimeout(r,10));}throw Error(document.querySelector('#error,#status')?.textContent+' timeout '+String(f));};
const change=(sel,i)=>{const s=q(sel);s.selectedIndex=i;s.dispatchEvent(new window.Event('change'));};
await import(new URL('app.mjs',root));
await wait(()=>q('#flow button'));
async function view(selector,count,kind='text'){
  q(selector).click();
  await wait(()=>q('.flow-matrix canvas'));
  const opts=all('.flow-pager option');
  assert.equal(opts.length||1,count);
  if(count>1)change('.flow-pager select',count-1);
  await wait(()=>q('.flow-matrix canvas'));
  const v=kind==='image'?q('.flow-viewer img'):q('.flow-viewer pre');
  assert(v);
  if(kind==='image'){
    assert(read(v.src).length);
    Object.defineProperty(v,'naturalWidth',{value:1024});
    Object.defineProperty(v,'naturalHeight',{value:1024});
    v.onload();
    if(q('#flow')?.dataset.model?.startsWith('native-'))assert(q('.flow-linked').textContent.includes('RGB'));
    const marker=q('.flow-viewer rect');
    assert(marker);
    if(!q('.flow-linked').hidden)assert(+marker.getAttribute('width')>0);
  }
  else {await wait(()=>v.textContent.length>100);q('.flow-meta button')?.click();}
  q('.flow-controls button').click();
  await wait(()=>q('.flow-viewer pre')?.textContent.length>100);
  if(!selector.includes('buildFlow'))assert(q('.flow-result strong').textContent);
  q('.flow-top button').click();assert(!q('.flow-dialog'));
}
if(pets){
  const series=async(id,key)=>{
    location.hash=id;
    await wait(()=>q('#flow')?.dataset.model===key&&!q('#ready').hidden);
  };
  await view('#flow button',7,'image');
  await series('quant','qpairimagegen1-cnn');
  await view('#flow button',5,'image');
  all('#rows tr')[2].click();
  assert(q('#quantDownload').href.endsWith('/qpairnano1-cnn.bin'));
  assert(q('#quantDownload').textContent.includes('38'));
  assert(q('#hint').textContent.includes('1204'));
  for(const [family,key,size] of [['draw','qdrawimagegen1-cnn',8],['full','qfullimagegen1-cnn',8],
    ['round','qroundimagegen1-cnn',8],['swap','qswapimagegen1-cnn',4],['fit','qfitimagegen1-cnn',2]]){
    const menu=q('#quantMethod');
    menu.value=family;
    menu.dispatchEvent(new window.Event('change'));
    await wait(()=>q('#flow').dataset.model===key&&!q('#ready').hidden);
    assert.equal(all('#rows tr').length,size);
  }
  await series('direct','imagegen-linear');
  await view('#flow button',1,'image');
  await series('phase','synnanophase0-cnn');
  assert.equal(all('#bits button').length,64);
  q('#sensitive').click();
  await wait(()=>q('#bitScore').textContent.includes('47,20%'));
  assert(q('#bitScore').textContent.includes('338'));
  q('#resetBits').click();
  assert(q('#bitScore').textContent.includes('49,90%'));
  await series('transfer','bankmix-cnn');
  await view('#flow button',9,'image');
  await series('real','realnanomap-cnn');
  await view('#flow button',4,'image');
  await series('old','astra-cnn');
  await view('#flow button',1);
  q('#flip').click();
  all('#rows tr')[5].click();
  await view('#flow button',2);
  all('#rows tr')[4].click();
  await view('#flow button',2);
}else{
  await view('#flow button',1);
  for(const mode of ['atlas-cnn','packed-cnn','atlas-linear','packed-linear']){
    q('#format').value=mode;
    q('#format').dispatchEvent(new window.Event('change'));
    assert.equal(q('#offset').value,mode.endsWith('cnn')?'0.35':'0',mode);
  }
  change('#format',0);
  // A slow first selection must not be discarded by a change in the other column.
  location.hash='compare';await wait(()=>all('#pair .flow-ribbon').length===2);
  const oldFetch=global.fetch;
  let release;
  const gate=new Promise(resolve=>{release=resolve;});
  global.fetch=async p=>{
    if(String(p).endsWith('astra-63-linear.gz'))await gate;
    return oldFetch(p);
  };
  function chooseColumn(i,id){
    all('#pair article')[i].querySelector('button').click();
    const search=q('#query');search.value=id;search.dispatchEvent(new window.Event('input'));
    const matches=all('#list button');assert.equal(matches.length,1,id);matches[0].click();
  }
  chooseColumn(0,'astra-63-linear');
  chooseColumn(1,'astra-63-cnn');
  const columns=()=>all('#pair .flow-entry').map(b=>b.dataset.model);
  await wait(()=>columns()[1]==='astra-63-cnn');
  release();
  await wait(()=>columns()[0]==='astra-63-linear');
  assert.deepEqual(columns(),['astra-63-linear','astra-63-cnn']);
  global.fetch=oldFetch;
  q('#compareTest').click();q('#limit').value='100';q('#start').click();
  await wait(()=>q('#differences button'));
  q('#report').close();
  const example=q('#differences button');
  const exampleId=example.textContent.match(/\d+/)[0];
  example.click();
  assert.equal(location.hash,'#compare');
  assert(q('#sharedName').textContent.includes('№ '+exampleId+' '));
  location.hash='lab';await wait(()=>!q('#lab').hidden);
  // A large change can move the winner. Keep the editor on the class just edited.
  change('#param',1);
  const focus=q('#focusName').textContent,winner=q('#winner').textContent;
  q('#coef').value='-9000';q('#apply').click();
  assert.notEqual(q('#winner').textContent,winner);
  assert.equal(q('#focusName').textContent,focus);
  q('#restore').click();
  assert.equal(q('#winner').textContent,winner);
  for(const [id,n,kind] of [['odd-nano-code-8-2-2',3,'image'],['odd-nano-phase-pink8-raw-echo-imagegen35',7,'image'],['drawn-nano-gain',4,'image'],['drawn-imagegen-refine',5,'image'],['features-direction',3,'image'],['features-height',2,'image'],['features-raw',3,'image'],['native-nano-linear',1,'image'],['native-imagegen-cnn',1,'image'],['selected',16,'image'],['nano-local',2,'image'],['readout9',7,'text'],['first-both',2,'image']]){
    q('#choose').click();
    const search=q('#query');search.value=id;search.dispatchEvent(new window.Event('input'));
    const matches=all('#list button');assert(matches.length,id);
    matches[0].click();await wait(()=>q('#flow').dataset.model===id);
    q('#details').click();
    const links=all('#notes a').map(a=>a.href);
    assert(links.length);
    for(const url of links)assert(read(url).length);
    if(id==='nano-local')assert(links.some(link=>link.endsWith('/nanoout.txt')));
    if(id==='readout9')assert(!links.some(link=>link.includes('average/p')));
    q('#about').close();
    await view('#flow button',n,kind);
  }
  q('#import').click();q('#raw').value=read('data/astra-63-answer.txt').toString();
  q('#accept').click();await wait(()=>q('#flow').dataset.model!=='first-both');
  q('#flow button').click();await wait(()=>q('.flow-matrix canvas'));
  assert(q('.flow-controls button').hidden);q('.flow-top button').click();
  location.hash='builder';await wait(()=>q('#buildFlow button'));
  await view('#buildFlow button',6,'image');
  q('#all').click();q('#trim').click();await view('#buildFlow button',16,'image');
  const before=q('#flow').dataset.model;
  q('#build').click();await wait(()=>q('#flow').dataset.model!==before);
  await view('#flow button',16,'image');
  location.hash='compare';await wait(()=>!q('#compare').hidden&&q('#pair .flow-ribbon'));await view('#pair .flow-ribbon',16,'image');
}
console.log('OK: offline DOM interaction',pets?'pets':'mnist');
