import {createRequire} from 'node:module';
import {readFileSync as file} from 'node:fs';
import {strict as assert} from 'node:assert';
const {JSDOM}=createRequire(new URL('../cache/dom/package.json',import.meta.url))('jsdom');
const {window}=new JSDOM(file(new URL('../web/docs/index.html',import.meta.url)));
const {document}=window;
Object.assign(global,{window,document,Option:window.Option});
window.HTMLCanvasElement.prototype.getContext=function(){
  return {createImageData(w,h){return {data:new Uint8Array(4*w*h)}},putImageData(){}};
};
global.fetch=async url=>new Response(file(url));
await import('../web/docs/features.mjs');
const q=id=>document.getElementById('demo-'+id);
for(let i=0;!q('next').onclick&&i<200;i++)await new Promise(r=>setTimeout(r,10));
assert(q('next').onclick,q('state').textContent);
const num=v=>Number(v.replace(',','.'));
for(let i=0;i<10;i++){
  q('digit').value=String(i);
  q('digit').onchange();
  const old=q('state').textContent;
  q('next').click();
  assert.notEqual(q('state').textContent,old);
  for(const opt of q('mode').options){
    q('mode').value=opt.value;
    q('mode').onchange();
    assert.equal(q('grid').querySelectorAll('canvas').length,13);
    const score=num(q('state').textContent.match(/равна ([-\d,]+)/)[1]);
    const sum=[...q('grid').querySelectorAll('strong')].reduce((a,s)=>a+num(s.textContent),0);
    const bias=num(q('bias').textContent.match(/равно ([-\d,]+)/)[1]);
    assert(Math.abs(score-sum-bias)<.0004);
  }
}
document.getElementById('try-gain').onclick();
assert.equal(q('mode').value,'drawn-nano-gain');
console.log('Verified channel contributions and biases across 10 digits and',q('mode').options.length,'networks');
