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
const bit=id=>document.getElementById('bit-'+id);
for(let i=0;i<200&&!bit('grid').children.length;i++)await new Promise(r=>setTimeout(r,10));
let frames=[];
window.requestAnimationFrame=f=>frames.push(f);
function flush(){while(frames.length)frames.shift()();}
for(const [size,count,n] of [['tiny',24,7018],['compact',144,7988]]){
  bit('size').value=size;
  bit('size').onchange();
  assert.equal(bit('grid').children.length,count);
  bit('check').click();
  assert(bit('check').disabled);
  bit('grid').children[count-1].click();
  flush();
  assert(bit('state').textContent.includes('— 1 '));
  assert.equal(bit('grid').querySelectorAll('.changed').length,1);
  bit('channel').selectedIndex=1;bit('channel').onchange();
  assert.equal(bit('grid').querySelectorAll('.changed').length,0);
  bit('digit').value='9';bit('digit').onchange();
  bit('grid').children[0].click();
  assert(bit('state').textContent.includes('— 2 '));
  bit('check').click();flush();
  assert(bit('state').textContent.includes('из 10000'));
  console.log('edited',size,bit('state').textContent);
  bit('reset').click();
  bit('check').click();flush();
  assert(bit('state').textContent.includes(n+' из 10000'));
  bit('channel').selectedIndex=0;
  bit('digit').value='0';
}
bit('example').click();flush();
assert(bit('state').textContent.includes('6130 из 10000'));
assert.equal(bit('grid').querySelector('.changed').getAttribute('aria-label'),'Бит 98');
console.log('Verified channel contributions and biases across 10 digits and',q('mode').options.length,'networks');
