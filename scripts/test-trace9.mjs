import {createRequire} from 'node:module';
import {readFileSync} from 'node:fs';
import {strict as assert} from 'node:assert';
const {JSDOM}=createRequire(new URL('../cache/dom/package.json',import.meta.url))('jsdom');
const read=f=>readFileSync(new URL('../web/trace9/'+f,import.meta.url),'utf8');
const {window:w}=new JSDOM(read('index.html'),{runScripts:'outside-only'});
w.HTMLCanvasElement.prototype.getContext=()=>({fillRect(){}});
w.eval(read('data.js')+';window.experiment=run;'+read('viewer.js'));
const {ref,models}=w.experiment;
const $=id=>w.document.getElementById(id);
for(const key of ['math','grid','trace'])for(const button of ['ig','nb']){
  $(key).click();
  $(button).click();
  const m=(key==='trace'?models:w.experiment.forms[key])[$(button).textContent];
  assert.equal($('check').hidden,key!=='math');
  assert.equal($('task').getAttribute('href'),key+'.txt');
  assert.equal($('sheet').getAttribute('src'),m.file);
  if(m.checks){
    let hits=0;
    for(let i=0;i<4;i++){
      const kernel=m.kernels[i].flat();
      assert.equal(kernel.join(','),m.checks.matrix[i].join(','));
      const a=kernel.reduce((s,v,t)=>s+(t%3===2?0:v),0);
      const b=kernel.slice(0,6).reduce((s,v)=>s+v,0);
      assert.equal([a,b].join(','),m.checks.expected[i].join(','));
      hits+=+(a===m.checks.answers[i][0])+(b===m.checks.answers[i][1]);
    }
    assert.equal(hits,m.checks.count);
    assert.equal($('probes').querySelectorAll('.ok').length,hits);
  }
  assert.equal($('raw').getAttribute('href'),m.file);
  for(let i=0;i<4;i++){
    $('channels').children[i].click();
    assert.equal($('plots').children.length,8);
    assert($('note').textContent.startsWith('Канал '+(i+1)));
    const k=m.kernels[i],p=m.weights[i];
    for(let y=0;y<28;y++)for(let x=0;x<28;x++){
      let total=0;
      for(let j=0;j<3;j++)for(let t=0;t<3;t++)
        total+=k[j][t]*(ref[y+j-1]?.[x+t-1]??0);
      assert(Math.abs(Math.max(total,0)-m.actual[i][y][x])<1e-10);
    }
    for(let y=0;y<7;y++)for(let x=0;x<7;x++){
      let total=0;
      for(let j=0;j<4;j++)for(let t=0;t<4;t++)total+=m.actual[i][4*y+j][4*x+t];
      assert(Math.abs(m.contrib[i][y][x]-total*p[y][x]/16)<1e-10);
    }
  }
  $('match').querySelector('button').click();
  assert.equal($('channels').children[0].getAttribute('aria-pressed'),'true');
}
console.log('Verified 24 channels, 18816 activations, 1176 contributions, 16 checks and controls.');
