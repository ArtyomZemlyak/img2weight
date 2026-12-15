export const label = i => i ? 'Собака' : 'Кошка';
export const animal = (raw,i) => Number(raw[3073*i]===5);
export const names={};
export const modelName = id => {
  const [who,kind]=id.split('-');
  return (names[id]||({astra:'Astra 6.3',antigravity:'Antigravity',mean:'Среднее'})[who])
    +' · '+(kind==='cnn'?'CNN':'Линейная');
};

export class Pets {
  constructor(module) {
    this.wasm=new WebAssembly.Instance(module).exports;
    const ptr=this.wasm.pet_buffer();
    this.input=new Float64Array(this.wasm.memory.buffer,ptr,3072);
    this.params=new Float64Array(this.wasm.memory.buffer,ptr+3072*8,425);
    this.features=new Float64Array(this.wasm.memory.buffer,ptr+(3072+425)*8,200);
    this.terms=new Float64Array(this.wasm.memory.buffer,ptr+(3072+425+200)*8,200);
  }
  load(weights){
    if(![193,425].includes(weights.length)||!weights.every(Number.isFinite))throw Error('Размеры весов');
    this.cnn=weights.length===425;
    this.params.set(weights);
  }
  predict(rgb,flip=false){
    if(rgb.length!==3072)throw Error('Размер RGB');
    for(let i=0;i<3072;i++)this.input[i]=rgb[flip?i^31:i]/255-0.5;
    return this.wasm.pet_predict(+this.cnn);
  }
}

export function compute(net,weights,data,progress=()=>{}){
  if(data.length!==2000*3073)throw Error('Размер выборки');
  const scores={};
  for(const [id,params] of Object.entries(weights)){
    net.load(params);
    const out=scores[id]=new Float64Array(4000);
    for(let i=0;i<2000;i++){
      const rgb=data.subarray(i*3073+1,(i+1)*3073);
      out[i]=net.predict(rgb);
      out[2000+i]=net.predict(rgb,true);
      if(i%100===99)progress(id,i+1);
    }
  }
  for(const kind of ['linear','cnn']){
    const a=scores['astra-'+kind], b=scores['antigravity-'+kind];
    if(a&&b)scores['mean-'+kind]=a.map((v,i)=>(v+b[i])/2);
  }
  return scores;
}
export function score(arr,i,flip){
  return flip?(arr[i]+arr[i+2000])/2:arr[i];
}
export function stats(arr,data,flip){
  const cm=[[0,0],[0,0]];
  let ties=0;
  for(let i=0;i<2000;i++){
    const s=score(arr,i,flip);
    if(!Number.isFinite(s))throw Error('Некорректная оценка');
    cm[animal(data,i)][Number(s>0)]++;
    if(s===0)ties++;
  }
  return {correct:cm[0][0]+cm[1][1],confusion:cm,ties};
}
