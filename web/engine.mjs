export async function get(url) {
  const r = await fetch(url);
  if (!r.ok) throw Error(url + ' · HTTP ' + r.status);
  return r;
}
export async function unpack(url) {
  const r = await get(url);
  const bytes = new Uint8Array(await r.arrayBuffer());
  if (bytes[0] !== 31 || bytes[1] !== 139) return bytes.buffer;
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
export async function dataset() {
  const [images, labels] = await Promise.all(['images-idx3', 'labels-idx1'].map(n=>unpack('data/t10k-'+n+'-ubyte.gz')));
  if (images.byteLength!==7840016 || labels.byteLength!==10008 ||
      new DataView(images).getUint32(0)!==2051 || new DataView(labels).getUint32(0)!==2049)
    throw Error('Неверные данные MNIST');
  return {images:new Uint8Array(images,16), labels:new Uint8Array(labels,8)};
}
function warp(input, out, s, w) {
  for (let y=0;y<28;y++) for (let x=0;x<28;x++) {
    const pos=(x-13.5-s*(y-13.5))/w+13.5, i=Math.floor(pos), d=pos-i;
    out[y*28+x]=(i>=0 && i<28 ? input[y*28+i]*(1-d):0)
                +(i>=-1 && i<27 ? input[y*28+i+1]*d:0);
  }
}
export function argmax(a) {
  let k=0;
  for(let i=1;i<a.length;i++) if(a[i]>a[k]) k=i;
  return k;
}
export class Network {
  constructor(module, spec, weights) {
    const {kind,n,rows,pool,center,views}=spec;
    if (kind===10 && n!==28 || kind===3 && rows!==10 || kind===0 && n===28 && rows===10 && weights.length!==7850)
      throw Error('Несовместимая архитектура');
    const wasm=new WebAssembly.Instance(module).exports;
    const count=wasm.init(kind,n,rows,pool,center);
    if (!count || count!==weights.length || ![1,9].includes(views) ||
        !Number.isFinite(center) || !weights.every(Number.isFinite)) throw Error('Неверная форма модели или коэффициенты');
    const arr=(i,len)=>new Float32Array(wasm.memory.buffer,wasm.ptr(i),len);
    this.spec=spec;
    this.weights=arr(0,count);
    this.weights.set(weights);
    this.input=arr(1,784);
    this.scores=arr(2,10);
    this.h=arr(3,kind===4 ? 4*(28/pool)**2:rows);
    this.maps=arr(4,kind===4 ? 4*784:kind>=5 && kind<=9 ? rows*25:0);
    this.run=wasm.run;
    this.best=new Float32Array(10);
    this.which=new Uint8Array(10);
  }
  predict(x, trace=false) {
    this.input.set(x);
    this.run();
    if (this.spec.views===1) return this.scores;
    this.best.set(this.scores);
    this.which.fill(0);
    let view=0;
    for(const s of [0,-.3,.3]) for(const w of [1,.85,1.15]) {
      if(!s && w===1) continue;
      view++;
      warp(x,this.input,s,w);
      this.run();
      for(let j=0;j<10;j++) if(this.scores[j]>this.best[j]){
        this.best[j]=this.scores[j];this.which[j]=view;
      }
    }
    // The feature inspector shows the view responsible for the winning logit.
    if(trace){
      const v=this.which[argmax(this.best)];
      warp(x,this.input,[0,-.3,.3][Math.floor(v/3)],[1,.85,1.15][v%3]);
      this.run();
    }
    return this.best;
  }
}
export async function moduleFile(){
  return WebAssembly.compile(await (await get('lab.wasm')).arrayBuffer());
}

export function sample(images,i,out=new Float32Array(784)) {
  for(let j=0;j<784;j++) out[j]=images[784*i+j]/255;
  return out;
}
