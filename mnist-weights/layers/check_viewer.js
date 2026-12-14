// Run with Node from any directory. Check each pixel and the 100 demo predictions.
const fs = require('node:fs'), path = require('node:path');
const assert = require('node:assert/strict'), zlib = require('node:zlib');
const html = fs.readFileSync(path.join(__dirname,'models.html'),'utf8');
const code = html.split('<script>')[1].split('</script>')[0];
new Function(code);
const [data,samples,predict] = new Function(
  code.split('const el=')[0]+code.slice(code.indexOf('function predict('),code.indexOf('function update('))+
  'return [data,samples,predict];')();
const outputs={};
for (const [name,[count,encoded]] of Object.entries(data)) {
  const png = Buffer.from(encoded,'base64');
  assert.deepEqual(png,fs.readFileSync(path.join(__dirname,name+'.png')));
  const w = png.readUInt32BE(16), h = png.readUInt32BE(20);
  const raw=zlib.inflateSync(png.subarray(41,41+png.readUInt32BE(33)));
  const q = new Float32Array(w*h);
  for(let y=0;y<h;y++){
    const r=y*(1+3*w);
    assert.equal(raw[r],0);
    for(let x=0;x<w;x++){
      const j=r+1+3*x;
      q[y*w+x]=(raw[j]-raw[j+2])/255;
    }
  }
  outputs[name]=samples.map(([label,bytes])=>predict(q,Buffer.from(bytes,'base64'),name.split('-')[1]));
}
process.stdout.write(JSON.stringify(outputs));
