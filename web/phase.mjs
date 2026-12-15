// Real inverse DFT of a quantized half spectrum. All ten biases are zero.
export function decodePhase(bytes,{radius,bits,order,size},kernels){
  const freq=[];
  for(let v=0;v<=3;v++)for(let h=-3;h<=3;h++){
    if((v||h>0)&&v*v+h*h<=radius)freq.push([v,h]);
  }
  if(kernels.length!==36||bytes.length!==size||size*8!==40*bits*freq.length)
    throw Error('Размер фазового кода не совпал');
  let off=0;
  const w=new Float32Array(2010);
  w.set(kernels);
  for(let block=0;block<40;block++){
    const tile=new Float64Array(49);
    for(const [v,h] of freq){
      let index=0;
      for(let j=0;j<bits;j++,off++)index|=((bytes[off>>3]>>(off%8))&1)<<j;
      const phase=index*(2*Math.PI/2**bits),scale=2/7*(1+v*v+h*h)**(-order/2);
      for(let y=0;y<7;y++)for(let x=0;x<7;x++)
        tile[7*y+x]+=scale*Math.cos(2*Math.PI*(v*y+h*x)/7+phase);
    }
    w.set(tile,40+block*49);
  }
  return w;
}
