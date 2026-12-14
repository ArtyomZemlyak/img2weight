import {Network, sample, argmax, moduleFile} from './engine.mjs';
onmessage=async({data:{spec,weights,images,labels,limit}})=>{
  try {
    const net=new Network(await moduleFile(), spec, weights);
    const x=new Float32Array(784), predictions=new Uint8Array(limit);
    const matrix=new Uint32Array(100);
    let correct=0, last=performance.now();
    for(let i=0;i<limit;i++){
      const p=argmax(net.predict(sample(images,i,x)));
      correct+=Number(p===labels[i]);
      predictions[i]=p; matrix[labels[i]*10+p]++;
      if(performance.now()-last>130){
        postMessage({correct,done:i+1});last=performance.now();
      }
    }
    postMessage({correct,done:limit,matrix,predictions});
  } catch(e){postMessage({error:e.message});}
};
