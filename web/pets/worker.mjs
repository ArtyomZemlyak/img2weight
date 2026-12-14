import {Pets, compute} from './net.mjs';
self.onmessage=({data:{module,weights,data}})=>{
  const scores=compute(new Pets(module),weights,data,(id,n)=>postMessage({id,n}));
  postMessage({scores});
};
