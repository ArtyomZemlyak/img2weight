import {point} from './native.mjs';
import {imported,roundEven} from './models.mjs';

// Each source cell contributes its overlap area. The first cell in each
// tile has two half-width regions for b and W[0,0], respectively.
export function fromRaster(q,width,height,format,offset,title,pixels,mime='image/png'){
  const packed=format.startsWith('packed'), blind=format.startsWith('blind');
  const linear=format.endsWith('linear');
  if(format.startsWith('native')){
    const cols=linear?157:67,rows=linear?50:30;
    if(width<cols||height<rows)throw Error('Нужно хотя бы '+cols+' × '+rows+' пикселей');
    const native={width,height,cols,rows,format:mime==='image/png'?'PNG':'JPEG',
      strict:mime==='image/png'&&width===cols&&height===rows};
    const values=new Float32Array(cols*rows),rgb=pixels?new Uint8Array(3*values.length):null;
    for(let i=0;i<values.length;i++){
      const [x,y]=point(native,i),pos=y*width+x;
      const c=Math.floor(i/785),k=i%785;
      values[linear?(k===0?7840+c:c*784+k-1):i]=q[pos]/255;
      if(rgb)rgb.set(pixels.subarray(4*pos,4*pos+3),3*i);
    }
    const shape=linear?{kind:0,n:28,rows:10,pool:0}:{kind:4,n:3,rows:4,pool:4};
    return imported(title,{...shape,center:0,views:1,native,rgb},values);
  }
  const rows=linear?10:blind?4:40;
  const spec={n:blind&&!linear?3:28,rows,kind:linear?0:blind?4:5,pool:blind&&!linear?4:0,
              center:blind?0:offset,views:1};
  if(blind){
    const w=linear?157:67,h=linear?50:30;
    if(width!==w||height!==h)throw Error('Для этого формата нужен PNG '+w+' × '+h);
    const kernelScale=format==='blind-astra-cnn'?40:200;
    return imported(title,spec,Array.from(q,(v,i)=>v/(linear?(i<7840?50:4):(i<40?kernelScale:i<2000?50:10))));
  }
  if(packed && (width!==157||height!==rows*5))throw Error('Для этого формата нужен PNG 157 × '+rows*5);
  if(!packed && (width<140||height<rows/5*28))throw Error('Слишком маленькая карта для выбранной сетки');
  const out=new Float32Array(rows*785);
  function avg(x0,y0,x1,y1){
    let s=0;
    for(let j=Math.floor(y0);j<Math.ceil(y1);j++){
      const dy=Math.min(j+1,y1)-Math.max(j,y0);
      for(let i=Math.floor(x0);i<Math.ceil(x1);i++){
        const dx=Math.min(i+1,x1)-Math.max(i,x0);
        s+=dx*dy*q[j*width+i];
      }
    }
    return roundEven(s/((x1-x0)*(y1-y0)))/255;
  }
  for(let k=0;k<rows;k++)for(let j=0;j<=784;j++){
    const idx=j===0?784*rows+k:k*784+j-1;
    if(packed){out[idx]=q[k*785+j]/255;continue;}
    const pixel=Math.max(0,j-1);
    const x=(k%5)*28+pixel%28,y=Math.floor(k/5)*28+Math.floor(pixel/28);
    const n=28*rows/5;
    out[idx]=avg((x+(j===1?.5:0))*width/140,y*height/n,(x+(j===0?.5:1))*width/140,(y+1)*height/n);
  }
  return imported(title,spec,out);
}

export async function fromImage(file,format,offset){
  if(!file || !['image/png','image/jpeg'].includes(file.type))throw Error('Выберите PNG или JPEG');
  if(!format.startsWith('atlas') && !format.startsWith('native') && file.type!=='image/png')throw Error('Для упакованных весов нужен PNG без потерь');
  const img=await createImageBitmap(file,{colorSpaceConversion:'none'});
  try {
    const {width:w,height:h}=img;
    if(w*h>18000000)throw Error('Слишком большая карта');
    const c=document.createElement('canvas');c.width=w;c.height=h;
    const ctx=c.getContext('2d');ctx.drawImage(img,0,0);
    const pixels=ctx.getImageData(0,0,w,h).data;
    const q=new Int16Array(w*h);
    for(let i=0;i<q.length;i++)q[i]=pixels[4*i]-pixels[4*i+2];
    return fromRaster(q,w,h,format,offset,file.name.slice(0,65),pixels,file.type);
  } finally {img.close();}
}
