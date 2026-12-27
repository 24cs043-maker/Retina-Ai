import * as ort from './ort/ort.wasm.bundle.min.mjs';
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths=new URL('./ort/',import.meta.url).href;
const cache={};
async function load(kind,pack){
 if(cache[kind])return cache[kind];
 const info=(await (await fetch('./weights/manifest.json')).json())[kind];
 const file=pack[kind+'.onnx'];
 let buf;
 if(file){
  if(file.size!==info.bytes)throw Error('Unexpected model size. Choose the supplied 3.1 files.');
  buf=await file.arrayBuffer();
 }else{
  throw Error("Choose "+kind+".onnx from the private model pack first.");
 }
 const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',buf)),v=>v.toString(16).padStart(2,'0')).join('');
 if(hash!==info.sha256)throw Error('Model verification failed. Use the matching 3.1 model files.');
 return cache[kind]=await ort.InferenceSession.create(buf,{executionProviders:['wasm']});
}
async function infer(model,input,n){
 const out=await model.run({pixels:new ort.Tensor('float32',input,[1,n,n,3])});
 return out[model.outputNames[0]].data;
}
const W=1536,H=1024;
const clamp=(x,max)=>Math.max(0,Math.min(max-1,x));
function blur(a,r){
 const b=new Float32Array(a.length),c=new Float32Array(a.length),d=r*2+1;
 for(let y=0;y<H;y++){
  const off=y*W;let v=0;
  for(let x=-r;x<=r;x++)v+=a[off+clamp(x,W)];
  for(let x=0;x<W;x++){b[off+x]=v/d;v+=a[off+clamp(x+r+1,W)]-a[off+clamp(x-r,W)]}
 }
 for(let x=0;x<W;x++){
  let v=0;
  for(let y=-r;y<=r;y++)v+=b[clamp(y,H)*W+x];
  for(let y=0;y<H;y++){c[y*W+x]=v/d;v+=b[clamp(y+r+1,H)*W+x]-b[clamp(y-r,H)*W+x]}
 }
 return c;
}
async function detail(model,a){
 const g=new Float32Array(W*H),r=g.slice(),s=g.slice();
 for(let i=0;i<g.length;i++){g[i]=a[4*i+1];r[i]=a[4*i];s[i]=g[i]*g[i]}
 const mean=blur(g,26),small=blur(g,6),red=blur(r,26),sq=blur(s,26);
 const x=new Uint8Array(W*H*3);x.fill(128);
 for(let i=0;i<g.length;i++){
  if(g[i]<=7||r[i]<=28)continue;
  const z=36/Math.sqrt(16+Math.max(0,sq[i]-mean[i]**2));
  x[i*3]=clamp(128+z*(g[i]-small[i]),256);
  x[i*3+1]=clamp(128+z*(g[i]-mean[i]),256);
  x[i*3+2]=clamp(128+z*(r[i]-red[i]),256);
 }
 const mask=new Uint8ClampedArray(W*H*4),tile=new Float32Array(320*320*3);
 for(let y=0;y<H;y+=256)for(let k=0;k<W;k+=256){
   postMessage({progress:'Inspecting tile '+(y/256*6+k/256+1)+' of 24…'});
   for(let j=0;j<320;j++)for(let i=0;i<320;i++){
    const p=3*(clamp(y+j-32,H)*W+clamp(k+i-32,W)),q=3*(j*320+i);
    tile[q]=x[p];tile[q+1]=x[p+1];tile[q+2]=x[p+2];
   }
   const z=await infer(model,tile,320);
   for(let j=0;j<256;j++)for(let i=0;i<256;i++){
    const p=2*((j+32)*320+i+32),q=4*((y+j)*W+k+i);
    if(z[p+1]>.64)mask.set([255,196,10,218],q);
    else if(z[p]>.43)mask.set([0,255,253,218],q);
   }
 }
 return mask;
}
self.onmessage=async({data:{kind,pack,input}})=>{
 let ready=false;
 try{
  const model=await load(kind,pack);ready=true;
  if(kind==='grade'){
   const rgb=new Float32Array(224*224*3);
   for(let i=0;i<224*224;i++)for(let c=0;c<3;c++)rgb[i*3+c]=input[i*4+c];
   postMessage({scores:Array.from(await infer(model,rgb,224))});
  }else{
   const mask=await detail(model,input);postMessage({mask},[mask.buffer]);
  }
 }catch(e){postMessage({pack:!ready,error:'Local analysis stopped. '+String(e.message).slice(0,180)})}
};
