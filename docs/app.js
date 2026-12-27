const $=id=>document.getElementById(id);
const grades=['No DR','Mild DR','Moderate DR','Severe DR','Proliferative DR'];
const names=['Consensus','Mild review'];
function route(){
 const page=['analyze','results'].includes(location.hash.slice(1))?location.hash.slice(1):'overview';
 document.querySelectorAll('main section').forEach(s=>s.hidden=s.id!==page);
 document.querySelectorAll('nav a').forEach(a=>a.hash==='#'+page?a.setAttribute('aria-current','page'):a.removeAttribute('aria-current'));
 window.scrollTo(0,0);
}
window.addEventListener('hashchange',route);route();
const disk=$('fundus'),lens=$('lens'),orbit=disk.parentElement;
const reduce=matchMedia('(prefers-reduced-motion: reduce)');
document.addEventListener('pointermove',e=>{
 if(!$('overview').hidden&&!reduce.matches&&e.pointerType==='mouse'){
   orbit.style.setProperty('--x',(e.clientX/innerWidth-.5)*22+'px');
   orbit.style.setProperty('--y',(e.clientY/innerHeight-.5)*18+'px');
 }
});
function magnify(e){
 const b=disk.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top,w=b.width;
 const z=2.1;
 lens.style.left=x+'px';lens.style.top=y+'px';
 lens.style.backgroundSize=2.26*w*z+'px auto';
 const px=(w-w*2.26)*.775,py=(w-w*2.26*941/1672)*.49;
 lens.style.backgroundPosition=(w*.17+(px-x)*z)+'px '+(w*.17+(py-y)*z)+'px';
 lens.style.opacity=1;$('hint').textContent='2.1× detail';
}
disk.onpointermove=disk.onpointerdown=magnify;
disk.onpointerleave=disk.onpointercancel=()=>{lens.style.opacity=0;$('hint').textContent='Hover to inspect'};
if(matchMedia('(hover:none)').matches)$('hint').textContent='Touch to inspect';
function row(to,values){
 const line=$(to).insertRow();
 for(const v of values)line.insertCell().textContent=v;
}
fetch('./bench.json').then(r=>r.json()).then(d=>{
 d.grading.forEach(r=>row('numbers',r));d.lesions.forEach(r=>row('tiny',r));
}).catch(()=>row('numbers',['Cannot load results. Open the comparison CSV.']));
let generation=0,photo,enhanced,overlay,report,worker,pack={},center=[.5,.5];
const canvas=$('photo'),ctx=canvas.getContext('2d');
function status(s,err=false){$('status').textContent=s;$('status').classList.toggle('error',err)}
function reset(){
 $('pack').disabled=false;generation++;worker?.terminate();worker=null;photo?.close();photo=null;report=null;enhanced=null;overlay=null;
 $('image').value='';canvas.width=0;canvas.hidden=$('tools').hidden=$('prediction').hidden=true;
 $('placeholder').hidden=false;$('bars').replaceChildren();$('details').textContent=$('disagree').textContent='';
 $('layer').options.length=2;$('layer').selectedIndex=0;$('zoom').value=1;center=[.5,.5];
 $('clear').disabled=$('run').disabled=$('spots').disabled=true;status('Choose an image to begin.');
}
$('clear').onclick=reset;
window.addEventListener('pagehide',reset);
$('choose').onclick=()=>$('image').click();
$('image').onchange=e=>choose(e.target.files[0]);
const drop=$('drop');
drop.ondragover=e=>{e.preventDefault();drop.classList.add('over')};
drop.ondragleave=()=>drop.classList.remove('over');
drop.ondrop=e=>{e.preventDefault();drop.classList.remove('over');choose(e.dataTransfer.files[0])};
function raster(w,h=w){const c=document.createElement('canvas');c.width=w;c.height=h;return c}
function pixels(w,h=w){
 const c=raster(w,h),t=c.getContext('2d');
 t.imageSmoothingQuality='high';t.drawImage(photo,0,0,w,h);return t.getImageData(0,0,w,h).data;
}
function draw(){
 if(!photo)return;
 const w=canvas.width,h=canvas.height,z=+$('zoom').value;
 $('factor').textContent=z+'×';
 const left=(w-w/z)*center[0],top=(h-h/z)*center[1];
 function paint(src){const a=src.width/w,b=src.height/h;ctx.drawImage(src,left*a,top*b,a*w/z,b*h/z,0,0,w,h)}
 if($('layer').selectedIndex===1){
   if(!enhanced){
    enhanced=raster(w,h);const t=enhanced.getContext('2d');t.drawImage(photo,0,0,w,h);
    const d=t.getImageData(0,0,w,h);
    for(let i=0;i<d.data.length;i+=4)d.data[i]=d.data[i+1]=d.data[i+2]=(d.data[i+1]-60)*1.6+95;
    t.putImageData(d,0,0);
   }
   paint(enhanced);
 }else{paint(photo);if(overlay&&$('layer').selectedIndex===2)paint(overlay)}
}
$('zoom').oninput=$('layer').onchange=draw;
canvas.onpointermove=e=>{if(+$('zoom').value>1){const b=canvas.getBoundingClientRect();center=[(e.clientX-b.left)/b.width,(e.clientY-b.top)/b.height];draw()}};
async function choose(f){
 if(!f)return;reset();const seq=generation;
 try{
   if(!['image/jpeg','image/png'].includes(f.type)||f.size>20971520)throw Error('Choose a JPEG or PNG no larger than 20 MB.');
   const bitmap=await createImageBitmap(f);
   if(seq!==generation){bitmap.close();return}
   const {width:w,height:h}=bitmap;
   if(Math.min(w,h)<224||w*h>36000000||Math.max(w,h)>12000){bitmap.close();throw Error('Use at least 224 pixels per side, at most 36 megapixels and at most 12,000 pixels per side.')}
   photo=bitmap;
   const scale=Math.min(1,1550/Math.max(w,h));canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
   canvas.hidden=$('tools').hidden=$('clear').disabled=false;$('placeholder').hidden=true;draw();
   let valid=0,sum=0,sq=0;const test=pixels(96);
   for(let i=0;i<test.length;i+=4){
    const g=test[i+1];
    if(test[i]>30&&g>10&&g<225&&test[i]>test[i+2]*1.05){valid++;sum+=g;sq+=g*g}
   }
   if(valid<1900||sq/valid-(sum/valid)**2<40)throw Error('Check the image. There is too little retinal colour or contrast to analyze.');
   $('run').disabled=false;status(w+' × '+h+' pixels · Ready for research analysis.');
 }catch(e){if(seq===generation)status(e.name==='InvalidStateError'?'This image could not be decoded.':e.message,true)}
}
function resetModel(){
 worker?.terminate();worker=null;
 $('prediction').hidden=true;report=null;overlay=null;
 $('layer').options.length=2;$('layer').selectedIndex=0;
 if(photo)draw();
}
$('pack').onchange=e=>{
 const next={};for(const f of e.target.files)if(['grade.onnx','detail.onnx'].includes(f.name))next[f.name]=f;
 resetModel();pack={...pack,...next};status('Selected '+Object.keys(pack).length+' local model file(s). Run again to verify.');
};
function start(kind){
 if(!photo)return;
 const seq=generation;
 if(!worker)worker=new Worker('./inference.js',{type:'module'});
 function finish(){
  $('pack').disabled=false;$('run').disabled=false;$('spots').disabled=!report||Math.min(photo.width,photo.height)<768;
 }
 worker.onerror=()=>{if(seq!==generation)return;finish();status('Could not start local inference. Use a current browser with WebAssembly support.',true);worker.terminate();worker=null};
 worker.onmessage=({data})=>{
   if(seq!==generation)return;
   if(data.progress){status(data.progress);return}
   finish();
   if(data.error){if(data.pack)$('loadbox').hidden=false;status(data.error,true);return}
   if(data.scores)renderScores(data.scores);
   else{
    overlay=raster(1536,1024);
    overlay.getContext('2d').putImageData(new ImageData(data.mask,1536,1024),0,0);
    if($('layer').options.length<3)$('layer').add(new Option('Red spot preview'));
    $('layer').selectedIndex=2;draw();$('details').textContent='Cyan shows possible microaneurysms. Gold shows possible haemorrhages. This single-view preview can miss lesions and mark vessels. It does not change the grade.';
    status('Preview ready. Use the layer menu to compare with the original.');
   }
 };
 $('pack').disabled=$('run').disabled=$('spots').disabled=true;
 status('Loading verified model files on this device…');
 if(kind==='grade'){
   report=null;$('prediction').hidden=true;
   const c=raster(224),t=c.getContext('2d'),scale=224/Math.max(photo.width,photo.height);
   const w=Math.floor(photo.width*scale),h=Math.floor(photo.height*scale);
   t.imageSmoothingQuality='high';t.drawImage(photo,Math.floor((224-w)/2),Math.floor((224-h)/2),w,h);
   worker.postMessage({kind,pack,input:t.getImageData(0,0,224,224).data});
 }else worker.postMessage({kind,pack,input:pixels(1536,1024)});
}
$('run').onclick=()=>start('grade');$('spots').onclick=()=>start('detail');
function renderScores(data){
 if(data.length!==11||data.some(x=>!Number.isFinite(x)||x<0||x>1)||data[10]<.7){
   status('Image withheld. The fundus check did not pass. Choose another photograph.',true);return;
 }
 const top=[];$('prediction').hidden=false;$('bars').replaceChildren();
 report={version:'3.1',researchOnly:true,classes:grades};
 for(let i=0;i<2;i++){
  const scores=data.slice(i*5,i*5+5);report[names[i]]=scores;
  const j=scores.indexOf(Math.max(...scores));top.push(j);
  const title=document.createElement('h3');title.textContent=names[i]+' · '+grades[j];$('bars').append(title);
  scores.forEach((s,k)=>{
   const el=document.createElement('div');el.className='row';
   const bar=document.createElement('div');bar.className='bar';
   const fill=document.createElement('b');fill.style.width=s*100+'%';bar.append(fill);
   el.append(grades[k],bar,(s*100).toFixed(1)+'%');$('bars').append(el);
  });
 }
 $('disagree').textContent=(top[0]!==top[1]?'The models disagree. ':'')+'These scores are experimental. Independent review is required even for a No DR result.';
 $('spots').disabled=Math.min(photo.width,photo.height)<768;
 $('details').textContent=$('spots').disabled?'Red spot preview requires at least 768 pixels per side.':'';
 status('Comparison complete · Review both sets of scores.');
}
$('save').onclick=()=>{
 if(!report)return;
 const a=document.createElement('a');a.download='retinaai-research-scores.json';
 a.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
