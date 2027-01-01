const $=id=>document.getElementById(id);
function route(){
 if(location.hash==='#analyze'){location.replace('https://gnanu-retina-ai.streamlit.app/Predict');return;}
 const page=['results'].includes(location.hash.slice(1))?location.hash.slice(1):'overview';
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
disk.onpointerleave=disk.onpointercancel=()=>{lens.style.opacity=0;$('hint').textContent=matchMedia('(hover:none)').matches?'Touch to inspect':'Hover to inspect'};
if(matchMedia('(hover:none)').matches)$('hint').textContent='Touch to inspect';
function row(to,values){
 const line=$(to).insertRow();
 for(const v of values)line.insertCell().textContent=v;
}
fetch('./bench.json?release=1.0').then(r=>r.json()).then(d=>{
 d.grading.forEach(r=>row('numbers',r));d.lesions.forEach(r=>row('tiny',r));
}).catch(()=>row('numbers',['Cannot load results. Open the comparison CSV.']));

let u=.5,v=.5;
function keyLens(){
 const b=disk.getBoundingClientRect();
 magnify({clientX:b.x+b.width*u,clientY:b.y+b.height*v});
}
disk.onfocus=keyLens;
disk.onblur=disk.onpointerleave;
disk.onkeydown=e=>{
 if(e.key==='Escape'){disk.onblur();return;}
 if(!['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.key))return;
 e.preventDefault();
 u=Math.min(.83,Math.max(.17,u+.06*((e.key==='ArrowRight')-(e.key==='ArrowLeft'))));
 v=Math.min(.83,Math.max(.17,v+.06*((e.key==='ArrowDown')-(e.key==='ArrowUp'))));
 keyLens();
};

fetch('./comparison.json?release=1.0').then(r=>r.json()).then(d=>{
 d.spots.forEach(v=>row('spot50',v));
 for(const [set,rows] of Object.entries(d.grading)){
   for(const v of rows)row('grades50',[set,...v]);
 }
}).catch(()=>row('grades50',['Open the model comparison CSV for results.']));
