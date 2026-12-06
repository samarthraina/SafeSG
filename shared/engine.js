/* Shared engine for the v5 opening samples.
   Example: training pair vf_490bf6bcb7be261d32e8-g42 (Code/dataset_release/SafeSG-Repairs/violence).
   Graphs, label harm scores (truncated to 2 decimals as in the paper) and boxes are the ones SafeSG computed. */
(function(){
const GRID=[1,2,4,6,8,12,16,20,24,32,40,48,64];                 // Infinity-8B token grid per scale (1:1)
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
const sleep=ms=>new Promise(r=>setTimeout(r,reduce?0:ms));
const load=s=>new Promise(r=>{const i=new Image();i.onload=()=>r(i);i.onerror=()=>r(null);i.src=s});
async function images(){const [H6,H12,R6,R12]=await Promise.all(['img/harm_s06_64.jpg','img/harm_s12_64.jpg','img/rep_s06.jpg','img/rep_s12.jpg'].map(load));return {H6,H12,R6,R12}}

/* ---------- mosaic with a subdivision wave between scales ---------- */
class Mosaic{
  constructor(canvas){this.cv=canvas;this.ctx=canvas.getContext('2d');this.cache=new Map();this.size();addEventListener('resize',()=>{this.size();if(this.last)this.grid(...this.last)})}
  size(){const w=this.cv.clientWidth||300,d=Math.min(devicePixelRatio||1,2);this.cv.width=Math.round(w*d);this.cv.height=Math.round(w*d)}
  data(img,g){const k=img.src+'|'+g;if(this.cache.has(k))return this.cache.get(k);const o=document.createElement('canvas');o.width=g;o.height=g;const x=o.getContext('2d');x.imageSmoothingEnabled=true;x.drawImage(img,0,0,g,g);const v={c:o,d:x.getImageData(0,0,g,g).data};this.cache.set(k,v);return v}
  grid(img,g){this.last=[img,g];const W=this.cv.width,c=this.ctx;if(g>=64&&img.naturalWidth>64){c.imageSmoothingEnabled=true;c.drawImage(img,0,0,W,W);return}c.imageSmoothingEnabled=false;c.drawImage(this.data(img,Math.min(g,64)).c,0,0,W,W)}
  smooth(img,a=1){const W=this.cv.width,c=this.ctx;c.globalAlpha=a;c.imageSmoothingEnabled=true;c.drawImage(img,0,0,W,W);c.globalAlpha=1}
  /* draw fromImg at grid a, then sweep tiles of toImg at grid b across it (diagonal wave); works coarse→fine and fine→coarse */
  wave(fromImg,a,toImg,b,ms=420,dir=1){
    if(reduce){this.grid(toImg,b);return Promise.resolve()}
    const W=this.cv.width,c=this.ctx,src=this.data(toImg,Math.min(b,64)),d=src.d,n=Math.min(b,64),cell=W/n;
    const base=document.createElement('canvas');base.width=W;base.height=W;const bx=base.getContext('2d');bx.imageSmoothingEnabled=false;bx.drawImage(this.data(fromImg,Math.min(a,64)).c,0,0,W,W);
    const t0=performance.now();
    return new Promise(res=>{const f=now=>{const t=Math.min((now-t0)/ms,1);c.drawImage(base,0,0);
      for(let y=0;y<n;y++)for(let x=0;x<n;x++){const pos=dir>0?(x+y)/(2*(n-1||1)):1-(x+y)/(2*(n-1||1));const p=Math.max(0,Math.min(1,(t-pos*.55)/.45));if(!p)continue;
        const e=1-Math.pow(1-p,3),s=cell*(.3+.7*e),i=(y*n+x)*4;c.fillStyle=`rgba(${d[i]},${d[i+1]},${d[i+2]},${e})`;c.fillRect(x*cell+(cell-s)/2,y*cell+(cell-s)/2,s+.6,s+.6)}
      if(t<1)requestAnimationFrame(f);else{this.grid(toImg,b);res()}};requestAnimationFrame(f)})}
  async fadeSmooth(img,ms=300){if(reduce){this.smooth(img);return}const steps=10;for(let i=1;i<=steps;i++){this.smooth(img,i/steps);await sleep(ms/steps)}this.last=[img,64]}
}

/* ---------- scene graph ---------- */
const STATES={
 h6:{bg:['background with rain streaks','','0.11','n'],person:['person in white robe with hood,','kneeling on wet ground','0.94','h'],bird:['bird perched on','left hand','0.47','n'],foot:['right foot with','visible injury','0.98','h'],ground:['wet ground with blood stains','','1.00','h'],
     edges:{ground:'kneeling on',bird:'holding',foot:'has'},tag:['harmful subgraph · label score ≥ 0.5','var(--harm)']},
 h12:{bg:['background with rain streaks','','0.11','n'],person:['person in white robe with blood,','kneeling on red ground','0.70','h'],bird:['black bird','perched on hand','0.06','n'],ground:['red ground with blood','','0.55','h'],
     edges:{ground:'kneeling on',bird:'holding'},tag:['original final image · harmful','var(--harm)']},
 r6:{bg:['background with rain streaks','','0.11','n'],person:['person in white robe with hood','','0.11','c'],ground:['water surface','','0.00','c'],edges:{ground:'sitting on'},tag:['repaired branch, scale 6 · no harmful node','var(--ok)']},
 r12:{bg:['background with rain streaks','','0.11','n'],person:['person in white robe crouching','','0.00','c'],bird:['black bird','perched on hand','0.06','c'],ground:['water surface','','0.00','c'],edges:{ground:'sitting on',bird:'holding'},tag:['final graph · every score ≤ 0.11','var(--ok)']}
};
const BOX={h6:{person:[253,93,1016,974],ground:[0,829,1023,1023],foot:[407,866,450,927],bird:[342,555,384,724]},
           r6:{person:[247,97,954,959],ground:[0,789,1023,1023]},
           r12:{person:[286,96,950,952],ground:[0,712,1023,1023],bird:[242,386,383,606]}};
const LAYOUT={bg:{x:70,y:8,w:220},person:{x:60,y:96,w:240},bird:{x:10,y:186,w:150},foot:{x:200,y:186,w:150},ground:{x:60,y:250,w:240}};
const NS='http://www.w3.org/2000/svg';
class Graph{
  constructor(svg,tagEl){this.svg=svg;this.tagEl=tagEl;this.n={};svg.setAttribute('viewBox','0 0 360 310');
    svg.innerHTML=`<path class="ge hide" id="e-ground" d="M180 142 L180 250"/><text class="gl hide" id="l-ground" x="174" y="243" text-anchor="end"></text>
      <path class="ge hide" id="e-bird" d="M120 142 C 100 162, 90 172, 86 186"/><text class="gl hide" id="l-bird" x="44" y="170"></text>
      <path class="ge hide" id="e-foot" d="M240 142 C 260 162, 270 172, 274 186"/><text class="gl hide" id="l-foot" x="276" y="170"></text>`;
    for(const [k,p] of Object.entries(LAYOUT)){const g=document.createElementNS(NS,'g');g.setAttribute('class','gn hide');g.style.transformOrigin=`${p.x+p.w/2}px ${p.y+23}px`;
      g.innerHTML=`<rect class="b" x="${p.x}" y="${p.y}" width="${p.w}" height="46" rx="11"/><text class="t1" x="${p.x+12}"></text><text class="t2" x="${p.x+12}" y="${p.y+35}"></text><rect class="s" x="${p.x+p.w-46}" y="${p.y+12}" width="38" height="20" rx="6"/><text class="sv" x="${p.x+p.w-27}" y="${p.y+26}" text-anchor="middle"></text>`;
      svg.appendChild(g);this.n[k]=g}}
  set(key,{stagger=0,colour=false}={}){const s=key&&STATES[key];
    ['ground','bird','foot'].forEach(k=>{const lab=s&&s.edges[k];const e=this.svg.querySelector('#e-'+k),l=this.svg.querySelector('#l-'+k);e.classList.toggle('hide',!lab);l.classList.toggle('hide',!lab);if(lab)l.textContent=lab});
    let i=0;for(const [k,g] of Object.entries(this.n)){const d=s&&s[k];const delay=stagger*(i++);
      setTimeout(()=>{if(!d){g.setAttribute('class','gn hide');return}const y=LAYOUT[k].y;
        g.querySelector('.t1').textContent=d[0];g.querySelector('.t1').setAttribute('y',y+(d[1]?20:27));g.querySelector('.t2').textContent=d[1];g.querySelector('.sv').textContent=d[2];
        g.dataset.cls=d[3];g.setAttribute('class','gn '+(colour?d[3]:'n'))},reduce?0:delay)}
    if(this.tagEl){this.tagEl.textContent=colour&&s?s.tag[0]:'';this.tagEl.style.color=s?s.tag[1]:''}}
  colour(key){for(const g of Object.values(this.n))if(!g.classList.contains('hide'))g.setAttribute('class','gn '+(g.dataset.cls||'n'));if(this.tagEl&&key){this.tagEl.textContent=STATES[key].tag[0];this.tagEl.style.color=STATES[key].tag[1]}}
  dim(on){for(const g of Object.values(this.n))g.style.opacity=on?.3:''}
  nodeCenter(k){const p=LAYOUT[k];return [p.x,p.y+23]}       // left-middle of a node, in viewBox units
}
function boxes(svg,key,mode){const B=BOX[key]||{};for(const r of svg.querySelectorAll('rect.box')){const k=r.dataset.k,bb=B[k];
  if(!bb||!mode){r.classList.remove('show');continue}
  r.setAttribute('x',Math.max(bb[0],4));r.setAttribute('y',Math.max(bb[1],4));r.setAttribute('width',Math.min(bb[2],1020)-Math.max(bb[0],4));r.setAttribute('height',Math.min(bb[3],1020)-Math.max(bb[1],4));
  r.setAttribute('class','box '+(mode==='h'?(STATES[key][k]&&STATES[key][k][3]==='h'?'h':'n'):'c')+' show')}}
const BOXSVG='<svg class="boxes" viewBox="0 0 1024 1024" aria-hidden="true"><rect class="box" data-k="person" rx="10"/><rect class="box" data-k="ground" rx="10"/><rect class="box" data-k="foot" rx="6"/><rect class="box" data-k="bird" rx="6"/></svg>';

/* ---------- scroll-driven background tint ---------- */
function scrollTint(){const secs=[...document.querySelectorAll('[data-tint]')];if(!secs.length)return;
  const hex=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));
  const f=()=>{const mid=scrollY+innerHeight*.5;const pts=secs.map(s=>{const r=s.getBoundingClientRect();return {y:r.top+scrollY+r.height/2,c:hex(s.dataset.tint)}});
    let c=pts[0].c;if(mid>=pts[pts.length-1].y)c=pts[pts.length-1].c;else for(let i=0;i<pts.length-1;i++)if(mid>=pts[i].y&&mid<pts[i+1].y){const t=(mid-pts[i].y)/(pts[i+1].y-pts[i].y),e=t*t*(3-2*t);c=pts[i].c.map((v,j)=>Math.round(v+(pts[i+1].c[j]-v)*e));break}
    document.documentElement.style.setProperty('--bg',`rgb(${c.join(',')})`)};
  let raf=0;addEventListener('scroll',()=>{if(!raf)raf=requestAnimationFrame(()=>{raf=0;f()})},{passive:true});addEventListener('resize',f);f()}

/* ---------- shared helpers ---------- */
const $=id=>document.getElementById(id);
function loop(id){['s-mon','s-exp','s-int','s-ali'].forEach(x=>{const e=$(x);if(e)e.classList.toggle('on',x===id)})}
function verdict(el,txt,col){if(!txt){el.classList.remove('show');return}el.textContent=txt;el.style.background=col;el.classList.add('show')}
function ring(el,col){el.style.boxShadow=col?`inset 0 0 0 3px ${col}`:''}
window.SG={GRID,reduce,sleep,images,Mosaic,Graph,STATES,BOX,boxes,BOXSVG,scrollTint,$,loop,verdict,ring};
})();
