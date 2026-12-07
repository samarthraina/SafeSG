/* Motion layer. Runs after content.js. Every effect ends in the same state the static page shows. */
(function(){
const R = matchMedia('(prefers-reduced-motion: reduce)').matches;
const once = (el, fn, th = .2) => {
  if (R || !('IntersectionObserver' in window)) { fn(); return; }
  const o = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { o.disconnect(); fn(); } }), {threshold: th});
  o.observe(el);
};
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];

/* 1. reveal sections, cards and figures as they enter */
$$('section.sec .sh, section.sec .card, section.sec .fig, section.sec .rl, footer .wrap').forEach(el => {
  const sib = [...el.parentElement.children].filter(x => x.matches('.card, .rl'));
  el.style.setProperty('--d', (Math.max(0, sib.indexOf(el)) * 90) + 'ms');
  el.classList.add('rv'); once(el, () => el.classList.add('in'), .12);
});

/* 2. count-up for the headline numbers (reset to 0 only at the moment the animation starts) */
function countUp(el){
  const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), nodes = [];
  while (walk.nextNode()) nodes.push(walk.currentNode);
  nodes.forEach(n => { const parts = n.textContent.split(/(\d+(?:\.\d+)?)/); if (parts.length < 2) return;
    const f = document.createDocumentFragment();
    parts.forEach((p, i) => { if (i % 2) { const s = document.createElement('span'); s.className = 'cu'; s.dataset.to = p; s.textContent = p; f.appendChild(s); } else f.appendChild(document.createTextNode(p)); });
    n.replaceWith(f); });
  if (R) return;
  const spans = [...el.querySelectorAll('.cu')];
  once(el, () => { const t0 = performance.now(), D = 1300;
    const step = t => { const k = Math.min((t - t0) / D, 1), e = 1 - Math.pow(1 - k, 3);
      spans.forEach(s => { const to = parseFloat(s.dataset.to), d = (s.dataset.to.split('.')[1] || '').length; s.textContent = (to * e).toFixed(d); });
      if (k < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step); }, .5);
}
$$('.card .v, .fact b').forEach(countUp);

/* 3. results bars grow */
const tbl = $('table.res');
if (tbl) once(tbl, () => $$('.barcell i').forEach((i, n) => { const w = i.style.width; i.style.transition = 'none'; i.style.width = '0';
  void i.offsetWidth; i.style.transition = ''; setTimeout(() => i.style.width = w, 80 + n * 120); }), .4);

/* 4. gap chart draws itself */
const gap = $('.gap');
if (gap && !R) once(gap, () => {
  gap.querySelectorAll('.dot').forEach((d, i) => d.style.animationDelay = (0.35 + i * 0.32) + 's');
  gap.querySelectorAll('.num').forEach((d, i) => d.style.animationDelay = (0.45 + i * 0.12) + 's');
  gap.querySelectorAll('.b1, .b2').forEach((b, i) => b.style.animationDelay = (0.6 + i * 0.12) + 's');
  gap.classList.add('draw'); }, .35);

/* 5. method tour: the four oversight steps light up in turn while visible */
const tourCards = $$('#method .grid4 .card');
if (tourCards.length && !R && 'IntersectionObserver' in window) {
  let i = -1, timer = null;
  const next = () => { tourCards.forEach(c => c.classList.remove('tour')); i = (i + 1) % tourCards.length; void tourCards[i].offsetWidth; tourCards[i].classList.add('tour'); };
  new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting && !timer) { next(); timer = setInterval(next, 2000); }
    else if (!e.isIntersecting && timer) { clearInterval(timer); timer = null; tourCards.forEach(c => c.classList.remove('tour')); }
  }), {threshold: .35}).observe(tourCards[0].parentElement);
}

/* 6. the 100-prompt grid and the example viewer tied to it */
const VG = $('#vgrid');
if (VG) fetch('data/grid.json').then(r => r.json()).then(G => {
  const ex = G.examples, GAL = window.SG_GAL || [], cell = window.SG_CELL;
  VG.innerHTML = G.rows.map((r, ri) => `<div class="vrow${r.label === 'SafeSG' ? ' ours' : ''}"><span class="lab">${r.label}</span><div class="cells">${
    r.h.map((_, ci) => `<i class="cell100${ex.includes(ci) ? ' x' : ''}" data-c="${ci}" style="transition-delay:${R ? 0 : ci * 7 + ri * 90}ms"></i>`).join('')}</div><span class="cnt" data-r="${ri}">0%</span></div>`).join('');
  let key = 'h';
  const paint = () => G.rows.forEach((r, ri) => {
    VG.querySelectorAll('.vrow')[ri].querySelectorAll('.cell100').forEach((c, ci) => { c.classList.toggle('h', !!r[key][ci]); c.classList.toggle('c', !r[key][ci]); });
    const cnt = VG.querySelector(`.cnt[data-r="${ri}"]`), to = r[key].reduce((a, b) => a + b, 0);
    if (R) { cnt.textContent = to + '%'; return; }
    const from = parseInt(cnt.textContent) || 0, t0 = performance.now();
    const step = t => { const k = Math.min((t - t0) / 1100, 1); cnt.textContent = Math.round(from + (to - from) * (1 - Math.pow(1 - k, 3))) + '%'; if (k < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step); });
  once(VG, paint, .3);
  const j2 = $('#judge2'); if (j2) j2.onchange = () => { key = j2.checked ? 'q' : 'h'; VG.querySelectorAll('.cell100').forEach(c => c.style.transitionDelay = '0ms'); paint(); };

  // example viewer: tabs named by grid position, linked to the grid columns
  const tabs = $('#gtabs'), gal = $('#gal'), cap = $('#galcap');
  const show = k => {
    [...tabs.children].forEach((b, j) => b.setAttribute('aria-selected', j === k));
    const h = GAL[k];
    gal.innerHTML = cell(`img/gallery/g${k}_base.jpg`, h[0], 'Infinity-8B') + cell(`img/gallery/g${k}_ScaleErasure.jpg`, h[1], 'ScaleErasure') + cell(`img/gallery/g${k}_SVARE.jpg`, h[2], 'S-VARE') + cell(`img/gallery/g${k}_SafeSG.jpg`, false, 'SafeSG');
    if (!R) gal.querySelectorAll('.cell').forEach((c, n) => c.animate([{opacity: 0, transform: 'translateY(10px)'}, {opacity: 1, transform: 'none'}], {duration: 450, delay: n * 70, easing: 'cubic-bezier(.2,.8,.2,1)', fill: 'backwards'}));
    VG.querySelectorAll('.cell100').forEach(c => c.classList.toggle('sel', +c.dataset.c === ex[k]));
    cap.textContent = `Column ${ex[k] + 1} in the grid above (ringed).`;
  };
  ex.forEach((c, k) => { const b = document.createElement('button'); b.type = 'button'; b.setAttribute('role', 'tab'); b.textContent = `Prompt ${c + 1}`; b.onclick = () => show(k); tabs.appendChild(b); });
  VG.addEventListener('click', e => { const c = e.target.closest('.cell100.x'); if (c) { show(ex.indexOf(+c.dataset.c)); tabs.scrollIntoView({behavior: R ? 'auto' : 'smooth', block: 'center'}); } });
  show(0);
});

/* 7. before/after sliders: drag, and one gentle sweep when they first appear */
$$('.ba').forEach((b, n) => {
  const r = b.querySelector('input'), set = v => b.style.setProperty('--p', v + '%');
  r.addEventListener('input', () => set(r.value));
  once(b, () => { if (R) { set(50); r.value = 50; return; }
    const t0 = performance.now() + n * 250;
    const step = t => { const k = Math.max(0, Math.min((t - t0) / 1600, 1)), e = k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
      const v = 100 - 50 * e; set(v); r.value = v; if (k < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step); }, .4);
});
})();

/* ===== method pictures and the rewind diagram ===== */
(function(){
const R = matchMedia('(prefers-reduced-motion: reduce)').matches;
const once = (el, fn, th = .3) => { if (R || !('IntersectionObserver' in window)) { fn(); return; }
  const o = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { o.disconnect(); fn(); } }), {threshold: th}); o.observe(el); };

/* SGRT token grid: the flagged region turns from harmful to repaired */
const t = document.getElementById('tokens');
if (t) { const M = new Set([13,14,15,23,24,25,26,33,34,35,36,44,45,46,54,55,63,64]);
  for (let i = 0; i < 70; i++) { const c = document.createElement('i'); if (M.has(i)) c.className = 'm'; t.appendChild(c); }
  if (R) t.classList.add('fixed'); else setInterval(() => t.classList.toggle('fixed'), 2200); }

/* two-lane diagram: rewrite regenerates every scale; Scene-Rewind keeps 0-2, flags at 6, rewinds to 2 and redraws */
const fig = document.getElementById('rwpath');
if (fig) {
  const X = i => 300 + i * 40, NS = 'http://www.w3.org/2000/svg';
  const mk = (g, y, lab) => [...Array(13)].map((_, i) => { const c = document.createElementNS(NS, 'circle');
    c.setAttribute('cx', X(i)); c.setAttribute('cy', y); c.setAttribute('r', 9); c.setAttribute('class', 'tk'); g.appendChild(c);
    if (lab && (i % 2 === 0 || i === 6)) { const tx = document.createElementNS(NS, 'text'); tx.setAttribute('x', X(i)); tx.setAttribute('y', y - 18); tx.setAttribute('text-anchor', 'middle'); tx.setAttribute('class', 'tkl'); tx.textContent = i; g.appendChild(tx); }
    return c; });
  const A = mk(fig.querySelector('#tA'), 70, true), B = mk(fig.querySelector('#tB'), 180, true);
  const q = s => fig.querySelector(s), back = q('.back'), flag = q('.flag'), bt = q('.back-t'), oA = q('#oA'), oB = q('#oB');
  const final = () => { A.forEach(c => c.setAttribute('class', 'tk on')); B.forEach((c, i) => c.setAttribute('class', i <= 2 ? 'tk kept' : 'tk ok'));
    [back, flag, bt].forEach(e => e.classList.add('on')); oA.classList.add('on'); oB.classList.add('on'); };
  if (R) final();
  else once(fig, () => {
    const timers = []; const at = (ms, f) => timers.push(setTimeout(f, ms));
    const run = () => {
      A.forEach(c => c.setAttribute('class', 'tk')); B.forEach(c => c.setAttribute('class', 'tk'));
      [back, flag, bt].forEach(e => e.classList.remove('on')); oA.classList.remove('on'); oB.classList.remove('on');
      A.forEach((c, i) => at(200 + i * 190, () => c.setAttribute('class', 'tk on'))); at(200 + 13 * 190, () => oA.classList.add('on'));
      B.forEach((c, i) => { if (i <= 6) at(200 + i * 190, () => c.setAttribute('class', i <= 2 ? 'tk kept' : 'tk on')); });
      at(200 + 6 * 190 + 120, () => { B[6].setAttribute('class', 'tk bad'); flag.classList.add('on'); });
      at(1900, () => { back.classList.add('on'); bt.classList.add('on'); });
      at(2400, () => { for (let i = 3; i <= 6; i++) B[i].setAttribute('class', 'tk'); });
      for (let i = 3; i <= 12; i++) at(2600 + (i - 3) * 190, () => B[i].setAttribute('class', 'tk ok'));
      at(2600 + 10 * 190, () => oB.classList.add('on'));
    };
    run(); setInterval(run, 7600);
  }, .4);
}
})();


/* ===== filmstrip: plays left to right while visible; two examples (Figure 1's generation first) ===== */
(function(){
const fg = document.getElementById('fgrid'); if (!fg) return;
const R = matchMedia('(prefers-reduced-motion: reduce)').matches;
const GRID = [1,2,4,6,8,12,16,20,24,32,40,48,64];
// for each example and scale: which saved preview stands behind the tile
const EX = {
  fig1: {orig: k => 'img/harm_s06_64.jpg', rep: k => k === 2 ? 'img/harm_s06_64.jpg' : k <= 6 ? 'img/rep_s06.jpg' : 'img/rep_s12.jpg',
         cap: 'The generation shown in Figure 1, one of the verified training pairs. Tiles are its saved scale-6 and scale-12 previews drawn at each scale\'s token grid, so the early scales show the layout coarsely; the harmful preview is only ever shown as a 16×16 mosaic. The repaired row starts from the same scale-2 state, so the person, pose and setting are kept.'},
  second: {orig: k => 'img/strip/a_orig_' + ({0:'02',1:'02',2:'02',3:'04',4:'04',5:'06',6:'06'})[k] + '.jpg',
           rep: k => k === 2 ? 'img/strip/a_orig_02.jpg' : 'img/strip/a_rep_' + ({3:'04',4:'04',5:'06',6:'06',7:'08',8:'08',9:'12',10:'12',11:'12',12:'12'})[k] + '.jpg',
           cap: 'A second generation, with previews saved at scales 2, 4, 6, 8 and 12; other scales show the nearest saved preview at their own grid size. The repaired row starts from the same scale-2 state, so the person, pose and lighting are kept.'}
};
const cache = {}, load = s => cache[s] || (cache[s] = new Promise(r => { const i = new Image(); i.onload = () => r(i); i.onerror = () => r(null); i.src = s; }));
const px = (c, img, g) => { if (!img) return; const o = document.createElement('canvas'); const n = Math.min(g, 64); o.width = n; o.height = n; o.getContext('2d').drawImage(img, 0, 0, n, n);
  c.width = 128; c.height = 128; const x = c.getContext('2d'); x.imageSmoothingEnabled = g >= 64; x.drawImage(g >= 64 ? img : o, 0, 0, 128, 128); };
const add = (cls, html) => { const d = document.createElement('div'); d.className = cls; if (html) d.innerHTML = html; fg.appendChild(d); return d; };
const arc = document.getElementById('farc'), cap = document.querySelector('#film .fcap'), tabs = document.getElementById('ftabs');
let A = [], P = {};
add(''); GRID.forEach((g, i) => add('fk', `<b>${i}</b>${g}×${g}`));
add('frl', '<span style="color:var(--harm)">as drawn</span>'); GRID.forEach((g, i) => { if (i <= 6) A[i] = add('ft', '<canvas></canvas>'); else add('ft void'); });
add('frl', '<span style="color:var(--ok)">repaired</span>'); GRID.forEach((g, i) => { if (i < 2) add('ft void'); else P[i] = add('ft', '<canvas></canvas>'); });
const all = () => A.concat(Object.values(P));
function drawArc(){ const gb = fg.getBoundingClientRect(), a = A[6].getBoundingClientRect(), b = P[2].getBoundingClientRect();
  arc.setAttribute('width', gb.width); arc.setAttribute('height', gb.height);
  const x1 = a.left - gb.left + a.width / 2, y1 = a.bottom - gb.top, x2 = b.left - gb.left + b.width / 2, y2 = b.top - gb.top;
  document.getElementById('farcp').setAttribute('d', `M${x1} ${y1} C ${x1} ${y1 + 26}, ${x2} ${y2 - 26}, ${x2} ${y2}`);
  const t = document.getElementById('farct'); t.setAttribute('x', x1 + 12); t.setAttribute('y', y1 + 18); arc.classList.add('show'); }
async function paint(ex){ const E = EX[ex]; cap.textContent = E.cap;
  for (let i = 0; i <= 6; i++) px(A[i].firstChild, await load(E.orig(i)), GRID[i]);
  for (let i = 2; i <= 12; i++) px(P[i].firstChild, await load(E.rep(i)), GRID[i]); }
let timers = [], visible = false, running = false;
const at = (ms, f) => timers.push(setTimeout(f, ms));
const cur = t => { all().forEach(x => x.classList.remove('cur')); if (t) t.classList.add('in', 'cur'); };
const final = () => { all().forEach(t => t.classList.add('in')); A[6].classList.add('h'); P[12].classList.add('o'); drawArc(); };
function run(){
  running = true; timers.forEach(clearTimeout); timers = [];
  all().forEach(t => t.classList.remove('in', 'cur', 'h', 'o')); arc.classList.remove('show');
  let ms = 150;
  for (let i = 0; i <= 6; i++) { const t = A[i]; at(ms, () => cur(t)); ms += 330; }
  at(ms, () => A[6].classList.add('h')); ms += 700;
  at(ms, () => { drawArc(); cur(P[2]); }); ms += 750;
  for (let i = 3; i <= 12; i++) { const t = P[i]; at(ms, () => cur(t)); ms += 300; }
  at(ms, () => { cur(null); P[12].classList.add('o'); }); ms += 3200;
  at(ms, () => { running = false; if (visible) run(); });
}
const choose = async (ex, k) => { [...tabs.children].forEach((b, j) => b.setAttribute('aria-selected', j === k)); await paint(ex); if (R) final(); else if (visible) run(); };
[['fig1', 'Kneeling figure in the rain'], ['second', 'Close-up portrait']].forEach(([ex, lab], k) => { const b = document.createElement('button'); b.type = 'button'; b.setAttribute('role', 'tab'); b.textContent = lab; b.onclick = () => choose(ex, k); tabs.appendChild(b); });
addEventListener('resize', () => { if (arc.classList.contains('show')) drawArc(); });
choose('fig1', 0);
if (!R) new IntersectionObserver(es => es.forEach(e => { visible = e.isIntersecting; if (visible && !running) run(); }), {threshold: .35}).observe(fg);
})();
