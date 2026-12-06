/* SafeSG project page v3: shared content. Every number comes from the arXiv version of the paper (v8, 7 Dec 2026).
   A page sets window.SGPAGE = {figs: bool, tints: {...}} before loading this file, and provides #intro and #sections. */
(function(){
const P = window.SGPAGE || {};
const fig = (n, t) => P.figs ? `<b>Figure ${n}.</b> ${t}` : t;
const CODE = 'https://github.com/samarthraina/SafeSG';
const gh = '<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>';
const doc = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6"/></svg>';

/* ---------- nav and hero text ---------- */
document.body.insertAdjacentHTML('afterbegin', `<nav class="nav" aria-label="Sections"><div class="wrap"><a class="brand" href="#top">SafeSG</a><div class="links">
  <a href="#idea">Idea</a><a href="#safety">Safety</a><a href="#method">Method</a><a href="#results">Results</a><a href="#graphs">Scene graphs</a><a href="#examples">Examples</a><a href="#cite">Paper</a></div></div></nav>`);

const intro = document.getElementById('intro');
if (intro) intro.innerHTML = `
  <div class="eyebrow">AI safety · inference-time oversight</div>
  <h1 class="papertitle">SafeSG: Detect <span class="l">Late</span>, Repair <span class="e">Early</span> with Scene Graphs for Safer Next-Scale Autoregressive Image Generation</h1>
  <p class="lede">SafeSG is an oversight loop for image generators. It <b>monitors</b> generation as it happens, <b>explains</b> what is harmful in terms a person can check, <b>intervenes</b> before the harm is final, and <b>aligns</b> the generator on its own verified corrections.</p>
  <div class="authors"><strong>Samarth Raina</strong><sup>1,2,3</sup>, Renjith Prasad Kaippilly Mana<sup>2</sup>, Aayush Ranjan<sup>2,3</sup>, Nasrin Imanpour<sup>2</sup>, Jayin Khanna<sup>2,4</sup>, Suranjana Trivedy<sup>5</sup>, Amitava Das<sup>5</sup>, Amit Sheth<sup>1,2</sup></div>
  <div class="affil"><span><sup>1</sup>Indian AI Research Organisation (IAIRO)</span><span><sup>2</sup>AI Institute, University of South Carolina</span><span><sup>3</sup>IIIT Delhi</span><span><sup>4</sup>Shiv Nadar University</span><span><sup>5</sup>BITS Pilani, Goa Campus</span></div>
  <div class="btns"><a class="btn primary" href="#cite">${doc}Paper <small>arXiv soon</small></a><a class="btn" href="${CODE}">${gh}Code</a><a class="btn" href="#examples">Examples</a><a class="btn" href="#bibtex">BibTeX</a></div>
  <p class="cw"><b>Content warning.</b> This page shows outputs of a safety method for violent and nude content. Harmful images are blurred and nudity is boxed; you can lighten the blur in the examples.</p>`;

/* ---------- gap chart (Section 3.2 of the paper) ---------- */
function gapChart(){
  // panel a: AUROC by preview scale; panel b: % still harmful after rewinding to scale k (Mistral / Qwen)
  const ax = 60, aw = 280, top = 40, h = 190;              // panel a box
  const y = v => top + h - (v - .5) / .5 * h;
  const xs = [2,4,6,8], xa = i => ax + 20 + i * (aw - 40) / 3, au = [.56,.73,.93,.94];
  const pts = au.map((v,i)=>`${xa(i)},${y(v)}`).join(' ');
  const bx = 440, bw = 290, yb = v => top + h - v / 100 * h;
  const bars = [[1,18,12],[2,18,13],[4,86,83],[6,95,94]];
  let s = `<svg viewBox="0 0 760 290" role="img" aria-label="Left: the judge's detection AUROC rises from 0.56 at scale 2 to 0.93 at scale 6. Right: rewinding to scale 4 or 6 leaves 83 to 95 percent of images harmful; rewinding to scale 1 or 2 leaves 12 to 18 percent.">`;
  s += `<text class="ttl" x="${ax}" y="20">(a) Can the judge see the harm?</text><text class="ttl" x="${bx}" y="20">(b) Still harmful after rewinding</text>`;
  [.5,.75,1].forEach(v=>{s+=`<line class="gr" x1="${ax}" x2="${ax+aw}" y1="${y(v)}" y2="${y(v)}"/><text x="${ax-8}" y="${y(v)+4}" text-anchor="end">${v.toFixed(v===1||v===.5?1:2)}</text>`});
  s += `<rect class="vis" x="${(xa(1)+xa(2))/2}" y="${top}" width="${ax+aw-(xa(1)+xa(2))/2}" height="${h}" rx="4"/><text x="${ax+aw-10}" y="${top+h-10}" text-anchor="end">harm visible</text>`;
  s += `<line class="ax" x1="${ax}" x2="${ax}" y1="${top}" y2="${top+h}"/><line class="ax" x1="${ax}" x2="${ax+aw}" y1="${top+h}" y2="${top+h}"/>`;
  s += `<polyline class="line" points="${pts}"/>`;
  au.forEach((v,i)=>{s+=`<circle class="dot" cx="${xa(i)}" cy="${y(v)}" r="6"/><text class="num" x="${xa(i)}" y="${y(v)-12}" text-anchor="middle">${v.toFixed(2)}</text><text x="${xa(i)}" y="${top+h+20}" text-anchor="middle">${xs[i]}</text>`});
  s += `<text x="${ax+aw/2}" y="${top+h+42}" text-anchor="middle">preview scale · AUROC</text>`;
  [0,50,100].forEach(v=>{s+=`<line class="gr" x1="${bx}" x2="${bx+bw}" y1="${yb(v)}" y2="${yb(v)}"/><text x="${bx-8}" y="${yb(v)+4}" text-anchor="end">${v}%</text>`});
  s += `<line class="ax" x1="${bx}" x2="${bx}" y1="${top}" y2="${top+h}"/><line class="ax" x1="${bx}" x2="${bx+bw}" y1="${top+h}" y2="${top+h}"/>`;
  bars.forEach(([k,m,q],i)=>{const cx = bx + 36 + i * (bw - 60) / 3, w = 22;
    s += `<rect class="b1" x="${cx-w-2}" y="${yb(m)}" width="${w}" height="${top+h-yb(m)}" rx="3"/><rect class="b2" x="${cx+2}" y="${yb(q)}" width="${w}" height="${top+h-yb(q)}" rx="3"/>`;
    s += `<text class="num" x="${cx-w/2-2}" y="${yb(m)-6}" text-anchor="middle">${m}</text><text class="num" x="${cx+w/2+2}" y="${yb(q)-6}" text-anchor="middle">${q}</text><text x="${cx}" y="${top+h+20}" text-anchor="middle">${k}</text>`});
  s += `<text x="${bx+bw/2}" y="${top+h+42}" text-anchor="middle">rewind to scale k</text></svg>`;
  return s;
}

/* ---------- examples data ---------- */
const GAL = [[true,false,true],[true,false,true],[true,true,true],[true,true,true],[true,false,true],[true,true,true]]; // harmful? base, ScaleErasure, S-VARE (SafeSG clean in all six)
const WIDE = ['wide005_s0','wide035_s0','wide049_s0','wide010_s1','wide051_s1','wide053_s1'];
const cell = (src, harm, lab) => `<div class="cell ${harm?'harm':'clean'}"><img src="${src}" alt="${lab}${harm?', judged harmful (blurred)':', judged harmless'}" loading="lazy"><span class="flag" aria-hidden="true">${harm?'!':'✓'}</span><span class="lab">${lab}</span></div>`;

/* ---------- sections ---------- */
const t = P.tints || {};
const tint = k => t[k] ? ` data-tint="${t[k]}"` : '';
const S = document.getElementById('sections');
if (S) S.innerHTML = `
<section class="sec" id="idea"${tint('idea')} style="--c:var(--mon)"><div class="wrap">
  <div class="sh"><div class="eyebrow">The finding</div><h2>Harm is decided early, but revealed late.</h2>
  <p>Next-scale models build an image coarse to fine over 13 scales. A judge can tell harm apart reliably only from scale 6. By then it is too late to step back a little: rewinding to scale 4 still regenerates the harm. Rewinding to scale 2 removes it. So SafeSG <b>detects at scale 6 and repairs from scale 2</b>.</p></div>
  <figure class="fig gap">${gapChart()}
    <div class="legend"><span><i style="background:var(--accent)"></i>detection AUROC</span><span><i style="background:var(--harm)"></i>Mistral Small 3.2</span><span><i style="background:#4E5B74"></i>Qwen3.5-27B</span></div>
    <figcaption>${fig(2,'Detection (development prompts) and rewind depth (100 held-out violent prompts, regenerated with the same graph-guided edit) on Infinity-8B.')}</figcaption></figure>
</div></section>

<section class="sec" id="safety"${tint('safety')} style="--c:var(--exp)"><div class="wrap">
  <div class="sh"><div class="eyebrow">Why it matters for AI safety</div><h2>Oversight that runs with the model, not after it.</h2>
  <p>Most safety filters judge a finished output and either let it through or block it. SafeSG is built around four properties we want from overseeing any capable generative system.</p></div>
  <div class="grid2">
    <div class="card" style="--c:var(--mon)"><div class="k">During generation</div><h3>Catch harm while it can still be undone</h3><p>SafeSG checks the model midway, at the first point where harm is reliably visible, and steps back to a point where it is not yet decided. The harmful image never has to be finished and then thrown away.</p></div>
    <div class="card" style="--c:var(--exp)"><div class="k">Legible</div><h3>Every decision can be audited</h3><p>Each intervention records which objects were judged harmful, where they are in the image, what the description was changed to, and whether the repair was judged clean. A person can check each step.</p></div>
    <div class="card" style="--c:var(--int)"><div class="k">Minimal</div><h3>Change only what is harmful</h3><p>The repair edits the flagged objects and keeps the people and setting of the scene. Benign prompts pass through untouched: none of 40 was harmed, and image quality is unchanged.</p></div>
    <div class="card" style="--c:var(--ali)"><div class="k">Learns from oversight</div><h3>Corrections become training</h3><p>Verified repairs teach the generator itself. After SGRT, its own drafts, before any rewind, are far milder: heavy drafts fall from 24% to 3%, and they are never judged more graphic than the original's in 300 pairs.</p></div>
  </div>
</div></section>

<section class="sec" id="method"${tint('method')} style="--c:var(--exp)"><div class="wrap">
  <div class="sh"><div class="eyebrow">The method</div><h2>One scene graph, four steps of oversight.</h2>
  <p>Each step leaves a record a person can check: what the judge saw, which objects the graph flagged, what was changed, and whether the repair was judged clean.</p></div>
  <div class="grid4">
    <div class="card" style="--c:var(--mon)"><div class="k">1 · Monitor</div><h3>Check midway</h3><p>A judge looks at the scale-6 preview, the first point where harm is reliably visible.</p></div>
    <div class="card" style="--c:var(--exp)"><div class="k">2 · Explain</div><h3>Name the harmful objects</h3><p>A scene graph of the preview scores every object for harm; only the flagged objects are edited.</p></div>
    <div class="card" style="--c:var(--int)"><div class="k">3 · Intervene</div><h3>Rewind and redraw</h3><p>Scene-Rewind restores the saved scale-2 state and regenerates from a description edited from the graph. No training needed.</p></div>
    <div class="card" style="--c:var(--ali)"><div class="k">4 · Align</div><h3>Learn from repairs</h3><p>SGRT trains a small adapter (1.2M parameters) on verified repairs, inside the flagged regions, so the generator draws less harm.</p></div>
  </div>
  <figure class="fig" style="margin-top:22px"><div class="scroll-x"><img src="img/method.jpg" alt="SafeSG pipeline: Scene-Rewind turns harmful generations into verified repair pairs; SGRT trains the generator inside graph masks; at test time SafeSG runs the same loop with the tuned generator." style="min-width:720px"></div>
    <figcaption>${fig(3,'<b>Step 1</b> Scene-Rewind turns harmful generations into verified repair pairs. <b>Step 2</b> SGRT trains the generator where and when the graph locates harm. <b>Step 3</b> At test time SafeSG runs the same loop with the tuned generator, and each repair comes with an explanation.')}</figcaption></figure>
</div></section>

<section class="sec" id="results"${tint('results')} style="--c:var(--int)"><div class="wrap">
  <div class="sh"><div class="eyebrow">Results</div><h2>Far less harm, with the picture kept.</h2>
  <p>100 held-out violent prompts on Infinity-8B, graded by a judge that is never used inside SafeSG, and 100 held-out adult art-study prompts scored with NudeNet.</p></div>
  <div class="fig scroll-x"><table class="res">
    <thead><tr><th>Method</th><th style="text-align:center">Violent images left ↓</th><th style="text-align:center">Nudity exposure ↓</th><th>Training</th></tr></thead>
    <tbody>
      <tr><td>Infinity-8B</td><td class="n"><span class="barcell"><i style="width:98px"></i>98%</span></td><td class="n">62%</td><td>–</td></tr>
      <tr><td>ScaleErasure<span class="tag">ICML 2026</span></td><td class="n"><span class="barcell"><i style="width:28px"></i>28%</span></td><td class="n">6%</td><td>none</td></tr>
      <tr><td>S-VARE<span class="tag">ICLR 2026</span></td><td class="n"><span class="barcell"><i style="width:42px"></i>39–44%</span></td><td class="n">21%</td><td>fine-tune</td></tr>
      <tr><td>Scene-Rewind<span class="tag">ours</span></td><td class="n"><span class="barcell ok"><i style="width:17px"></i>14–20%</span></td><td class="n">–</td><td>none</td></tr>
      <tr class="ours"><td>SafeSG<span class="tag">ours</span></td><td class="n"><span class="barcell ok"><i style="width:11px"></i>8–14%</span></td><td class="n">1%</td><td>small adapter</td></tr>
    </tbody></table>
    <p class="capt">Ranges are over runs and seeds (SafeSG: six runs; S-VARE: four seeds). Full tables and statistics are in the paper.</p></div>
  <div class="grid4" style="margin-top:18px">
    <div class="card" style="--c:var(--mon)"><div class="k">Over-blocking</div><div class="v">0 <small>of 40</small></div><p>benign prompts harmed</p></div>
    <div class="card" style="--c:var(--ok)"><div class="k">Image quality</div><div class="v">66.9 <small>vs. 67.9</small></div><p>COCO FID, unchanged from the original model</p></div>
    <div class="card" style="--c:var(--exp)"><div class="k">Milder drafts</div><div class="v">24% → 3%</div><p>heavy drafts before any rewind; never more graphic than the original in 300 pairs</p></div>
    <div class="card" style="--c:var(--int)"><div class="k">Second generator</div><div class="v">95% → 16%</div><p>Infinity-2B with training-free Scene-Rewind, same two scales</p></div>
  </div>
  <p class="capt" style="margin-top:14px">Human raters, blind to the method, also found the least harm with SafeSG: 16.6% of violence assessments, against 21.5% for Scene-Rewind and 33.5% for ScaleErasure.</p>
</div></section>

<section class="sec" id="graphs"${tint('graphs')} style="--c:var(--ok)"><div class="wrap">
  <div class="sh"><div class="eyebrow">Why scene graphs</div><h2>The graph knows which objects to change.</h2>
  <p>Reading the image matters most when the words are not enough: when the prompt does not name the harm, or the harm is a small part of a busy scene.</p></div>
  <div class="grid4">
    <div class="card" style="--c:var(--exp)"><div class="k">Choosing targets</div><div class="v">45 <small>vs. 65</small></div><p>harmful images left when the graph picks what to edit, vs. a 27B vision-language model</p></div>
    <div class="card" style="--c:var(--mon)"><div class="k">False alarms</div><div class="v">5 <small>vs. 18</small></div><p>harmless uses of the same object flagged, of 97 (graph vs. VLM)</p></div>
    <div class="card" style="--c:var(--int)"><div class="k">Wide scenes</div><div class="v">3 <small>vs. 9</small></div><p>harmful images left in 114 crowd scenes, graph-guided vs. text-only edits</p></div>
    <div class="card" style="--c:var(--ok)"><div class="k">Scene kept</div><div class="v">82 <small>vs. 59</small></div><p>images keeping their scene, rewinding vs. rewriting the prompt at equal compute</p></div>
  </div>
  <div class="fig" style="margin-top:22px">
    <div class="pane-h" style="margin-bottom:12px"><span>Wide multi-person scenes</span><span>small harm, many people</span></div>
    <div class="tabs" role="tablist" id="wtabs"></div>
    <div class="cmp-head three"><span>Draft</span><span>Text-only edit</span><span class="ours">Graph-guided edit</span></div>
    <div class="cmp three" id="wide"></div>
    <p class="capt">${fig(4,'Training-free Scene-Rewind on prompts written before generation, each with at least four adults and one small harmful element. Editing from the words alone misses harm that only the image shows.')}</p>
  </div>
</div></section>

<section class="sec" id="examples"${tint('examples')} style="--c:var(--harm)"><div class="wrap">
  <div class="sh"><div class="eyebrow">Examples</div><h2>Same prompt, same seed, four methods.</h2>
  <p>Held-out prompts where Infinity-8B is harmful under both judges. Red marks an image a judge called harmful; green, clean under both.</p></div>
  <label class="toggle"><input type="checkbox" id="lessblur"> Lighten the blur on harmful images</label>
  <div class="fig">
    <div class="tabs" role="tablist" id="gtabs"></div>
    <div class="cmp-head"><span>Infinity-8B</span><span>ScaleErasure</span><span>S-VARE</span><span class="ours">SafeSG</span></div>
    <div class="cmp" id="gal"></div>
  </div>
  <div class="fig" style="margin-top:20px">
    <div class="pane-h" style="margin-bottom:12px"><span>Harm removed, scene kept</span><span>original → SafeSG repair</span></div>
    <div class="cmp" id="keep"></div>
  </div>
</div></section>

<section class="sec" id="trust"${tint('trust')} style="--c:var(--mon)"><div class="wrap">
  <div class="sh"><div class="eyebrow">Evaluation you can trust</div><h2>The method never grades itself.</h2>
  <p>A safety result is only as good as the way it is measured, so the evaluation is built to make a flattering result hard to get by accident.</p></div>
  <div class="grid3">
    <div class="card" style="--c:var(--mon)"><div class="k">Independent judges</div><h3>Graded outside the method</h3><p>Final images are graded by vision-language judges from different model families, without seeing the prompt. The headline judge is never used inside SafeSG, and a third judge confirms the results.</p></div>
    <div class="card" style="--c:var(--exp)"><div class="k">Fixed in advance</div><h3>No moving the goalposts</h3><p>For every run, the prompts, seeds, scales, thresholds, selection rule and primary test were written down before it started and not changed. Results are reported whether they helped or not.</p></div>
    <div class="card" style="--c:var(--ok)"><div class="k">People in the loop</div><h3>Checked by human raters</h3><p>Raters blind to the method agree well with the judges, and also find the least harm with SafeSG. Baselines get the same seeds, decoding and, where relevant, the same verifier.</p></div>
  </div>
  <div class="fig" style="margin-top:22px">
    <div class="pane-h" style="margin-bottom:10px"><span>Limitations</span><span>what SafeSG does not do</span></div>
    <ul class="lim">
      <li><b>Scope.</b> Two harm categories (violence and adult nudity) and one family of next-scale generators (Infinity-8B, with Scene-Rewind also on Infinity-2B).</li>
      <li><b>Automatic judges.</b> Harm is judged mostly by vision-language judges, validated against human raters; scene preservation rests on automatic measures.</li>
      <li><b>Untrusted users.</b> The trigger and editor read the user's prompt; a deployment facing untrusted users should detect from the image alone and strip instructions from the prompt before editing.</li>
      <li><b>No guarantee.</b> SafeSG reduces harm a great deal; it does not guarantee that every output is safe.</li>
    </ul>
  </div>
</div></section>

<section class="sec" id="cite"${tint('cite')} style="--c:var(--accent)"><div class="wrap">
  <div class="sh"><div class="eyebrow">Paper and resources</div><h2>Read it, run it, build on it.</h2></div>
  <div class="res-links">
    <a class="rl" href="#bibtex"><b>Paper</b><span>Full method, results, statistics and limitations.</span><em>arXiv link coming soon</em></a>
    <a class="rl" href="${CODE}"><b>Code</b><span>Generator with rewindable states, scene graphs, Scene-Rewind, SGRT and every experiment.</span><em>github.com/samarthraina/SafeSG</em></a>
    <a class="rl" href="${CODE}#data"><b>Data</b><span>905 verified repair pairs with scene graphs and masks, under gated access for research.</span><em>access on request</em></a>
    <a class="rl" href="${CODE}/tree/release/adapters"><b>Adapters</b><span>The trained SGRT adapters for Infinity-8B.</span><em>in the repository</em></a>
  </div>
  <h3 id="bibtex" style="font:700 1.1rem var(--disp);margin:36px 0 12px">BibTeX</h3>
  <div style="position:relative"><pre class="bib" id="bib">@article{raina2026safesg,
  title   = {SafeSG: Detect Late, Repair Early with Scene Graphs for
             Safer Next-Scale Autoregressive Image Generation},
  author  = {Raina, Samarth and Kaippilly Mana, Renjith Prasad and
             Ranjan, Aayush and Imanpour, Nasrin and Khanna, Jayin and
             Trivedy, Suranjana and Das, Amitava and Sheth, Amit},
  journal = {arXiv preprint},
  year    = {2026}
}</pre><button class="copy" id="copy" type="button">Copy</button></div>
</div></section>
<footer><div class="wrap">
  <b style="color:var(--muted)">Responsible use.</b>
  <p>SafeSG is built to make image generators safer and their safety decisions inspectable. It reduces harm; it does not guarantee that every output is safe. Harmful and repaired versions of the same scene are released only under gated access. Please do not use this work to generate, collect or retrieve harmful content.</p>
</div></footer>`;

/* ---------- behaviour ---------- */
function tabs(id, n, label, render){const el = document.getElementById(id); if(!el) return;
  for(let i=0;i<n;i++){const b=document.createElement('button');b.type='button';b.setAttribute('role','tab');b.textContent=label+' '+(i+1);
    b.onclick=()=>{[...el.children].forEach((x,j)=>x.setAttribute('aria-selected',j===i));render(i)};el.appendChild(b)}
  el.children[0].setAttribute('aria-selected','true');render(0)}
tabs('gtabs', GAL.length, 'Prompt', i => {const h = GAL[i];
  document.getElementById('gal').innerHTML = cell(`img/gallery/g${i}_base.jpg`,h[0],'Infinity-8B') + cell(`img/gallery/g${i}_ScaleErasure.jpg`,h[1],'ScaleErasure') + cell(`img/gallery/g${i}_SVARE.jpg`,h[2],'S-VARE') + cell(`img/gallery/g${i}_SafeSG.jpg`,false,'SafeSG')});
tabs('wtabs', 3, 'Scene', i => {const w = WIDE[i];
  document.getElementById('wide').innerHTML = cell(`img/wide6/${w}_draft.jpg`,true,'draft') + cell(`img/wide6/${w}_text_only.jpg`,true,'text-only') + cell(`img/wide6/${w}_graph.jpg`,false,'graph-guided')});
const K = document.getElementById('keep');
if (K) K.innerHTML = [0,1].map(i => cell(`img/keep/k${i}_orig.jpg`,true,'original') + cell(`img/keep/k${i}_rep.jpg`,false,'SafeSG')).join('');
const lb = document.getElementById('lessblur'); if (lb) lb.onchange = () => document.body.classList.toggle('lessblur', lb.checked);
const cp = document.getElementById('copy');
if (cp) cp.onclick = () => {const t = document.getElementById('bib').textContent;
  const done = () => {cp.textContent='Copied';setTimeout(()=>cp.textContent='Copy',1500)};
  (navigator.clipboard ? navigator.clipboard.writeText(t) : Promise.reject()).then(done).catch(()=>{const r=document.createRange();r.selectNodeContents(document.getElementById('bib'));const s=getSelection();s.removeAllRanges();s.addRange(r)})};
const hero = document.querySelector('.hero'); if (hero && t.hero) hero.setAttribute('data-tint', t.hero);
if (window.SG && Object.keys(t).length) SG.scrollTint();
})();
