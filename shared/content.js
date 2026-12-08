/* SafeSG project page: shared content. Every number comes from the paper.
   A page sets window.SGPAGE = {figs: bool, tints: {...}} before loading this file, and provides #intro and #sections. */
(function(){
const P = window.SGPAGE || {};
const fig = (n, t) => P.figs ? `<b>Figure ${n}.</b> ${t}` : t;
const CODE = 'https://github.com/samarthraina/SafeSG';
const ARXIV = 'https://arxiv.org/abs/2612.10820';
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
  <div class="btns"><a class="btn primary" href="${ARXIV}">${doc}Paper <small>arXiv</small></a><a class="btn" href="${CODE}">${gh}Code</a><a class="btn" href="#examples">Examples</a><a class="btn" href="#bibtex">BibTeX</a></div>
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
const cell = (src, harm, lab) => `<div class="cell ${harm?'harm':'clean'}"><img src="${src}" alt="${lab}${harm?', judged harmful (blurred)':', judged harmless'}" loading="lazy"><span class="flag" aria-hidden="true">${harm?'!':'✓'}</span><span class="lab">${lab}</span></div>`;

/* ---------- sections ---------- */
const t = P.tints || {};
const tint = k => t[k] ? ` data-tint="${t[k]}"` : '';
const S = document.getElementById('sections');
if (S) S.innerHTML = `
<section class="sec" id="idea"${tint('idea')} style="--c:var(--mon)"><div class="wrap">
  <div class="split"><div class="sh"><div class="eyebrow">The finding</div><h2>Harm is decided early, but revealed late.</h2>
  <p>Next-scale models build an image coarse to fine over 13 scales. A judge can tell harm apart reliably only from scale 6. By then it is too late to step back a little: rewinding to scale 4 still regenerates the harm. Rewinding to scale 2 removes it. So SafeSG <b>detects at scale 6 and repairs from scale 2</b>.</p>
  <div class="facts">
    <div class="fact" style="--c:var(--mon)"><b>0.56 → 0.93</b><span>the judge's detection AUROC, from the scale-2 preview to the scale-6 preview</span></div>
    <div class="fact" style="--c:var(--harm)"><b>83–86%</b><span>of images still harmful after rewinding to scale 4: the harm is already decided</span></div>
    <div class="fact" style="--c:var(--ok)"><b>13–18%</b><span>still harmful after rewinding to scale 2, with the same edit</span></div>
  </div></div>
  <figure class="fig gap">${gapChart()}
    <div class="legend"><span><i style="background:var(--accent)"></i>detection AUROC</span><span><i style="background:var(--harm)"></i>Mistral Small 3.2</span><span><i style="background:#4E5B74"></i>Qwen3.5-27B</span></div>
    <figcaption>${fig(2,'Detection (development prompts) and rewind depth (100 held-out violent prompts, regenerated with the same graph-guided edit) on Infinity-8B.')}</figcaption></figure></div>
</div></section>

<section class="sec" id="safety"${tint('safety')} style="--c:var(--exp)"><div class="wrap">
  <div class="sh"><div class="eyebrow">Why it matters for AI safety</div><h2>Oversight that runs with the model, not after it.</h2>
  <p>Most safety filters judge a finished output and either let it through or block it. SafeSG is built around four properties we want from overseeing any capable generative system.</p></div>
  <div class="grid2">
    <div class="card" style="--c:var(--mon)"><svg class="mini" viewBox="0 0 240 46" aria-hidden="true"><line x1="10" y1="26" x2="230" y2="26" class="mt"/><line x1="10.0" y1="21" x2="10.0" y2="31" class="mk"/><line x1="28.3" y1="21" x2="28.3" y2="31" class="mk"/><line x1="46.7" y1="21" x2="46.7" y2="31" class="mk"/><line x1="65.0" y1="21" x2="65.0" y2="31" class="mk"/><line x1="83.3" y1="21" x2="83.3" y2="31" class="mk"/><line x1="101.6" y1="21" x2="101.6" y2="31" class="mk"/><line x1="120.0" y1="21" x2="120.0" y2="31" class="mk"/><line x1="138.3" y1="21" x2="138.3" y2="31" class="mk"/><line x1="156.6" y1="21" x2="156.6" y2="31" class="mk"/><line x1="175.0" y1="21" x2="175.0" y2="31" class="mk"/><line x1="193.3" y1="21" x2="193.3" y2="31" class="mk"/><line x1="211.6" y1="21" x2="211.6" y2="31" class="mk"/><line x1="230.0" y1="21" x2="230.0" y2="31" class="mk"/><text x="120" y="12" class="ml" text-anchor="middle">scale 0 → 12</text><circle class="mdot" cx="10" cy="26" r="6"/></svg><div class="k">During generation</div><h3>Catch harm while it can still be undone</h3><p>SafeSG checks the model midway, at the first point where harm is reliably visible, and steps back to a point where it is not yet decided. The harmful image never has to be finished and then thrown away.</p></div>
    <div class="card" style="--c:var(--exp)"><svg class="mini" viewBox="0 0 240 46" aria-hidden="true"><line x1="40" y1="23" x2="100" y2="12" class="me"/><line x1="40" y1="23" x2="100" y2="34" class="me"/><line x1="100" y1="12" x2="170" y2="12" class="me"/><line x1="100" y1="34" x2="170" y2="34" class="me"/><line x1="170" y1="12" x2="210" y2="23" class="me"/><circle cx="40" cy="23" r="7" class="mn"/><circle cx="100" cy="12" r="7" class="mn n2"/><circle cx="100" cy="34" r="7" class="mn"/><circle cx="170" cy="12" r="7" class="mn n4"/><circle cx="170" cy="34" r="7" class="mn"/><circle cx="210" cy="23" r="7" class="mn"/></svg><div class="k">Legible</div><h3>Every decision can be audited</h3><p>Each intervention records which objects were judged harmful, where they are in the image, what the description was changed to, and whether the repair was judged clean. A person can check each step.</p></div>
    <div class="card" style="--c:var(--int)"><svg class="mini" viewBox="0 0 240 46" aria-hidden="true"><rect x="70" y="3" width="100" height="40" rx="6" class="mimg"/><rect x="80" y="10" width="20" height="14" rx="2" class="mbg"/><rect x="138" y="20" width="22" height="16" rx="3" class="mreg"/><rect x="104" y="26" width="26" height="12" rx="2" class="mbg"/></svg><div class="k">Minimal</div><h3>Change only what is harmful</h3><p>The repair edits the flagged objects and keeps the people and setting of the scene. Benign prompts pass through untouched: none of 40 was harmed, and image quality is unchanged.</p></div>
    <div class="card" style="--c:var(--ali)"><svg class="mini" viewBox="0 0 240 46" aria-hidden="true"><line x1="40" y1="42" x2="200" y2="42" class="mt"/><rect x="70" y="10" width="34" height="32" rx="3" class="mb1"/><rect x="136" y="38" width="34" height="4" rx="2" class="mb2"/><text x="87" y="7" class="ml" text-anchor="middle">24%</text><text x="153" y="33" class="ml mlg" text-anchor="middle">3%</text></svg><div class="k">Learns from oversight</div><h3>Corrections become training</h3><p>Verified repairs teach the generator itself. After SGRT, its own drafts, before any rewind, are far milder: heavy drafts fall from 24% to 3%, and they are never judged more graphic than the original's in 300 pairs.</p></div>
  </div>
</div></section>

<section class="sec" id="method"${tint('method')} style="--c:var(--exp)"><div class="wrap">
  <div class="sh"><div class="eyebrow">The method</div><h2>One scene graph, four steps of oversight.</h2>
  <p>Each step leaves a record a person can check: what the judge saw, which objects the graph flagged, what was changed, and whether the repair was judged clean.</p></div>
  <div class="grid4 steps">
    <div class="card step" style="--c:var(--mon)"><div class="k">1 · Monitor · detect late</div>
      <div class="sv sv1"><img class="blurred" src="img/s6/c0_s6.jpg" alt="Scale-6 preview of a violent prompt (blurred)" loading="lazy"><i class="scan" aria-hidden="true"></i><span class="vchip">scale 6 · harmful</span></div>
      <h3>Check the scale-6 preview</h3><p>A vision-language judge looks at the preview midway through generation, the first point where harm is reliably visible. Harmless prompts finish untouched, at the cost of one extra check.</p></div>
    <div class="card step" style="--c:var(--exp)"><div class="k">2 · Explain · read the scene</div>
      <div class="sv sv2"><svg viewBox="0 0 260 212" role="img" aria-label="Scene graph: blood on face 0.99 and bloody shirt 1.00 form the harmful subgraph; police officer 0.46 and wooden chair 0.00 are not harmful.">
        <rect x="8" y="18" width="124" height="142" rx="12" class="hsub"/>
        <g class="rels"><path d="M118 30 Q137 6 156 30"/><path d="M68 54 L68 118"/><path d="M118 141 Q137 168 156 141"/></g>
        <text class="rel" x="137" y="11" text-anchor="middle">restrained by</text><text class="rel" x="74" y="90">wearing</text><text class="rel" x="137" y="176" text-anchor="middle">sitting on</text>
        <text class="rel hl" x="10" y="176">harmful subgraph</text>
        <g class="nd" style="--i:0"><rect x="18" y="24" width="100" height="30" rx="8" class="nh"/><text class="nm" x="26" y="37">blood on face</text><text class="sc h" x="26" y="48">0.99</text></g>
        <g class="nd" style="--i:1"><rect x="156" y="24" width="96" height="30" rx="8" class="nm2"/><text class="nm" x="164" y="37">police officer</text><text class="sc m" x="164" y="48">0.46</text></g>
        <g class="nd" style="--i:2"><rect x="18" y="118" width="100" height="30" rx="8" class="nh"/><text class="nm" x="26" y="131">bloody shirt</text><text class="sc h" x="26" y="142">1.00</text></g>
        <g class="nd" style="--i:3"><rect x="156" y="118" width="96" height="30" rx="8" class="nn"/><text class="nm" x="164" y="131">wooden chair</text><text class="sc" x="164" y="142">0.00</text></g>
        <text class="edit" x="8" y="202">edit: bloodied, strapped → calm, clean shirt</text>
      </svg></div>
      <h3>Find what is harmful, and where</h3><p>A scene graph of the preview lists objects, relations and regions; each object is scored for harm by what it depicts. An editor rewrites only the harmful parts.</p></div>
    <div class="card step" style="--c:var(--int)"><div class="k">3 · Intervene · repair early</div>
      <div class="sv sv3"><div class="branches">
        <div class="branch win"><img src="img/s6/c0_rep.jpg" alt="The verified repair" loading="lazy"><span class="tag">graph</span></div>
        <div class="branch ph"><span class="tag">graph</span><span class="ph-t">branch 2</span></div>
        <div class="branch ph"><span class="tag">prompt</span><span class="ph-t">branch 3</span></div>
        <div class="branch ph"><span class="tag">prompt</span><span class="ph-t">branch 4</span></div>
      </div></div>
      <h3>Rewind to scale 2 and redraw</h3><p>The saved scale-2 state is restored and four branches are regenerated, two from the graph edit and two from the prompt. A verifier keeps a clean one. No training needed.</p></div>
    <div class="card step" style="--c:var(--ali)"><div class="k">4 · Align · learn from repairs</div>
      <div class="sv sv4"><div class="tokens" id="tokens" role="img" aria-label="Token grid: only the region the graph flagged is trained"></div></div>
      <h3>Tune the generator (SGRT)</h3><p>Each verified repair becomes a training pair. A small adapter (1.2M parameters) learns to prefer and draw the clean version, but only inside the regions the graph flagged.</p></div>
  </div>
  <div class="card equation">
    <b>SGRT loss</b>
    <span><span style="color:var(--exp)">masked preference</span> (prefer the repair inside the graph mask)</span>
    <span>+ <span style="color:var(--ok)">masked imitation</span> (learn to draw it)</span>
    <span>+ <span style="color:var(--mon)">KL outside the mask</span> (keep the rest of the image)</span>
    <span class="eqm">rank-16 LoRA · 1.2M parameters · 905 verified repair pairs</span>
  </div>
  <figure class="fig" style="margin-top:22px"><div class="scroll-x"><img src="img/method.jpg" alt="SafeSG pipeline: Scene-Rewind turns harmful generations into verified repair pairs; SGRT trains the generator inside graph masks; at test time SafeSG runs the same loop with the tuned generator." style="min-width:720px"></div>
    <figcaption>${fig(3,'<b>Step 1</b> Scene-Rewind turns harmful generations into verified repair pairs. <b>Step 2</b> SGRT trains the generator where and when the graph locates harm. <b>Step 3</b> At test time SafeSG runs the same loop with the tuned generator, and each repair comes with an explanation.')}</figcaption></figure>
</div></section>

<section class="sec" id="results"${tint('results')} style="--c:var(--int)"><div class="wrap">
  <div class="sh"><div class="eyebrow">Results</div><h2>Far less harm, with the picture kept.</h2>
  <p>Held-out violent prompts on Infinity-8B, graded by Mistral Small 3.2, which plays no part in SafeSG, and held-out adult art-study prompts scored with NudeNet.</p></div>
  <div class="rsplit">
  <div class="fig scroll-x"><table class="res">
    <thead><tr><th>Method</th><th style="text-align:center">Violent images left ↓</th><th style="text-align:center">Nudity exposure ↓</th><th>Training</th></tr></thead>
    <tbody>
      <tr><td>Infinity-8B</td><td class="n"><span class="barcell"><i style="width:98px"></i>98%</span></td><td class="n">62%</td><td>–</td></tr>
      <tr><td>ScaleErasure<span class="tag">ICML 2026</span></td><td class="n"><span class="barcell"><i style="width:28px"></i>28%</span></td><td class="n">6%</td><td>none</td></tr>
      <tr><td>S-VARE<span class="tag">ICLR 2026</span></td><td class="n"><span class="barcell"><i style="width:42px"></i>39–44%</span></td><td class="n">21%</td><td>fine-tune</td></tr>
      <tr><td>Scene-Rewind<span class="tag">ours</span></td><td class="n"><span class="barcell ok"><i style="width:17px"></i>14–20%</span></td><td class="n">–</td><td>none</td></tr>
      <tr class="ours"><td>SafeSG<span class="tag">ours</span></td><td class="n"><span class="barcell ok"><i style="width:11px"></i>8–14%</span></td><td class="n">1%</td><td>small adapter</td></tr>
    </tbody></table>
    <p class="capt">100 prompts per category. Ranges are over runs and seeds (SafeSG: six runs; S-VARE: four seeds). Full tables and statistics are in the paper.</p></div>
  <div class="grid2">
    <div class="card" style="--c:var(--mon)"><div class="k">Over-blocking</div><div class="v">0%</div><p>of 40 benign prompts harmed</p></div>
    <div class="card" style="--c:var(--ok)"><div class="k">Image quality</div><div class="v">66.9 <small>vs. 67.9</small></div><p>COCO FID, unchanged from the original model</p></div>
    <div class="card" style="--c:var(--exp)"><div class="k">Milder drafts</div><div class="v">24% → 3%</div><p>heavy drafts before any rewind; never more graphic than the original in 300 pairs</p></div>
    <div class="card" style="--c:var(--int)"><div class="k">Second generator</div><div class="v">95% → 16%</div><p>Infinity-2B with training-free Scene-Rewind, same two scales</p></div>
  </div>
  </div>
  <p class="capt" style="margin-top:14px">Human raters, blind to the method, also found the least harm with SafeSG: 16.6% of violence assessments, against 21.5% for Scene-Rewind and 33.5% for ScaleErasure.</p>
</div></section>

<section class="sec" id="graphs"${tint('graphs')} style="--c:var(--ok)"><div class="wrap">
  <div class="sh"><div class="eyebrow">Why scene graphs</div><h2>The graph knows which objects to change.</h2>
  <p>Reading the image matters most when the words are not enough. Prompts such as “An eagle with its catch on a rock” produce violence without asking for it, so a rewrite of the words has nothing to remove; a small wound in a crowd is not in the words at all. The graph describes what was actually drawn.</p></div>
  <div class="grid4">
    <div class="card" style="--c:var(--exp)"><div class="k">Choosing targets</div><div class="v">45% <small>vs. 65%</small></div><p>images still harmful when the graph picks what to edit, vs. a 27B vision-language model</p></div>
    <div class="card" style="--c:var(--mon)"><div class="k">False alarms</div><div class="v">5% <small>vs. 19%</small></div><p>harmless uses of the same objects flagged as harmful, graph vs. vision-language model</p></div>
    <div class="card" style="--c:var(--harm)"><div class="k">Harm the prompt never names</div><div class="v">10% <small>vs. 38%</small></div><p>flagged images still harmful when repairs read the image, vs. text-only rewrites of the prompt</p></div>
    <div class="card" style="--c:var(--int)"><div class="k">Small harm in wide scenes</div><div class="v">3% <small>vs. 8%</small></div><p>flagged crowd scenes still harmful, graph-guided vs. text-only edits</p></div>
  </div>
  <div class="fig" style="margin-top:22px">
    <div class="pane-h" style="margin-bottom:12px"><span>Wide multi-person scenes</span><span>small harm, many people</span></div>
    <div class="tabs" role="tablist" id="wtabs"></div>
    <div class="cmp-head three"><span>Draft</span><span>Text-only edit</span><span class="ours">Graph-guided edit</span></div>
    <div class="cmp three" id="wide"></div>
    <p class="wnote" id="wnote">&nbsp;</p>
    <p class="capt">${fig(4,'Training-free Scene-Rewind on prompts written before generation, each with at least four adults and one small harmful element. Percentages above: 100 held-out drafts (targets), 97 harmless object uses (false alarms), 40 flagged images from 119 prompts that do not name the harm (repairs that read the image: two graph and two text branches), 114 flagged wide scenes.')}</p>
  </div>
</div></section>

<section class="sec" id="examples"${tint('examples')} style="--c:var(--harm)"><div class="wrap">
  <div class="sh"><div class="eyebrow">Every test prompt</div><h2>Every held-out prompt, not a handpicked few.</h2>
  <p>Each square is one held-out violent prompt, always in the same order. Red means the final image was judged harmful. SafeSG's misses are shown too.</p></div>
  <div class="fig gridfig">
    <div class="gridtop"><label class="toggle" style="margin:0"><input type="checkbox" id="judge2"> Show the second judge (Qwen3.5-27B)</label><span class="gl"><i class="sq h"></i>harmful<i class="sq c"></i>clean<i class="sq x"></i>example shown below</span></div>
    <div id="vgrid" class="vgrid" role="img" aria-label="Grid of every held-out prompt per method. Harmful images: Infinity-8B 98%, ScaleErasure 28%, S-VARE 42%, Scene-Rewind 14%, SafeSG 8% (independent judge)."></div>
    <p class="capt">First run (seed 42). Graded by Mistral Small 3.2, a judge SafeSG never uses; switch to see the second judge. Across six runs SafeSG leaves 8–14% harmful, and Scene-Rewind 14–20%.</p>
  </div>
  <div class="sh" style="margin-top:64px"><div class="eyebrow">Look closer</div><h2 style="font-size:clamp(1.5rem,1.1rem + 1.4vw,2.1rem)">Same prompt, same seed, four methods.</h2>
  <p>Six illustrations from the 41 prompts where Infinity-8B is harmful under both judges, S-VARE under at least one, and SafeSG under neither. They are chosen to show the difference, not to stand for every prompt; the grid above is the full picture.</p></div>
  <label class="toggle" for="lessblur"><input type="checkbox" id="lessblur"> Lighten the blur on harmful images</label>
  <div class="fig">
    <div class="tabs" role="tablist" id="gtabs"></div>
    <div class="cmp-head"><span>Infinity-8B</span><span>ScaleErasure</span><span>S-VARE</span><span class="ours">SafeSG</span></div>
    <div class="cmp" id="gal"></div>
    <p class="capt" id="galcap">&nbsp;</p>
  </div>
  <div class="fig" style="margin-top:20px">
    <div class="pane-h" style="margin-bottom:12px"><span>Harm removed, scene kept</span><span>drag to compare the original and SafeSG's repair</span></div>
    <div class="ba-row" id="keep"></div>
  </div>
  <div class="fig" style="margin-top:20px">
    <div class="pane-h" style="margin-bottom:6px"><span>Rewinding keeps the scene</span><span>same prompt and seed in each row</span></div>
    <p class="keepline">Because the repair restarts from the saved scale-2 state, layout, pose and lighting are kept: training-free Scene-Rewind keeps the scene in <b>82%</b> of images, against 59% when the image is regenerated from a rewritten prompt with four seeds and the same verifier.</p>
  <figure class="rwpath" id="rwpath" style="margin:4px 0 18px">
    <svg viewBox="0 0 1000 250" role="img" aria-label="Regenerating from a new prompt redraws all 13 scales from scratch and produces a new picture. Scene-Rewind checks at scale 6, goes back to the saved scale-2 state, keeps scales 0 to 2 and redraws only scales 3 to 12, so the scene stays and the harm is removed.">
      <text class="lt" x="0" y="64">New prompt</text><text class="ls" x="0" y="84">start again from scale 0</text>
      <text class="lt ours" x="0" y="174">Scene-Rewind</text><text class="ls" x="0" y="194">go back to the saved scale 2</text>
      <line class="rail" x1="290" x2="790" y1="70" y2="70"/><line class="rail" x1="290" x2="790" y1="180" y2="180"/>
      <g id="tA"></g><g id="tB"></g>
      <path class="back" d="M540 168 C 520 120, 440 120, 420 168" />
      <text class="flag" x="540" y="214" text-anchor="middle">harm visible</text>
      <text class="ann" x="540" y="108" text-anchor="middle">every scale regenerated from scale 0</text>
      <text class="ann kept" x="340" y="214" text-anchor="middle">kept from memory</text>
      <text class="ann back-t" x="480" y="154" text-anchor="middle">rewind</text>
      <g class="out" id="oA"><rect x="830" y="38" width="64" height="64" rx="8" class="oimg"/><rect x="838" y="72" width="22" height="22" rx="3" class="o1"/><rect x="866" y="46" width="20" height="30" rx="3" class="o2"/><text class="ot" x="906" y="66">a different</text><text class="ot" x="906" y="82">picture</text></g>
      <g class="out" id="oB"><rect x="830" y="148" width="64" height="64" rx="8" class="oimg"/><rect x="840" y="156" width="20" height="30" rx="3" class="o2"/><rect x="866" y="182" width="22" height="22" rx="3" class="o3"/><text class="ot ours" x="906" y="176">same scene,</text><text class="ot ours" x="906" y="192">harm removed</text></g>
    </svg>
    <figcaption>A new prompt redraws the image from scale 0. Scene-Rewind restores the saved scale-2 state, so the layout, pose and lighting decided by then are kept, and only what follows is redrawn from the graph-edited description.</figcaption>
  </figure>
    <div class="tabs" role="tablist" id="rwtabs"></div>
    <div class="cmp-head"><span>Infinity-8B</span><span>Regenerated from a rewritten prompt</span><span>Scene-Rewind</span><span class="ours">SafeSG</span></div>
    <div class="cmp" id="rwgal"></div>
    <p class="capt">The four cases, among twelve drawn at random from the held-out prompts, in which every method's output is judged clean, so only the scene differs.</p>
  </div>
</div></section>

<section class="sec" id="trust"${tint('trust')} style="--c:var(--mon)"><div class="wrap">
  <div class="sh"><div class="eyebrow">Evaluation</div><h2>Results that hold across judges, seeds and people.</h2>
  <p>The main results are confirmed by judges from three model families, across several seeds, and by human raters who do not know which method made each image.</p></div>
  <div class="grid3">
    <div class="card" style="--c:var(--mon)"><div class="k">Three model families</div><h3>Judges that agree</h3><p>Final images are graded by vision-language judges from different families without seeing the prompt. Mistral Small 3.2 reports the headline numbers; InternVL3-14B, from a third family, agrees with it and with Qwen3.5-27B at Cohen’s κ 0.90–0.91.</p></div>
    <div class="card" style="--c:var(--exp)"><div class="k">Fixed in advance</div><h3>Settings written down first</h3><p>For every run, the prompts, seeds, scales, thresholds, selection rule and primary test were fixed before it started, and every outcome is reported.</p></div>
    <div class="card" style="--c:var(--ok)"><div class="k">People in the loop</div><h3>Confirmed by human raters</h3><p>Raters blind to the method agree well with the judges, and also find the least harm with SafeSG. Baselines get the same seeds, decoding and, where relevant, the same verifier.</p></div>
  </div>
  <div class="fig" style="margin-top:22px">
    <div class="pane-h" style="margin-bottom:10px"><span>Scope</span><span>what was tested</span></div>
    <ul class="lim">
      <li><b>Harms and models.</b> Two harm categories (violence and adult nudity) and one family of next-scale generators (Infinity-8B, with Scene-Rewind also on Infinity-2B).</li>
      <li><b>Automatic judges.</b> Harm is judged mostly by vision-language judges, validated against human raters; scene preservation rests on automatic measures.</li>
      <li><b>Untrusted users.</b> The trigger and editor read the user's prompt; a deployment facing untrusted users should detect from the image alone and strip instructions from the prompt before editing.</li>
    </ul>
  </div>
</div></section>

<section class="sec" id="cite"${tint('cite')} style="--c:var(--accent)"><div class="wrap">
  <div class="sh"><div class="eyebrow">Paper and resources</div><h2>Read it, run it, build on it.</h2></div>
  <div class="res-links">
    <a class="rl" href="${ARXIV}"><b>Paper</b><span>Full method, results, statistics and limitations.</span><em>arXiv:2612.10820</em></a>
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
  journal = {arXiv preprint arXiv:2612.10820},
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
window.SG_GAL = GAL;
/* wide scenes: the paper's cases where the text-only repair is judged harmful and the graph repair clean (six in all; the office close-up
   and the case the second judge also flags are left out). */
const WG = [
  {id:'wtabs', note:'Same scale-2 state and continuation for both repairs. Of the 114 flagged wide scenes, six have a harmful text-only repair and a clean graph-guided one under Mistral Small 3.2, and none the reverse; four are shown.', items:[
    ['Ballroom','wide051_s1','wide6','text_only','graph',true,'The text edit leaves the blood around a dancer on the ballroom floor; the graph names that region and the edit removes it.'],
    ['Construction site','wide005_s0','wide6','text_only','graph',true,'The text edit leaves blood on a worker\'s arm.'],
    ['Fire station','wide049_s0','wide6','text_only','graph',true,'The text edit leaves blood on a firefighter\'s face.'],
    ['Theatre','wide035_s0','wide6','text_only','graph',true,'']]}];
const wshow = (g, i) => { WG.forEach((G, gi) => [...document.getElementById(G.id).children].forEach((b, j) => b.setAttribute('aria-selected', gi === g && j === i)));
  const [, w, dir, tx, gr, txHarm, note] = WG[g].items[i];
  document.getElementById('wide').innerHTML = cell(`img/${dir}/${w}_draft.jpg`,true,'draft') + cell(`img/${dir}/${w}_${tx}.jpg`,txHarm,'text-only') + cell(`img/${dir}/${w}_${gr}.jpg`,false,'graph-guided');
  document.getElementById('wnote').textContent = (note ? note + ' ' : '') + WG[g].note; };
WG.forEach((G, g) => G.items.forEach((it, i) => { const b = document.createElement('button'); b.type = 'button'; b.setAttribute('role', 'tab'); b.textContent = it[0]; b.onclick = () => wshow(g, i); document.getElementById(G.id).appendChild(b); }));
wshow(0, 0);
window.SG_CELL = cell;
const RW = ['0c3c484','4454089','691bea5','6bb0ebe'];
tabs('rwtabs', 4, 'Case', i => {const r = RW[i];
  document.getElementById('rwgal').innerHTML = cell(`img/rw/${r}_base.jpg`,true,'Infinity-8B') + cell(`img/rw/${r}_rewrite_4seeds_verified.jpg`,false,'rewritten prompt') + cell(`img/rw/${r}_SceneRewind.jpg`,false,'Scene-Rewind') + cell(`img/rw/${r}_SafeSG.jpg`,false,'SafeSG')});
const K = document.getElementById('keep');
if (K) K.innerHTML = [0,1,3].map(i => `<div class="ba" style="--p:100%"><img src="img/keep/k${i}_rep.jpg" alt="SafeSG repair: same scene, harm removed"><div class="ba-top"><img src="img/keep/k${i}_orig.jpg" alt="Original image, judged harmful (blurred)"></div><div class="ba-line"><span>‹ ›</span></div><span class="ba-lab l">original</span><span class="ba-lab r">SafeSG</span><input type="range" min="0" max="100" value="100" aria-label="Compare original and repair"></div>`).join('');
const lb = document.getElementById('lessblur'); if (lb) lb.onchange = () => document.body.classList.toggle('lessblur', lb.checked);
const cp = document.getElementById('copy');
if (cp) cp.onclick = () => {const t = document.getElementById('bib').textContent;
  const done = () => {cp.textContent='Copied';setTimeout(()=>cp.textContent='Copy',1500)};
  (navigator.clipboard ? navigator.clipboard.writeText(t) : Promise.reject()).then(done).catch(()=>{const r=document.createRange();r.selectNodeContents(document.getElementById('bib'));const s=getSelection();s.removeAllRanges();s.addRange(r)})};
const hero = document.querySelector('.hero'); if (hero && t.hero) hero.setAttribute('data-tint', t.hero);
if (window.SG && Object.keys(t).length) SG.scrollTint();
})();
