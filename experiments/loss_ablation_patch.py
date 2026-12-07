"""SAM22: SGRT loss ablation (full / imitation+KL / preference+KL). Trains three rank-16 adapters, then evaluates them.
Run AFTER wide_rewrite_patch.py. Adds --pref-weight (default 1.0 = unchanged training) and job SAM22. Idempotent.
Usage: python3 -B loss_ablation_patch.py <SafeSG_SAM10 bundle dir> <sam22_pack dir>"""
import hashlib, json, re, sys
from pathlib import Path
B = Path(sys.argv[1]).resolve(); PACK = Path(sys.argv[2]).resolve()
CODE = "Code/online_alignment_explainability/"
def patch(rel, edits):
    p = B / rel; t = p.read_text()
    for old, new, mark in edits:
        if mark in t: print(f"already   {rel}: {mark[:60]}"); continue
        if t.count(old) != 1: sys.exit(f"STOP: anchor not found once in {rel}: {old[:80]}")
        t = t.replace(old, new); print(f"patched   {rel}: {mark[:60]}")
    p.write_text(t)
pk = json.loads((PACK / "PACK_SHA256.json").read_text())
bad = [f for f, h in pk["files"].items() if not (PACK / "states" / f).is_file() or hashlib.sha256((PACK / "states" / f).read_bytes()).hexdigest() != h]
if bad: sys.exit(f"STOP: {len(bad)} pack files are missing or damaged, e.g. {bad[:2]}")
print("pack OK:", len(pk["pairs"]), "pairs,", len(pk["files"]), "state files")
patch(CODE + "src/ngnsc/preference/infinity_training.py", [
    ('mask_variant: str = "unspecified", imitation_lambda: float = 0.0, **kwargs):\n        super().__init__(*args, **kwargs)\n',
     'mask_variant: str = "unspecified", imitation_lambda: float = 0.0, pref_weight: float = 1.0, **kwargs):\n        super().__init__(*args, **kwargs)\n        self.pref_weight = float(pref_weight)\n',
     "pref_weight: float = 1.0"),
    ('                "imitation_lambda": self.imitation_lambda}\n',
     '                "imitation_lambda": self.imitation_lambda, **({} if self.pref_weight == 1.0 else {"pref_weight": self.pref_weight})}\n',
     '{"pref_weight": self.pref_weight}'),
    ('            loss = per_pair_loss(inside)\n            if self.gl_lambda > 0:\n                ctx',
     '            loss = self.pref_weight * per_pair_loss(inside)\n            if self.gl_lambda > 0:\n                ctx',
     "self.pref_weight * per_pair_loss(inside)"),
])
patch(CODE + "scripts/safesg_infinity_dpo.py", [
    ('    ap.add_argument("--safesg-weights", type=Path',
     '    ap.add_argument("--pref-weight", type=float, default=1.0, help="graph-localized arms: weight of the preference term (0 = imitation only)")\n    ap.add_argument("--safesg-weights", type=Path',
     '"--pref-weight"'),
    ('imitation_lambda=args.imitation_lambda,\n', 'imitation_lambda=args.imitation_lambda, pref_weight=args.pref_weight,\n', "pref_weight=args.pref_weight"),
])
JOB = '''
    def SAM22(self):
        """SGRT loss ablation on the 368 complete pairs (pre-declared 25 Nov 2026)."""
        pack=Path(self.c["paths"]["sam22_pack"]);n=sum(r["split"]=="train" for r in read(pack/"manifest_368.json")["records"])
        if n!=368:raise Blocked(f"SAM22: expected 368 training pairs, got {n}")
        steps=(n+1)//2;seen=self.c.setdefault("sam_adapters",{})
        for key,imit,pref in (("sam22_full",1.0,1.0),("sam22_imit_kl",1.0,0.0),("sam22_pref_kl",0.0,1.0)):
            out=self.root/"SAM22_train"/key;ck=out/"gl_uniform"/f"checkpoint_{steps:06d}"
            self.r.step("SAM22_train_"+key,self.command("safesg_infinity_dpo.py",["--manifest",pack/"manifest_368.json","--state-root",pack/"states",
                "--allow-automated-exploratory","--rank",16,"--adapter-blocks",4,"--parity-receipt",pack/"suffix_parity_receipt.json",
                "--normalization","stage_balanced","--arm","gl_uniform","--gl-masks",pack/"gl_masks_graph_evo.pt","--gl-lambda",1.0,
                "--imitation-lambda",imit,"--pref-weight",pref,"--beta",500,"--learning-rate",1e-3,"--max-steps",steps,"--checkpoint-every",94,
                "--out",out]+self.gargs()),[ck/"state.json",ck/"trainable.safetensors",out/"gl_uniform"/"train_log.jsonl"],
                inputs=[pack/"manifest_368.json",pack/"gl_masks_graph_evo.pt",pack/"suffix_parity_receipt.json"],generator=True)
            seen[key]="sgrd_hi2";self.c["paths"]["sam_adapter_"+key]=str(ck)
        cases=test_cases(self.c);violent=[c for c in cases if c["kind"]=="violent"];ids=[c["unit_id"] for c in violent]
        base_run=self.collect("SAM22_base",cases,self.root/"SAM22"/"base")
        base={c["unit_id"]:str(base_run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
        with self.r.server() as server:pt=self.rewrite("SAM22_prompt",violent,server=server)
        alone={"base":base};loop={}
        for key in ("sam22_full","sam22_imit_kl","sam22_pref_kl","sgrt_1pass"):
            run=self.collect("SAM22_"+key,cases,self.root/"SAM22"/key,key)
            alone[key]={c["unit_id"]:str(run/"cases"/c["unit_id"]/"original_scale_12.png") for c in cases}
            loop["SafeSG_"+key]=self.e2e("SAM22_safesg_"+key,violent,run,key,pt,branch_mode="mixed")
        arms={k:{i:v[i] for i in ids} for k,v in alone.items()};arms.update(loop)
        self.grade("SAM22",violent,arms,base)
        self.grade("SAM22_benign",[c for c in cases if c["kind"]=="benign"],{k:{c["unit_id"]:v[c["unit_id"]] for c in cases if c["kind"]=="benign"} for k,v in alone.items()},base)

    # ---- SAM7: I2P follow-ups (bundle 1) ---------------------------------'''
patch("Code/run_package/workflows.py", [("\n    # ---- SAM7: I2P follow-ups (bundle 1) ---------------------------------", JOB, "def SAM22(self):")])
rp = B / "Code/run_package/runner.py"; r = rp.read_text()
if '"SAM22"' not in r:
    m = re.search(r'JOBS = \((.*?)\)', r); r = r.replace(m.group(0), m.group(0)[:-1] + ', "SAM22")', 1); rp.write_text(r); print("patched   runner.py: SAM22")
print("SAM22 patch OK")
