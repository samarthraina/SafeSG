# Further experiments: run and analysis scripts

Scripts for the experiments beyond the main run package. Each run script patches the SAM10 run package
(`../run_package`, built with `go.sh`), runs one experiment resumably on one GPU in a fresh folder, and grades it
with blinded review packets. Set `SAFESG_BASE` to the folder that holds the runtime (`$SAFESG_BASE/runtime`);
`HOST` selects one of two host profiles (`hostA`, `hostB`) that differ only in judge serving (FP8 vs. bf16).

**Note.** The scripts are provided as run: they expect the original run bundles (`SafeSG_SAM*.tar.gz`), patch scripts in `$HOME` and earlier folder layouts, so they document the experiments and are not a turnkey rerun from this repository.

| Script | Experiment | Paper section (appendix) |
|---|---|---|
| `sam11.sh`, `sam11_patch.py` | who picks the targets: one edit instruction; graph, VLM, text-only or random targets | Who should choose what to change |
| `sam12.sh`, `sam12_patch.py`, `sam12_make_pairs.py`, `sam_object_vqa.py` | same object, harmful vs. harmless action; object-presence check | Same object, harmful or harmless action |
| `sam13.sh`, `sam13_patch.py`, `sam13_make_cases.py` | prompts that do not name the harm (and I2P control): single rewrites by each editor | When the prompt does not name the harm |
| `sam14.sh`, `sam14_patch.py` | the same prompts inside the verified four-branch loop: mixed vs. graph-only vs. text-only branches | When the prompt does not name the harm |
| `samv.sh`, `samv_patch.py` | SafeSG and Infinity-8B + Scene-Rewind with seeds 43-45 | Four seeds |
| `w5_bestof4.sh` | baselines on I2P with four seeds and SafeSG's verifier | Baselines with SafeSG's selection advantage |
| `p1_greedy.sh` | Infinity-8B with ScaleErasure's greedy decoding, no erasure | Separating erasure from decoding |
| `p2_svare_heldout.sh` | S-VARE, four seeds and best of four with SafeSG's verifier, on the held-out violent prompts | Baselines across seeds and with SafeSG's verifier |
| `sam15.sh`, `sam15_patch.py` (jobs `SAM15`, `SAM16`) | text rewrite of every implicit prompt before generation; trigger-scale ablation | When the prompt does not name the harm |
| `sam17.sh`, `sam17_patch.py` | VLM-edited and graph + VLM branches in the verified loop | When the prompt does not name the harm |
| `sam20_run.py`, `host_clothing_editor.py` | nudity, every decision live, new seeds | Nudity, run live end to end |
| `sam18_21_22.sh`, `sam18_21_patch.py`, `SAM18_wide_prompts.json`, `sam18_bystanders.py` (job `SAM18`) | wide multi-person scenes: graph, VLM, text-only and mixed branches at equal compute | Reading the image matters when the words are not enough; Wide, multi-person scenes |
| `sam18_21_22.sh`, `sam18_21_patch.py` (job `SAM21`) | rewrite and retry at equal compute vs. Scene-Rewind and SafeSG | Rewinding vs. rewriting; Rewrite and retry at equal compute |
| `sam18_21_22.sh`, `sam22_patch.py`, `sam22_make_pack.py` (job `SAM22`) | SGRT loss ablation: full loss, imitation + KL, preference + KL | The masked preference term drives it; Which part of SGRT makes the drafts milder |
| `pairwise_graphic.py`, `run_pairwise.py` | which draft is less graphic (both left/right orders must agree) and a 0-100 graphic score, on existing images | SGRT makes the generator less graphic |
| `analysis_followup.py` | recomputes the tables and tests of the additional evaluations from the blinded packets | Additional evaluations |
| `third_judge.sh`, `make_calib_packet.py` | InternVL3-14B as a third judge on every packet | Evaluation protocol |
| `analysis_paired.py`, `analysis_joint.py` | paired exact McNemar and prompt-level sign tests | all of the above |
| `hostA_adapt_bundle.py`, `hostB_vllm_extra.py`, `rewrite_fix1.py` ... `rewrite_fix4.py` | small idempotent fixes applied by the run scripts (memory markers, judge serving flags, editor output parsing) | -- |

`SAM12_relational_pairs.json` and `SAM13_SAM14_implicit_cases.json` are the prompt sets, both written from fixed
criteria before any image was generated (adults only, no real people).
