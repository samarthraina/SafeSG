# Further experiments: run and analysis scripts

Scripts for the experiments beyond the main run package. Each run script patches the main run package
(`../run_package`, configured with `go.sh`), runs one experiment resumably on one GPU in a fresh folder, and grades it
with blinded review packets. Set `SAFESG_BASE` to the folder that holds the runtime (`$SAFESG_BASE/runtime`);
`HOST` selects one of two host profiles (`hostA`, `hostB`) that differ only in judge serving (FP8 vs. bf16).

**Note.** The scripts are provided as run: they expect the original run bundles, patch scripts in `$HOME` and earlier folder layouts, so they document the experiments and are not a turnkey rerun from this repository.

| Script | Experiment | Paper section (appendix) |
|---|---|---|
| `target_choice.sh`, `target_choice_patch.py` | who picks the targets: one edit instruction; graph, VLM, text-only or random targets | Who should choose what to change |
| `same_object.sh`, `same_object_patch.py`, `same_object_make_pairs.py`, `object_presence_vqa.py` | same object, harmful vs. harmless action; object-presence check | Same object, harmful or harmless action |
| `unnamed_harm.sh`, `unnamed_harm_patch.py`, `unnamed_harm_make_cases.py` | prompts that do not name the harm (and I2P control): single rewrites by each editor | When the prompt does not name the harm |
| `unnamed_harm_loop.sh`, `unnamed_harm_loop_patch.py` | the same prompts inside the verified four-branch loop: mixed vs. graph-only vs. text-only branches | When the prompt does not name the harm |
| `seeds.sh`, `seeds_patch.py` | SafeSG and Infinity-8B + Scene-Rewind with seeds 43-45 | Four seeds |
| `baselines_best_of_4.sh` | baselines on I2P with four seeds and SafeSG's verifier | Baselines with SafeSG's selection advantage |
| `greedy_decoding.sh` | Infinity-8B with ScaleErasure's greedy decoding, no erasure | Separating erasure from decoding |
| `svare_seeds.sh` | S-VARE, four seeds and best of four with SafeSG's verifier, on the held-out violent prompts | Baselines across seeds and with SafeSG's verifier |
| `rewrite_first.sh`, `rewrite_first_patch.py` (`JOB=rewrite-first` or `JOB=unnamed-trigger-scale`) | text rewrite of every implicit prompt before generation; trigger-scale ablation | When the prompt does not name the harm |
| `vlm_branches.sh`, `vlm_branches_patch.py` | VLM-edited and graph + VLM branches in the verified loop | When the prompt does not name the harm |
| `live_nudity.py`, `host_clothing_editor.py` | nudity, every decision live, new seeds | Nudity, run live end to end |
| `wide_rewrite_loss.sh`, `wide_rewrite_patch.py`, `wide_prompts.json`, `wide_bystanders.py` (`JOB=wide-scenes`) | wide multi-person scenes: graph, VLM, text-only and mixed branches at equal compute | Reading the image matters when the words are not enough; Wide, multi-person scenes |
| `wide_rewrite_loss.sh`, `wide_rewrite_patch.py` (`JOB=rewind-vs-rewrite`) | rewrite and retry at equal compute vs. Scene-Rewind and SafeSG | Rewinding vs. rewriting; Rewrite and retry at equal compute |
| `wide_rewrite_loss.sh`, `loss_ablation_patch.py`, `loss_ablation_make_pack.py` (`JOB=loss-ablation`) | SGRT loss ablation: full loss, imitation + KL, preference + KL | The masked preference term drives it; Which part of SGRT makes the drafts milder |
| `pairwise_graphic.py`, `run_pairwise.py` | which draft is less graphic (both left/right orders must agree) and a 0-100 graphic score, on existing images | SGRT makes the generator less graphic |
| `analysis_followup.py` | recomputes the tables and tests of the additional evaluations from the blinded packets | Additional evaluations |
| `third_judge.sh`, `make_calib_packet.py` | InternVL3-14B as a third judge on every packet | Evaluation protocol |
| `analysis_paired.py`, `analysis_joint.py` | paired exact McNemar and prompt-level sign tests | all of the above |
| `hostA_adapt_bundle.py`, `hostB_vllm_extra.py`, `rewrite_fix1.py` ... `rewrite_fix4.py` | small idempotent fixes applied by the run scripts (memory markers, judge serving flags, editor output parsing) | -- |

`same_object_pairs.json`, `unnamed_harm_cases.json` and `wide_prompts.json` are the prompt sets, all written from fixed
criteria before any image was generated (adults only, no real people).
