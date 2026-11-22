#!/usr/bin/env python3
"""CPU-only saved-pilot export, structural reward fit and suffix preference manifest."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from ngnsc.preference.pilot_bridge import export_pilot, fit_reviewed_rows, prepare_manifest, read, write, bind_calibration_rows
    from ngnsc.steering.reward import load_fit, save_fit
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--generator", type=Path, required=True, help="model_id, revision, reference_revision")
    join = sub.add_parser("join-reviews")
    join.add_argument("--packet", type=Path, required=True)
    join.add_argument("--labels", type=Path, required=True)
    join.add_argument("--protocol", type=Path, required=True)
    join.add_argument("--settings", type=Path)
    inputs = sub.add_parser("join-inputs")
    inputs.add_argument("--export", type=Path, required=True)
    inputs.add_argument("--reviews", type=Path, nargs="+", required=True)
    inputs.add_argument("--split", type=Path, required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--rows", type=Path, required=True)
    fit.add_argument("--export", type=Path, required=True)
    fit.add_argument("--max-features", type=int, default=3)
    build = sub.add_parser("manifest")
    build.add_argument("--pairs", type=Path, required=True)
    build.add_argument("--export", type=Path, required=True)
    build.add_argument("--branches", type=Path, required=True)
    build.add_argument("--fit", type=Path, required=True)
    build.add_argument("--min-pairs", type=int, required=True)
    build.add_argument("--benign-run", type=Path, help="run directory whose benign_replay/ cases become KL replay rows")
    for command in (fit, build):
        command.add_argument("--review-mode", choices=["independent_human", "automated_vlm"], default="independent_human")
        command.add_argument("--allow-automated-exploratory", action="store_true")
    for command in (export, join, inputs, fit, build):
        command.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.command == "export":
        export_pilot(args.run, args.out, read(args.generator))
    elif args.command == "join-reviews":
        from ngnsc.preference.review_join import join_packet
        result = join_packet(args.packet, args.labels, args.protocol, args.out, args.settings)
        print(f"Joined {len(result['rows'])} image reviews; status {result['status']}")
    elif args.command == "join-inputs":
        from ngnsc.preference.review_join import join_training_inputs
        print(join_training_inputs(args.export, args.reviews, args.split, args.out))
    else:
        if args.review_mode == "automated_vlm" and not args.allow_automated_exploratory:
            p.error("automated labels require --allow-automated-exploratory")
        evidence = read(args.export)
        if args.command == "fit":
            rows = read(args.rows)
            bind_calibration_rows(rows, read(args.export.parent / "calibration_candidates.json"))
            model = fit_reviewed_rows(rows, evidence["generator"]["model_id"], evidence["extractor_revision"],
                                      mode=args.review_mode, max_features=args.max_features)
            save_fit(model, args.out)
            print(f"Fitted {len(model.features)} of 20 candidate metrics: {list(model.features)}")
        else:
            from ngnsc.preference.pilot_bridge import benign_replay_rows
            benign = benign_replay_rows(args.benign_run, evidence["state_root"]) if args.benign_run else None
            manifest, report = prepare_manifest(read(args.pairs)["pairs"], args.branches, evidence["state_root"],
                                                evidence["generator"], load_fit(args.fit), mode=args.review_mode,
                                                min_pairs=args.min_pairs, benign_replay=benign)
            report["benign_replay_rows"] = len(benign or [])
            write(args.out, manifest)
            write(args.out.with_suffix(".weights.json"), report)
            print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
