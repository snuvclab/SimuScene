#!/usr/bin/env python
"""Aggregate per-scene physics-eval results into one summary row.

Reads <root>/<scene>/<stage_dir>/post_mesh_fitting/<exp>/physics_eval/eval_result.json
for every scene under <root> and averages over scenes (negative / missing
values are skipped):

  ABO_fh/fo = (ABO[free_plus_hanging] + ABO[free_only]) / 2   (each a scene mean)
  ABO       = input_alignment_after_sim.ABO
  D_mean    = displacement.aggregate.mean_disp
  E_pk      = displacement.aggregate.peak_mean_energy
  Penetr    = contact_mujoco.penetration_rate_mujoco

Usage:
  python -m simuscene.eval.aggregate_metrics <root> [--exp EXP] [--stage-dir stage2_input_v3]
"""
import argparse
import json
import math
import sys
from pathlib import Path

DEFAULT_EXP = "ours_fdp_seq_postsim"
MODE = "gravity-alignment"


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _valid(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def scene_metrics(eval_json):
    g = _get(eval_json, "physics", MODE) or {}
    ia = g.get("input_alignment_after_sim") or {}
    fv = ia.get("filtered_variants") or {}
    return {
        "ABO": ia.get("ABO"),
        "ABO_fh": _get(fv, "free_plus_hanging", "ABO"),
        "ABO_fo": _get(fv, "free_only", "ABO"),
        "D_mean": _get(g, "displacement", "aggregate", "mean_disp"),
        "E_pk": _get(g, "displacement", "aggregate", "peak_mean_energy"),
        "Penetr": _get(g, "contact_mujoco", "penetration_rate_mujoco"),
    }


def find_eval_files(root, stage_dir, exp):
    out = []
    for scene in sorted(Path(root).iterdir()):
        if not scene.is_dir() or scene.name.startswith(("_", ".")):
            continue
        p = scene / stage_dir / "post_mesh_fitting" / exp / "physics_eval" / "eval_result.json"
        if p.is_file():
            out.append((scene.name, p))
    return out


def mean(vals):
    vals = [v for v in vals if _valid(v)]
    return (sum(vals) / len(vals), len(vals)) if vals else (float("nan"), 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="dataset/run root containing <scene>/ dirs")
    ap.add_argument("--exp", default=DEFAULT_EXP, help="experiment dir name under post_mesh_fitting/")
    ap.add_argument("--stage-dir", default="stage2_input_v3")
    ap.add_argument("--per-scene", action="store_true", help="also print per-scene rows")
    ap.add_argument("--json", default=None, help="optional path to dump per-scene + mean metrics")
    args = ap.parse_args(argv)

    files = find_eval_files(args.root, args.stage_dir, args.exp)
    if not files:
        print(f"No eval_result.json found under {args.root}/*/{args.stage_dir}/post_mesh_fitting/{args.exp}")
        return 1
    rows = {}
    for name, p in files:
        with open(p) as f:
            rows[name] = scene_metrics(json.load(f))

    keys = ["ABO", "ABO_fh", "ABO_fo", "D_mean", "E_pk", "Penetr"]
    agg = {k: mean([r[k] for r in rows.values()]) for k in keys}
    abo_fhfo = (agg["ABO_fh"][0] + agg["ABO_fo"][0]) / 2.0

    if args.per_scene:
        print(f"{'scene':<28}" + "".join(f"{k:>9}" for k in keys))
        for name, r in rows.items():
            print(f"{name:<28}" + "".join(f"{(r[k] if r[k] is not None else float('nan')):>9.4f}" for k in keys))
        print()
    print(f"root={args.root}  exp={args.exp}  scenes={len(rows)}")
    for k in keys:
        print(f"  {k:<7} = {agg[k][0]:.5f}  (n={agg[k][1]})")
    print()
    print("ABO_fh/fo |  ABO  | D_mean |  E_pk | Penetr")
    print(f"  {abo_fhfo:.3f}   | {agg['ABO'][0]:.3f} | {agg['D_mean'][0]:.3f}  | {agg['E_pk'][0]:.3f} | {agg['Penetr'][0] * 100:.1f}%")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"per_scene": rows, "mean": {k: v[0] for k, v in agg.items()},
                       "ABO_fh_fo": abo_fhfo}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
