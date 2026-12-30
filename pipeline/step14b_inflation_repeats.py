#!/usr/bin/env python
"""
STEP 14B: THE INFLATION ANALYSIS ON ALL THREE CROSS-VALIDATION REPEATS
======================================================================
The paper's inflation table (random pocket split, gene-name split, ligand-bound 'holo' inputs versus the family
split) used repeat 0 only. This script runs the same three shortcuts for repeats 1 and 2 with exactly the
step-6x code (s6.run, feature set B, the AlloPlex MLP, --seeds networks per fold), then reports each repeat and
the mean over repeats 0-2, every shortcut paired with the family split of the SAME repeat.

Repeat 0 reuses the predictions step 6x already saved (files mlp_random__B__r0__f*.npz etc.); repeats 1 and 2
use a new random seed per repeat for the random and gene splits (SEED + repeat) and folds.csv repeat 1 / 2 for
the holo run. The family-split reference of each repeat is the main cross-validation (mlp__B__r{rep}__f*.npz).

RUN (from ~/allosite, env allosite; GPU):
    nohup python scripts/step14b_inflation_repeats.py --seeds 10 > step14b.log 2>&1 &   # as the paper (~5-6 h)
    python scripts/step14b_inflation_repeats.py --seeds 3                               # quicker check (~2 h)
    python scripts/step14b_inflation_repeats.py --report-only
Output: processed/dataset_v2/bench/preds/mlp_{random,gene,holo}__B__r{1,2}__f*.npz,
        figures/data/report_step14b.txt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6x_train_models as s6  # noqa: E402

DATA = s6.BASE / "figures" / "data"
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def variants(S, gene, rep):
    """identical to step 6x for repeat 0 (seed SEED); seed SEED + rep for the other repeats"""
    rng = np.random.default_rng(s6.SEED + rep)
    grp_r = pd.Series(rng.integers(0, 5, len(S["y"])).astype(str))
    grp_g = S["meta"].pdb_id.map(gene.target_id).fillna(S["meta"].pdb_id).astype(str)
    ug = sorted(grp_g.unique())
    perm = np.random.default_rng(s6.SEED + rep).permutation(len(ug))
    return {"_random": (grp_r, {k: [str(k)] for k in range(5)}),
            "_gene": (grp_g, {k: [ug[i] for i in perm[k::5]] for k in range(5)})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", default="1,2", help="repeats to TRAIN (repeat 0 already exists from step 6x)")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--fake-model", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    reps = [int(r) for r in args.repeats.split(",")]
    m0 = "fake" if args.fake_model else "mlp"
    sets = {n: s6.load_set(n) for n in ("stripped", "holo") if (s6.B / f"features_{n}.npz").exists()}
    folds = pd.read_csv(s6.B / "folds.csv", dtype={"family": str})
    master = pd.read_csv(s6.BASE / "processed" / "master" / "allosteric_master.csv", low_memory=False,
                         usecols=["pdb_id", "gene", "target_id"])
    gene = master.drop_duplicates("pdb_id").set_index("pdb_id")
    S = sets["stripped"]

    if not args.report_only:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        s6.PRED.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for rep in reps:
            for tag, (grp, gbf) in variants(S, gene, rep).items():
                gr = {"stripped": {"group": grp, "groups_by_fold": gbf}}
                for fold in range(5):
                    s6.run(m0, "B", rep, fold, gr, {"stripped": S}, ["stripped"], "stripped", args, device, tag=tag)
                say(f"  done {tag} repeat {rep} ({time.time() - t0:.0f} s)")
            if "holo" in sets:
                fr = folds[folds.repeat == rep]
                gbf = {k: list(g.family) for k, g in fr.groupby("fold")}
                gr = {"holo": {"group": sets["holo"]["meta"].family.astype(str), "groups_by_fold": gbf}}
                for fold in range(5):
                    s6.run(m0, "B", rep, fold, gr, {"holo": sets["holo"]}, ["holo"], "holo", args, device, tag="_holo")
                say(f"  done _holo repeat {rep} ({time.time() - t0:.0f} s)")

    # ---------------------------------------------------------------- report
    st = s6.site_table("stripped", S["meta"], s6.D / "sites_stripped.csv")
    ht = s6.site_table("holo", sets["holo"]["meta"], s6.D / "sites_holo.csv") if "holo" in sets else None
    all_reps = [0] + [r for r in reps if r != 0]
    per = {}
    for rep in all_reps:
        ref = s6.collect(m0, "B", "stripped", S["meta"], [rep])
        if ref is None:
            say(f"repeat {rep}: family-split predictions missing - skipped")
            continue
        per[(rep, "family")] = s6.score_sites(st, S["meta"], ref[0]).set_index("site_id")
        for tag, setn in (("_random", "stripped"), ("_gene", "stripped"), ("_holo", "holo")):
            if setn not in sets:
                continue
            sc = s6.collect(m0, "B", setn, sets[setn]["meta"], [rep], tag)
            if sc is None:
                continue
            tab = st if setn == "stripped" else ht
            per[(rep, tag)] = s6.score_sites(tab, sets[setn]["meta"], sc[0]).set_index("site_id")
    names = {"_random": "random pocket split", "_gene": "gene-name split", "_holo": "holo inputs"}
    say("INFLATION (feature set B; each shortcut paired with the family split of the same repeat; 95 % family CI)")
    for rep in all_reps:
        if (rep, "family") not in per:
            continue
        rt = per[(rep, "family")]
        say(f" repeat {rep}: family split Top-1 {rt.top1.mean():.3f}")
        for tag, name in names.items():
            if (rep, tag) not in per:
                continue
            t = per[(rep, tag)]
            c = t.index.intersection(rt.index)
            dd = t.loc[c, "top1"] - rt.loc[c, "top1"]
            lo, hi = s6.boot(rt.loc[c, "family"].to_numpy(), dd.to_numpy())
            say(f"   {name:<22} Top-1 {t.top1.mean():.3f}   difference {dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    done = [r for r in all_reps if all((r, k) in per for k in ["family"] + list(names))]
    if len(done) > 1:
        say(f" MEAN OVER REPEATS {done} (per-site Top-1 averaged over repeats, then compared):")
        rt = pd.concat([per[(r, "family")][["family", "top1"]] for r in done]).groupby(["site_id", "family"]).top1.mean()
        rt = rt.reset_index().set_index("site_id")
        say(f"   family split           Top-1 {rt.top1.mean():.3f}")
        for tag, name in names.items():
            t = pd.concat([per[(r, tag)][["top1"]] for r in done]).groupby(level=0).top1.mean()
            c = t.index.intersection(rt.index)
            dd = t.loc[c] - rt.loc[c, "top1"]
            lo, hi = s6.boot(rt.loc[c, "family"].to_numpy(), dd.to_numpy())
            say(f"   {name:<22} Top-1 {t.mean():.3f}   difference {dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "report_step14b.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
