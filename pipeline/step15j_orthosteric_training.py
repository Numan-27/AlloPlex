#!/usr/bin/env python
"""
STEP 15J: CAN THE MODEL BE TAUGHT THE DISTINCTION?
==================================================
Step 15b found that no pocket-based method separates an allosteric site from an orthosteric or cofactor one:
AlloPlex sits at chance and is indistinguishable from fpocket's untrained druggability score. The diagnosis is
that it was never asked to. Training ranked the annotated allosteric pocket above the other pockets of the
structure, and those others were overwhelmingly unannotated cavities; a pocket holding the catalytic machinery
was never labelled as something to rank lower.

This script supplies that supervision and measures what it buys. Two changes, which share one training run:

  HARD NEGATIVES   pockets matching a competing ligand site (cofactor, metal or substrate-like, from step 15b)
                   keep label 0 but carry --weight times the loss of an ordinary negative, so the network pays
                   for ranking a catalytic pocket highly. The allosteric labels are untouched.
  RELATIVE VIEW    --relative appends, for every fpocket descriptor and for pocket size, that pocket's
                   percentile rank among the pockets of its own structure. Discrimination is inherently
                   comparative - the catalytic site tends to be the largest and best-formed pocket present -
                   and the current features are all absolute, so the network cannot see that another pocket
                   in the same structure is bigger or deeper.

Everything else is step 6x unchanged: feature set B, the same folds, the same inner-split rule, the same seeds.
The baseline is step 15a's run, which used the same folds and seeds, so the comparison isolates the change.

Both outcomes are reported, because they can move in opposite directions:
  discrimination   the step 15b rate, paired against the baseline
  as-delivered     the step 15a strict hit@1 and hit@3, paired against the baseline, to show what it costs

RUN (from ~/allosite, env allosite; needs step15a and step15b to have run):
    python scripts/step15j_orthosteric_training.py labels
    nohup python scripts/step15j_orthosteric_training.py train --weight 5 --relative > step15j.log 2>&1 &
    python scripts/step15j_orthosteric_training.py report --weight 5 --relative
Outputs: processed/dataset_v2/bench/competing_pockets_step15j.csv
         processed/dataset_v2/bench/preds_step15j/mlp__{tag}__r{rep}__f{fold}.npz
         figures/data/report_step15j.txt
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6x_train_models as s6  # noqa: E402
import step13_common as c13  # noqa: E402
import step15a_as_delivered as s15a  # noqa: E402
import step15b_orthosteric as s15b  # noqa: E402

BASE, B, D = s6.BASE, s6.B, s6.D
PRED = B / "preds_step15j"
MASK = B / "competing_pockets_step15j.csv"
DATA = BASE / "figures" / "data"
SETS = ("stripped", "partner", "holo")
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def tag_of(args):
    t = f"w{args.weight:g}" + ("_rel" if getattr(args, "relative", False) else "")
    tc = getattr(args, "train_classes", "") or ""
    if tc:
        t += "_tr" + "".join(c.strip()[0] for c in sorted(tc.split(",")) if c.strip())
    return t


def jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 0.0


# ----------------------------------------------------------------------------------------------- labels
def labels(args):
    """which pocket rows match a competing ligand site, and which match an allosteric site"""
    if not s15b.COMP.exists():
        raise SystemExit("run step15b 'ligands' first")
    if not s15a.LABELS.exists():
        raise SystemExit("run step15a 'labels' first")
    T = pd.read_csv(s15b.COMP, low_memory=False, keep_default_na=False)
    L = pd.read_csv(s15a.LABELS, low_memory=False, keep_default_na=False)
    comp = defaultdict(list)
    for r in T.itertuples():
        comp[(r.set, str(r.pdb_id))].append((r.ligand_class, s15a.residue_set(r.residues)))
    out = []
    for n in SETS:
        path = D / f"pockets_{n}.csv"
        if not path.exists():
            continue
        P = pd.read_csv(path, low_memory=False, keep_default_na=False)
        l = L[L.set == n].sort_values("row").reset_index(drop=True)
        if len(l) != len(P):
            raise SystemExit(f"{n}: step15a labels ({len(l)}) and pockets ({len(P)}) disagree")
        allo = (l.sites_primary.astype(str) != "").to_numpy() | \
               l.symmetric_copy.astype(str).str.lower().isin(("true", "1", "1.0", "yes")).to_numpy()
        res = [s15a.residue_set(c) for c in P.residues]
        pdb = P.pdb_id.astype(str).to_numpy()
        is_comp = np.zeros(len(P), bool)
        cls = np.array([""] * len(P), dtype=object)
        dropped = 0
        for p in pd.unique(pdb):
            lig = comp.get((n, p))
            if not lig:
                continue
            idx = np.where(pdb == p)[0]
            for c, lr in lig:
                best, bj = None, args.min_j
                for i in idx:
                    v = jaccard(res[i], lr)
                    if v >= bj:
                        best, bj = i, v
                if best is None:
                    continue
                if allo[best]:                       # the modulator, or something sharing its pocket
                    dropped += 1
                    continue
                is_comp[best] = True
                cls[best] = c
        say(f"{n}: {int(is_comp.sum())} pockets match a competing ligand site "
            f"({dropped} dropped for sitting in an allosteric pocket); "
            f"allosteric pockets {int(allo.sum())}")
        out.append(pd.DataFrame({"set": n, "row": np.arange(len(P)), "pdb_id": pdb,
                                 "is_competing": is_comp, "competing_class": cls, "is_allosteric": allo}))
    pd.concat(out).to_csv(MASK, index=False)
    say(f"wrote {MASK}")
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "report_step15j_labels.txt").write_text("\n".join(LOG) + "\n")


# ----------------------------------------------------------------------------------------------- features
def relative_block(S):
    """percentile rank of every fpocket descriptor and of pocket size within the pocket's own structure"""
    fp = np.asarray(S["fp"], float)
    size = S["meta"]["n_pocket_residues"].to_numpy(float)[:, None]
    X = np.c_[fp, size]
    pdb = S["meta"].pdb_id.astype(str).to_numpy()
    out = np.zeros_like(X)
    for p in pd.unique(pdb):
        i = np.where(pdb == p)[0]
        if len(i) == 1:
            out[i] = 0.5
            continue
        for j in range(X.shape[1]):
            out[i, j] = (stats.rankdata(X[i, j]) - 1) / (len(i) - 1)
    return out


def matrix(S, rows, rel):
    esm, other = s6.matrix(S, "B", rows)
    if rel is not None:
        other = np.c_[other, rel[rows]]
    return esm, other


# ----------------------------------------------------------------------------------------------- train
def run_fold(rep, fold, sets, groups, cmask, rels, args, device):
    out = PRED / f"mlp__{tag_of(args)}__r{rep}__f{fold}.npz"
    if out.exists():
        return
    S, g = sets["stripped"], groups["stripped"]
    lab = S["y"] >= 0
    test_g = set(g["groups_by_fold"][fold])
    is_test = g["group"].isin(test_g).to_numpy()
    train_groups = sorted(set(g["group"][~is_test & lab]))
    rng = np.random.default_rng(s6.SEED + 1000 * rep + fold)
    inner = set(rng.choice(train_groups, max(1, int(s6.INNER_FRAC * len(train_groups))), replace=False))
    is_inner = g["group"].isin(inner).to_numpy()
    tr = np.where(lab & ~is_test & ~is_inner)[0]
    va = np.where(lab & ~is_test & is_inner)[0]
    evals = list(sets)
    tests = {en: np.where(groups[en]["group"].isin(test_g).to_numpy())[0] for en in evals}
    parts = [matrix(S, va, rels.get("stripped"))] + \
            [matrix(sets[en], tests[en], rels.get(en)) for en in evals]
    Xtr, Xva, *Xt = s6.standardise(matrix(S, tr, rels.get("stripped")), *parts)
    w = np.ones(len(tr), np.float32)
    hard = cmask["stripped"][tr] & (S["y"][tr] == 0)
    w[hard] = args.weight
    members = c13.train_members(Xtr, S["y"][tr], Xva, S["y"][va], range(args.seeds), device, weights=w)
    preds = [np.zeros(len(x)) for x in Xt]
    for _s, state, _best in members:
        m = c13.load_state(state, Xtr.shape[1], device)
        for k, X in enumerate(Xt):
            preds[k] += c13.predict(m, X, device) / len(members)
    np.savez(out, **{f"{en}_rows": tests[en] for en in evals},
             **{f"{en}_pred": p for en, p in zip(evals, preds)})
    return int(hard.sum()), len(tr)


def train(args):
    import torch
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if not MASK.exists():
        raise SystemExit("run 'labels' first")
    PRED.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(MASK, low_memory=False)
    sets = {n: s6.load_set(n) for n in SETS if (B / f"features_{n}.npz").exists()}
    cmask, rels = {}, {}
    for n, S in sets.items():
        m = M[M.set == n].sort_values("row")
        if len(m) != len(S["meta"]):
            raise SystemExit(f"{n}: mask and features disagree; rerun 'labels'")
        cmask[n] = m.is_competing.astype(bool).to_numpy()
        if getattr(args, "train_classes", ""):
            keep = {c.strip() for c in args.train_classes.split(",") if c.strip()}
            cmask[n] = cmask[n] & m.competing_class.astype(str).isin(keep).to_numpy()
        if args.relative:
            rels[n] = relative_block(S)
    say(f"tag {tag_of(args)}: hard-negative weight {args.weight}, "
        f"relative features {'on' if args.relative else 'off'}, {args.seeds} seeds, device {device}")
    say(f"competing pockets among training-eligible rows: "
        f"{int((cmask['stripped'] & (sets['stripped']['y'] == 0)).sum())}")
    folds = pd.read_csv(B / "folds.csv", dtype={"family": str})
    for rep in [int(r) for r in args.repeats.split(",")]:
        gb = {k: list(g.family) for k, g in folds[folds.repeat == rep].groupby("fold")}
        groups = {n: {"group": S["meta"].family.astype(str), "groups_by_fold": gb} for n, S in sets.items()}
        for fold in range(5):
            got = run_fold(rep, fold, sets, groups, cmask, rels, args, device)
            say(f"  repeat {rep} fold {fold} done" + (f" ({got[0]} hard of {got[1]} training rows)" if got else ""))
    (DATA / "report_step15j_train.txt").write_text("\n".join(LOG) + "\n")


# ----------------------------------------------------------------------------------------------- report
def collect(tag, set_name, n_rows, repeats):
    acc, cnt = np.zeros(n_rows), np.zeros(n_rows)
    for rep in repeats:
        for fold in range(5):
            f = PRED / f"mlp__{tag}__r{rep}__f{fold}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            if f"{set_name}_rows" not in z:
                continue
            r = z[f"{set_name}_rows"]
            acc[r] += z[f"{set_name}_pred"]
            cnt[r] += 1
    out = np.full(n_rows, np.nan)
    np.divide(acc, cnt, out=out, where=cnt > 0)
    return out


def paired(name, a, b, fam, unit):
    d = np.asarray(a, float) - np.asarray(b, float)
    fam = np.asarray(fam)
    pt = np.mean([d[fam == f].mean() for f in np.unique(fam)])
    lo, hi = s15a.boot_family(fam, d)
    star = "" if lo <= 0 <= hi else "  *"
    say(f"    {name:<34} {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}   n={len(d)} {unit}")


def report(args):
    tag = tag_of(args)
    repeats = [int(r) for r in args.repeats.split(",")]
    missing = [1 for rep in repeats for f in range(5) if not (PRED / f"mlp__{tag}__r{rep}__f{f}.npz").exists()]
    if missing:
        raise SystemExit(f"predictions incomplete for tag {tag}: {len(missing)} fold files missing")
    M = pd.read_csv(MASK, low_memory=False)
    sets = {n: s6.load_set(n) for n in ("stripped", "partner") if (B / f"features_{n}.npz").exists()}
    say(f"STEP 15J: orthosteric supervision, tag {tag}, repeats {repeats}")
    say("baseline is step 15a (same folds, same seeds, no orthosteric supervision)")

    new, base, mask, fams, rows_of = {}, {}, {}, {}, {}
    for n, S in sets.items():
        meta = S["meta"]
        new[n] = collect(tag, n, len(meta), repeats)
        base[n] = s15a.collect_all(n, len(meta), repeats)
        m = M[M.set == n].sort_values("row").reset_index(drop=True)
        if getattr(args, "classes", ""):
            keep = {c.strip() for c in args.classes.split(",") if c.strip()}
            m = m.assign(is_competing=m.is_competing.astype(bool)
                         & m.competing_class.astype(str).isin(keep))
            say(f"  {n}: competing sites restricted to {sorted(keep)}: "
                f"{int(m.is_competing.sum())} pockets")
        mask[n] = m
        fams[n] = meta.family.astype(str).to_numpy()
        a = meta.pdb_id.astype(str).to_numpy()
        rows_of[n] = {p: np.where(a == p)[0] for p in pd.unique(a)}

    held = s15a.structures(sets, rows_of)
    held = {k: v for k, v in held.items() if k[0] in sets and k[1] in rows_of[k[0]]}
    fam_of = {k: fams[k[0]][rows_of[k[0]][k[1]]][0] for k in held}

    # ---- discrimination, the step 15b question
    say("")
    say("DISCRIMINATION: allosteric site ranked above a competing ligand site (chance 0.5)")
    wins = {"baseline": {}, tag: {}}
    for key in held:
        n, pdb = key
        r = rows_of[n][pdb]
        m = mask[n].iloc[r]
        allo = m.is_allosteric.astype(bool).to_numpy()
        comp = m.is_competing.astype(bool).to_numpy()
        if not allo.any() or not comp.any():
            continue
        for lab, sc in (("baseline", base[n][r]), (tag, new[n][r])):
            s = np.asarray(sc, float)
            ok = np.isfinite(s)
            if not ok.any():
                continue
            order = np.argsort(-np.where(ok, s, -np.inf))
            ra = next((i for i, j in enumerate(order) if allo[j]), None)
            rc = next((i for i, j in enumerate(order) if comp[j]), None)
            if ra is not None and rc is not None:
                wins[lab][key] = int(ra < rc)
    common = sorted(set(wins["baseline"]) & set(wins[tag]))
    if not common:
        raise SystemExit("no structure has both an allosteric site and a competing site of the requested "
                         "class - widen or drop --classes")
    fam = np.array([fam_of[k] for k in common])
    for lab in ("baseline", tag):
        v = np.array([wins[lab][k] for k in common], float)
        rate = np.mean([v[fam == f].mean() for f in np.unique(fam)])
        lo, hi = s15a.boot_family(fam, v)
        say(f"  {lab:<12} {rate:.3f} [{lo:.3f}, {hi:.3f}] family-weighted, {v.mean():.3f} over {len(v)} structures")
    say("  paired change:")
    paired("discrimination", [wins[tag][k] for k in common], [wins["baseline"][k] for k in common],
           fam, "structures")

    if getattr(args, "by_provenance", False):
        say("")
        say("DISCRIMINATION BY STRUCTURE PROVENANCE")
        say("     partner = the modulator was never present in this structure.")
        say("     stripped = a holo structure with the modulator removed, so the pocket may keep its")
        say("     imprint. The partner half is the honest test of whether the supervision transfers.")
        for n in sorted({k[0] for k in common}):
            subk = [k for k in common if k[0] == n]
            if len(subk) < 10:
                say(f"  {n}: only {len(subk)} structures hold both an allosteric and a competing site; "
                    f"too few to report")
                continue
            f2 = np.array([fam_of[k] for k in subk])
            say("")
            say(f"  {n}: {len(subk)} structures in {len(np.unique(f2))} families")
            for lab in ("baseline", tag):
                v = np.array([wins[lab][k] for k in subk], float)
                rate = np.mean([v[f2 == f].mean() for f in np.unique(f2)])
                lo, hi = s15a.boot_family(f2, v)
                say(f"    {lab:<12} {rate:.3f} [{lo:.3f}, {hi:.3f}] family-weighted, "
                    f"{v.mean():.3f} over {len(v)} structures")
            paired(f"discrimination on {n}", [wins[tag][k] for k in subk],
                   [wins["baseline"][k] for k in subk], f2, "structures")

    if getattr(args, "tools", False):
        say("")
        say("DISCRIMINATION versus the other methods, on the same structures")
        for name, getter in s15a.methods(sets, base, args):
            if name == "AlloPlex":
                continue
            w = {}
            for key in held:
                n, pdb = key
                r = rows_of[n][pdb]
                m = mask[n].iloc[r]
                allo = m.is_allosteric.astype(bool).to_numpy()
                comp = m.is_competing.astype(bool).to_numpy()
                if not allo.any() or not comp.any():
                    continue
                sc = np.asarray(getter(n, r), float)
                ok = np.isfinite(sc)
                if not ok.any():
                    continue
                order = np.argsort(-np.where(ok, sc, -np.inf))
                ra = next((i for i, jj in enumerate(order) if allo[jj]), None)
                rc = next((i for i, jj in enumerate(order) if comp[jj]), None)
                if ra is not None and rc is not None:
                    w[key] = int(ra < rc)
            both = sorted(set(w) & set(wins[tag]))
            if not both:
                continue
            fb = np.array([fam_of[k] for k in both])
            v = np.array([w[k] for k in both], float)
            rate = np.mean([v[fb == f].mean() for f in np.unique(fb)])
            lo, hi = s15a.boot_family(fb, v)
            say(f"  {name:<22} {rate:.3f} [{lo:.3f}, {hi:.3f}] family-weighted over {len(v)} structures")
            paired(f"{tag} minus {name}", [wins[tag][k] for k in both], [w[k] for k in both],
                   fb, "structures")

    # ---- as-delivered, the step 15a question: what does it cost
    say("")
    say("AS-DELIVERED (strict convention): what the supervision costs in ranking accuracy")
    hits = {"baseline": {}, tag: {}}
    for key, sites in held.items():
        n, pdb = key
        r = rows_of[n][pdb]
        m = mask[n].iloc[r]
        pos = m.is_allosteric.astype(bool).to_numpy()
        for lab, sc in (("baseline", base[n][r]), (tag, new[n][r])):
            s = np.asarray(sc, float)
            ok = np.isfinite(s)
            if not ok.any():
                hits[lab][key] = (0, 0)
                continue
            pp = pos[ok][np.argsort(-s[ok])]
            hits[lab][key] = (int(pp[:1].any()), int(pp[:3].any()))
    keys = sorted(hits["baseline"])
    famh = np.array([fam_of[k] for k in keys])
    for lab in ("baseline", tag):
        for i, k_ in ((0, 1), (1, 3)):
            v = np.array([hits[lab][k][i] for k in keys], float)
            rate = np.mean([v[famh == f].mean() for f in np.unique(famh)])
            say(f"  {lab:<12} hit@{k_} {rate:.3f} family-weighted, {v.mean():.3f} per structure")
    say("  paired change:")
    for i, k_ in ((0, 1), (1, 3)):
        paired(f"hit@{k_}", [hits[tag][k][i] for k in keys], [hits["baseline"][k][i] for k in keys],
               famh, "structures")

    if getattr(args, "by_provenance", False):
        say("")
        say("AS-DELIVERED BY STRUCTURE PROVENANCE: what the supervision costs on each half")
        for n in sorted({k[0] for k in keys}):
            subk = [k for k in keys if k[0] == n]
            if len(subk) < 10:
                say(f"  {n}: only {len(subk)} structures; too few to report")
                continue
            f2 = np.array([fam_of[k] for k in subk])
            say("")
            say(f"  {n}: {len(subk)} structures in {len(np.unique(f2))} families")
            for lab in ("baseline", tag):
                for i, k_ in ((0, 1), (1, 3)):
                    v = np.array([hits[lab][k][i] for k in subk], float)
                    rate = np.mean([v[f2 == f].mean() for f in np.unique(f2)])
                    say(f"    {lab:<12} hit@{k_} {rate:.3f} family-weighted, {v.mean():.3f} per structure")
            for i, k_ in ((0, 1), (1, 3)):
                paired(f"hit@{k_} on {n}", [hits[tag][k][i] for k in subk],
                       [hits["baseline"][k][i] for k in subk], f2, "structures")
    say("")
    say("Read the two blocks together: supervision that improves discrimination while costing little ranking")
    say("accuracy is a gain; one that trades a large fall in hit@1 for a small rise in discrimination is not.")
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "report_step15j.txt").write_text("\n".join(LOG) + "\n")
    say(f"wrote {DATA / 'report_step15j.txt'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("labels")
    l.add_argument("--min-j", type=float, default=0.1, dest="min_j")
    for name in ("train", "report"):
        p = sub.add_parser(name)
        p.add_argument("--weight", type=float, default=5.0, help="loss weight on competing-site negatives")
        p.add_argument("--relative", action="store_true", help="add within-structure percentile ranks")
        p.add_argument("--repeats", default="0,1,2")
        p.add_argument("--train-classes", default="", dest="train_classes",
                       help="competing classes used as hard negatives in training (default: all)")
        if name == "report":
            p.add_argument("--classes", default="",
                           help="competing classes that count as a competing site when scoring")
            p.add_argument("--tools", action="store_true",
                           help="also score DeepAllo, APOP, PASSer, P2Rank and druggability, and pair them")
            p.add_argument("--by-provenance", dest="by_provenance", action="store_true",
                           help="split discrimination and as-delivered by partner vs stripped-holo")
        if name == "train":
            p.add_argument("--seeds", type=int, default=10)
            p.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    {"labels": labels, "train": train, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
