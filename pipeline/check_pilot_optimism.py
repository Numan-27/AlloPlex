#!/usr/bin/env python
"""
check_pilot_optimism.py - does AlloPlex do better on families the pilot study saw?

WHY
    A claim of leakage-free evaluation is questionable where preliminary
    model optimisation used a dataset that overlaps the current
    benchmark.  The architecture and optimisation settings were fixed on the
    earlier PRISM build and never re-tuned, and that build shares proteins with
    the present test families.  How many hyperparameters were tried is not
    recorded anywhere, so bounding the optimism by the size of the search is not
    available.  It can be measured instead: compare accuracy on families the
    pilot build touched with accuracy on families it never contained.

    If the two are indistinguishable, the dependence is immaterial however large
    the original search was.  If the pilot-touched families are better, that
    difference IS the optimism, and we report it.

WHAT IT READS  (nothing is written)
    figures/data/per_structure_step15a*.csv   per-structure hit flags + family
    processed/master/allosteric_master.csv    in_prism228, prism_split

USE
    python scripts/check_pilot_optimism.py
    python scripts/check_pilot_optimism.py --per-structure figures/data/per_structure_step15a_uncapped.csv
    python scripts/check_pilot_optimism.py --all-methods
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261213


def fam_weighted(df):
    """mean of per-family means"""
    return df.groupby("family").hit.mean().mean()


def boot_diff(a, b, n=2000, seed=SEED):
    """95% interval for fam_weighted(a) - fam_weighted(b), resampling families in each"""
    rng = np.random.default_rng(seed)
    fa = {f: g.hit.values for f, g in a.groupby("family")}
    fb = {f: g.hit.values for f, g in b.groupby("family")}
    ka, kb = list(fa), list(fb)
    if not ka or not kb:
        return np.nan, np.nan
    out = np.empty(n)
    for i in range(n):
        sa = rng.choice(len(ka), len(ka))
        sb = rng.choice(len(kb), len(kb))
        out[i] = (np.mean([fa[ka[j]].mean() for j in sa])
                  - np.mean([fb[kb[j]].mean() for j in sb]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def stratum_report(d, label_col, method, k):
    d = d.copy()
    d["hit"] = d[f"hit{k}"]
    seen = d[d[label_col]]
    unseen = d[~d[label_col]]
    s, u = fam_weighted(seen), fam_weighted(unseen)
    lo, hi = boot_diff(seen, unseen)
    star = "" if (np.isnan(lo) or lo <= 0 <= hi) else "  *"
    print(f"  {method:<22} hit@{k}  pilot-seen {s:.3f} (fam {seen.family.nunique():>3}, "
          f"struct {len(seen):>4})   unseen {u:.3f} (fam {unseen.family.nunique():>3}, "
          f"struct {len(unseen):>4})   diff {s-u:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--per-structure", dest="per_structure")
    ap.add_argument("--convention", default="strict")
    ap.add_argument("--all-methods", action="store_true")
    args = ap.parse_args()

    base = Path(args.base) if args.base else Path(__file__).resolve().parent.parent

    if args.per_structure:
        ps = Path(args.per_structure)
        if not ps.is_absolute():
            ps = base / ps
    else:
        for cand in ("per_structure_step15a_uncapped.csv",
                     "per_structure_step15a_chainmatched_uncapped.csv",
                     "per_structure_step15a.csv"):
            ps = base / "figures" / "data" / cand
            if ps.exists():
                break
    if not ps.exists():
        raise SystemExit(f"not found: {ps}")
    print(f"per-structure file: {ps.name}")

    d = pd.read_csv(ps)
    if "convention" in d.columns:
        d = d[d.convention == args.convention]
    print(f"rows: {len(d)}  methods: {sorted(d.method.unique())}")

    m = pd.read_csv(base / "processed" / "master" / "allosteric_master.csv", low_memory=False)
    flag = m.in_prism228.astype(str).str.lower().isin(["true", "1", "yes"])
    pilot = m[flag]
    pilot_fams = set(pilot.family.dropna())
    pilot_pdbs = set(pilot.pdb_id.astype(str).str.upper())
    train_fams = set(m[flag & (m.prism_split == "train")].family.dropna())

    print(f"pilot build: {pilot.pdb_id.nunique()} structures, {len(pilot_fams)} families "
          f"({len(train_fams)} with a pilot-train structure)")

    d["fam_seen"] = d.family.isin(pilot_fams)
    d["fam_train"] = d.family.isin(train_fams)
    d["struct_seen"] = d.pdb_id.astype(str).str.upper().isin(pilot_pdbs)

    methods = sorted(d.method.unique()) if args.all_methods else \
        [x for x in d.method.unique() if str(x).lower().startswith("alloplex")]

    for label, col in (("FAMILY was in the pilot build", "fam_seen"),
                       ("FAMILY had a pilot-TRAIN structure", "fam_train"),
                       ("STRUCTURE itself was in the pilot build", "struct_seen")):
        print(f"\n{label}")
        for meth in methods:
            sub = d[d.method == meth]
            if sub[col].nunique() < 2:
                print(f"  {meth:<22} only one stratum present; skipped")
                continue
            for k in (1, 3):
                stratum_report(sub, col, str(meth), k)

    print("\n  * interval excludes zero. A positive difference is accuracy on families the")
    print("    pilot study touched minus accuracy on families it never contained, i.e. the")
    print("    optimism in question. Families are resampled within each stratum, 2000 times.")


if __name__ == "__main__":
    main()
