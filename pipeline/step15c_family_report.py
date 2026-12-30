#!/usr/bin/env python
"""
step15c_family_report.py  --  family-weighted report for the time-split set,
with the curation exclusions applied.

Why this exists.  report_step15c_tools_chainmatched.txt prints, on one line,
a COMPLEX-weighted mean next to a FAMILY-bootstrapped interval:

    alloplex   Top-1 0.486 [0.386, 0.583]   Top-3 0.638

0.486 is the plain mean over the 105 complexes; the bracket is a bootstrap over
families.  The interval is therefore not an interval for the number beside it.
Family-weighted, the same data give 0.484 / 0.622.  Since the revision makes
family weighting the primary convention, Table 7 needs
the family-weighted figures, and they have to come from a citable report.

This reads the per-complex CSV step15c already writes, so it computes from
exactly the same numbers, and prints BOTH conventions side by side so the
difference is on the record rather than buried.

Family grouping matches step15c's report() (line 197): nearest_training_family,
falling back to pdb_id where it is blank.  Verified to reproduce 81 families
and the published complex-weighted means to 0.0004.

    python step15c_family_report.py
    python step15c_family_report.py --exclude-from-sheet
    python step15c_family_report.py --exclude 9CE8,9DKW,9FVE
    python step15c_family_report.py --csv figures/data/step15c_tools.csv
"""

import argparse
import collections
import csv
import math
import os
import re
import sys

import numpy as np

METHODS = ["alloplex", "druggability", "fpocket", "apop", "deepallo", "p2rank"]
B = 2000


def rk(v):
    v = (v or "").strip()
    if not v or v.lower() in ("inf", "+inf", "infinity", "nan", "none"):
        return math.inf
    try:
        f = float(v)
    except ValueError:
        return math.inf
    return math.inf if math.isnan(f) else f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.expanduser("~/allosite"))
    ap.add_argument("--csv", default=None,
                    help="default figures/data/step15c_tools_chainmatched.csv")
    ap.add_argument("--exclude", default="",
                    help="comma-separated PDB ids to drop")
    ap.add_argument("--exclude-from-sheet", action="store_true",
                    help="drop every entry the curation sheet calls not-allosteric")
    ap.add_argument("--also-probable", action="store_true",
                    help="with --exclude-from-sheet, also drop probably-not-allosteric")
    ap.add_argument("--boot", type=int, default=B)
    args = ap.parse_args()

    csv_p = args.csv or os.path.join(args.base, "figures", "data",
                                     "step15c_tools_chainmatched.csv")
    if not os.path.exists(csv_p):
        sys.exit("    missing: %s" % csv_p)
    with open(csv_p, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit("    %s is empty" % csv_p)

    out = []

    def say(s=""):
        print(s)
        out.append(s)

    tag = "_chainmatched" if "chainmatched" in os.path.basename(csv_p) else ""
    say("FAMILY-WEIGHTED TIME-SPLIT REPORT%s" % (" (chain-matched)" if tag else ""))
    say("source: %s  (%d complexes)" % (os.path.basename(csv_p), len(rows)))

    # ---- exclusions -------------------------------------------------------
    drop = {x.strip().upper() for x in args.exclude.split(",") if x.strip()}
    if args.exclude_from_sheet:
        sheet = os.path.join(args.base, "figures", "data",
                             "curation_step15d_annotated.csv")
        if not os.path.exists(sheet):
            sys.exit("    --exclude-from-sheet needs %s" % sheet)
        with open(sheet, newline="") as fh:
            srows = list(csv.DictReader(fh))
        cols = list(srows[0].keys())
        cver = next((c for c in cols if c.lower() == "verdict"), None)
        cpdb = next((c for c in cols if re.match(r"^pdb_?id$", c, re.I)), None)
        if not (cver and cpdb):
            sys.exit("    sheet lacks a pdb/verdict column")
        counts = collections.Counter()
        for r in srows:
            v = (r.get(cver) or "").strip().lower()
            counts[v or "(blank)"] += 1
            hit = v in ("not-allosteric", "not allosteric")
            if args.also_probable:
                hit = hit or v in ("probably-not-allosteric",
                                   "probably not allosteric")
            if hit:
                drop.add((r.get(cpdb) or "").strip().upper())
        say()
        say("curation sheet verdicts: %s"
            % ", ".join("%s=%d" % (k, v) for k, v in sorted(counts.items())))
        say("  (entries marked 'needs reading' are KEPT -- they are unaudited,")
        say("   not judged allosteric, and keeping them is the conservative choice)")

    present = {r["pdb_id"].strip().upper() for r in rows}
    missing = sorted(drop - present)
    if missing:
        say("  ! not present in the CSV, ignored: %s" % ", ".join(missing))
    drop &= present
    kept = [r for r in rows if r["pdb_id"].strip().upper() not in drop]
    say()
    say("excluded %d complexes; %d remain" % (len(drop), len(kept)))
    if drop:
        say("  excluded: %s" % ",".join(sorted(drop)))

    # ---- grouping, exactly as step15c's report() does ----------------------
    grp = {}
    for r in kept:
        fam = (r.get("nearest_training_family") or "").strip()
        grp[r["pdb_id"].strip().upper()] = fam or r["pdb_id"].strip().upper()
    nfam = len(set(grp.values()))
    say("families: %d (nearest_training_family, blank -> pdb_id)" % nfam)

    hits = {}
    for m in METHODS:
        for k in (1, 3):
            hits[(m, k)] = {r["pdb_id"].strip().upper():
                            (1.0 if rk(r.get("rank_" + m)) <= k else 0.0)
                            for r in kept}

    fams = sorted(set(grp.values()))
    members = collections.defaultdict(list)
    for pdb, f in grp.items():
        members[f].append(pdb)

    def fam_vec(m, k):
        return np.array([np.mean([hits[(m, k)][p] for p in members[f]])
                         for f in fams])

    def complex_mean(m, k):
        return float(np.mean(list(hits[(m, k)].values())))

    rng = np.random.default_rng(20261214)

    def boot(a, b=None):
        n = len(a)
        idx = rng.integers(0, n, size=(args.boot, n))
        s = a[idx].mean(axis=1) - (b[idx].mean(axis=1) if b is not None else 0.0)
        return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

    V = {(m, k): fam_vec(m, k) for m in METHODS for k in (1, 3)}

    say()
    say("TOP-1 and TOP-3, family-weighted mean [95%% family bootstrap, %d resamples]"
        % args.boot)
    say("  complex-weighted shown alongside for comparison with the older report")
    say("  %-14s %22s %22s" % ("method", "Top-1", "Top-3"))
    for m in METHODS:
        l1, h1 = boot(V[(m, 1)])
        l3, h3 = boot(V[(m, 3)])
        say("  %-14s %.3f [%.3f, %.3f]  %.3f [%.3f, %.3f]   (complex: %.3f / %.3f)"
            % (m, V[(m, 1)].mean(), l1, h1, V[(m, 3)].mean(), l3, h3,
               complex_mean(m, 1), complex_mean(m, 3)))

    say()
    say("PAIRED DIFFERENCES, AlloPlex minus each method, family-weighted")
    say("  a method that produced nothing for a complex is charged a miss,")
    say("  which is the as-delivered rule used throughout the paper")
    for m in METHODS[1:]:
        line = "  vs %-14s" % m
        for k in (1, 3):
            d = V[("alloplex", k)].mean() - V[(m, k)].mean()
            lo, hi = boot(V[("alloplex", k)], V[(m, k)])
            star = "*" if (lo > 0 or hi < 0) else " "
            line += "  Top-%d %+0.3f [%+0.3f, %+0.3f]%s" % (k, d, lo, hi, star)
        say(line)
    say("      * interval excludes zero")

    say()
    say("BY FAMILY STATUS")
    bys = collections.defaultdict(list)
    for r in kept:
        bys[(r.get("family_status") or "?").strip()].append(r["pdb_id"].strip().upper())
    for st in sorted(bys):
        pdbs = set(bys[st])
        sub = [f for f in fams if set(members[f]) & pdbs]
        parts = []
        for m in METHODS:
            v = [np.mean([hits[(m, 1)][p] for p in members[f] if p in pdbs])
                 for f in sub if any(p in pdbs for p in members[f])]
            parts.append("%s %.3f" % (m, float(np.mean(v))))
        say("  %-34s n=%3d fams=%3d  Top-1: %s"
            % (st, len(pdbs), len(sub), ", ".join(parts)))

    rp = os.path.join(args.base, "figures", "data",
                      "report_step15c_family_weighted%s.txt" % tag)
    with open(rp, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print()
    print("    wrote: %s" % rp)


if __name__ == "__main__":
    main()
