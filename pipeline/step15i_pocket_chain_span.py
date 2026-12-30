#!/usr/bin/env python
"""
step15i_chain_span_paired.py  --  composition-matched version of the chain-span
comparison, plus a size control.

The pooled comparison (step15i_pocket_chain_span.py) found allosteric sites'
best pockets span >= 2 chains 70.4% of the time against 88.1% for all pockets,
-17.7 pp.  That pooling is confounded: a 28-chain assembly contributes hundreds
of background pockets but typically one site, so the two rates are not drawn
from the same mix of structures.  Two controls here:

  PAIRED   per structure, that structure's site-pocket rate minus its own
           background rate, then averaged over structures with a bootstrap
           over structures.  Every structure counts once, so assembly size
           cannot drive the result.

  SIZE     bigger pockets span more chains for trivial reasons.  Reports the
           size distributions and the chain-span rate inside size bins, so we
           can see whether the gap is just site pockets being smaller.

Read-only.  Writes figures/data/report_step15i_chain_span_paired.txt.

    python step15i_chain_span_paired.py
    python step15i_chain_span_paired.py --protocol chainmatched
"""

import argparse
import collections
import csv
import os
import sys

import numpy as np

B = 2000
SIZE_COL_CANDIDATES = ["n_pocket_residues", "number_of_alpha_spheres", "volume"]


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.expanduser("~/allosite"))
    ap.add_argument("--protocol", default="uncapped",
                    choices=["uncapped", "chainmatched", "chainmatched_uncapped"])
    ap.add_argument("--boot", type=int, default=B)
    ap.add_argument("--bins", type=int, default=5)
    args = ap.parse_args()

    base = args.base
    lab_p = os.path.join(base, "processed", "dataset_v2", "bench",
                         "pocket_labels_step15a.csv")
    per_p = os.path.join(base, "figures", "data",
                         "per_structure_step15a_%s.csv" % args.protocol)
    for p in (lab_p, per_p):
        if not os.path.exists(p):
            sys.exit("    missing: %s" % p)

    out = []

    def say(s=""):
        print(s)
        out.append(s)

    L = read_csv(lab_p)
    sets = sorted({r["set"] for r in L})
    say("    labels   : %d pockets across sets %s" % (len(L), ", ".join(sets)))

    chains, size = {}, {}
    size_col = None
    for s in sets:
        pp = os.path.join(base, "processed", "dataset_v2", "pockets_%s.csv" % s)
        if not os.path.exists(pp):
            sys.exit("    missing: %s" % pp)
        P = read_csv(pp)
        if size_col is None:
            for c in SIZE_COL_CANDIDATES:
                if c in P[0]:
                    size_col = c
                    break
            if size_col is None:
                sys.exit("    no size column; looked for %s"
                         % ", ".join(SIZE_COL_CANDIDATES))
        rows_here = [r for r in L if r["set"] == s]
        bad = sum(1 for r in rows_here
                  if not (0 <= int(r["row"]) < len(P))
                  or P[int(r["row"])]["pdb_id"].strip().upper()
                  != r["pdb_id"].strip().upper())
        if bad:
            sys.exit("    positional join wrong for set %s (%d bad rows)" % (s, bad))
        for r in rows_here:
            i = int(r["row"])
            c = fnum(P[i]["n_chains"])
            chains[(s, i)] = None if np.isnan(c) else int(c)
            size[(s, i)] = fnum(P[i].get(size_col))
    say("    join verified; size column = %s" % size_col)

    evaluated = {(r["set"], r["pdb_id"].strip().upper())
                 for r in read_csv(per_p)}
    inset = [r for r in L if (r["set"], r["pdb_id"].strip().upper()) in evaluated]
    say("    protocol : %s, %d set/structure pairs, %d pockets"
        % (args.protocol, len(evaluated), len(inset)))

    # site pockets (primary match, symmetry copies dropped where an original exists)
    site_keys = collections.defaultdict(list)     # site_id -> [(set,row,iscopy)]
    for r in inset:
        sp = (r.get("sites_primary") or "").strip()
        if not sp:
            continue
        iscopy = str(r.get("symmetric_copy", "")).strip().lower() in ("1", "true", "yes")
        for sid in sp.split(","):
            if sid.strip():
                site_keys[sid.strip()].append((r["set"], int(r["row"]), iscopy))

    site_pocket = {}        # site_id -> (set,row) of its best pocket
    for sid, v in site_keys.items():
        use = [e for e in v if not e[2]] or v
        # the pocket with the largest chain span among the primaries
        use = [e for e in use if chains.get((e[0], e[1])) is not None]
        if use:
            site_pocket[sid] = max(use, key=lambda e: chains[(e[0], e[1])])[:2]
    say("    sites with a best pocket: %d" % len(site_pocket))

    struct_of_key = {(r["set"], int(r["row"])): r["pdb_id"].strip().upper()
                     for r in inset}
    all_keys = sorted(struct_of_key)
    site_set = set(site_pocket.values())

    # ---------------- PAIRED, per structure -------------------------------
    per_struct = collections.defaultdict(lambda: {"site": [], "bg": [], "bgx": []})
    for k in all_keys:
        c = chains.get(k)
        if c is None:
            continue
        st = struct_of_key[k]
        per_struct[st]["bg"].append(1.0 if c >= 2 else 0.0)
        if k not in site_set:
            per_struct[st]["bgx"].append(1.0 if c >= 2 else 0.0)
    for sid, k in site_pocket.items():
        c = chains.get(k)
        if c is not None:
            per_struct[struct_of_key[k]]["site"].append(1.0 if c >= 2 else 0.0)

    usable = [s for s, d in per_struct.items() if d["site"] and d["bgx"]]
    say("    structures with both a site pocket and other pockets: %d"
        % len(usable))

    def paired(bg_field):
        d = np.array([np.mean(per_struct[s]["site"]) - np.mean(per_struct[s][bg_field])
                      for s in usable])
        rng = np.random.default_rng(20261214)
        idx = rng.integers(0, len(d), size=(args.boot, len(d)))
        bs = d[idx].mean(axis=1)
        return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    say()
    say("    === PAIRED: each structure weighted once ===")
    site_mean = np.mean([np.mean(per_struct[s]["site"]) for s in usable])
    bg_mean = np.mean([np.mean(per_struct[s]["bg"]) for s in usable])
    bgx_mean = np.mean([np.mean(per_struct[s]["bgx"]) for s in usable])
    say("    mean per-structure rate, site pockets          : %.1f%%" % (100 * site_mean))
    say("    mean per-structure rate, all pockets           : %.1f%%" % (100 * bg_mean))
    say("    mean per-structure rate, other pockets only    : %.1f%%" % (100 * bgx_mean))
    for field, nm in (("bg", "all pockets"), ("bgx", "other pockets only")):
        m, lo, hi = paired(field)
        say("    paired difference vs %-20s %+.1f pp [%+.1f, %+.1f]"
            % (nm + ":", 100 * m, 100 * lo, 100 * hi))
    m, lo, hi = paired("bgx")
    verdict = ("LESS often" if hi < 0 else
               "MORE often" if lo > 0 else "no distinguishable difference")
    say("    -> site pockets span chains %s, composition-matched." % verdict)

    # ---------------- SIZE control ----------------------------------------
    sv = [size[k] for k in site_set if not np.isnan(size.get(k, float("nan")))]
    bv = [size[k] for k in all_keys
          if k not in site_set and not np.isnan(size.get(k, float("nan")))]
    say()
    say("    === SIZE control (%s) ===" % size_col)
    say("    site pockets   median %.1f  mean %.1f  n=%d"
        % (np.median(sv), np.mean(sv), len(sv)))
    say("    other pockets  median %.1f  mean %.1f  n=%d"
        % (np.median(bv), np.mean(bv), len(bv)))

    edges = np.quantile(bv, np.linspace(0, 1, args.bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    say()
    say("    chain-span rate (>= 2 chains) within size bins:")
    say("    %-22s %10s %8s   %10s %8s"
        % ("size bin", "site %", "n", "other %", "n"))
    for i in range(args.bins):
        lo_e, hi_e = edges[i], edges[i + 1]
        s_in = [1.0 if chains[k] >= 2 else 0.0 for k in site_set
                if chains.get(k) is not None
                and lo_e <= size.get(k, float("nan")) < hi_e]
        b_in = [1.0 if chains[k] >= 2 else 0.0 for k in all_keys
                if k not in site_set and chains.get(k) is not None
                and lo_e <= size.get(k, float("nan")) < hi_e]
        lab = "%.0f - %.0f" % (max(lo_e, min(bv)) if np.isinf(lo_e) else lo_e,
                               max(bv) if np.isinf(hi_e) else hi_e)
        def pct(v):
            return ("%9.1f%%" % (100 * np.mean(v))) if v else "        -"
        say("    %-22s %s %8d   %s %8d"
            % (lab, pct(s_in), len(s_in), pct(b_in), len(b_in)))
    say()
    say("    If the site/other gap closes inside every bin, pocket size")
    say("    explains it and chain span carries no information of its own.")
    say("    If the gap persists within bins, it is not a size artefact.")

    rp = os.path.join(base, "figures", "data",
                      "report_step15i_chain_span_paired.txt")
    with open(rp, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print()
    print("    wrote: %s" % rp)


if __name__ == "__main__":
    main()
