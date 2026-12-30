#!/usr/bin/env python
"""
step15g_af_top3_boot.py  --  bootstrap the AlphaFold arm at Top-1 AND Top-3.

Top-3 on the predicted structures was reported as a point estimate only
(AlloPlex 0.343 vs DeepAllo 0.399), so a nominal reversal was left standing
without an interval.  This closes that, and also bootstraps the
difference-of-drops at k=3, which was only ever done at k=1.

Reads (written by step15f_score_af_tools.py):
    figures/data/step15f_af_tools_pooled.csv      tool ranks on the AF3 models
    figures/data/step15f_afexp_tools_pooled.csv   tool ranks on the experimental
Both carry rank_alloplex_af and rank_alloplex_exp; the script asserts they agree.

Read-only.  Prints a report and writes figures/data/report_step15g_af_boot.txt.

    python step15g_af_top3_boot.py
    python step15g_af_top3_boot.py --chainmatched   # use the *_chainmatched files
"""

import argparse
import collections
import csv
import math
import os
import sys

import numpy as np

METHODS = ["alloplex", "apop", "deepallo", "p2rank"]
LABEL = {"alloplex": "AlloPlex", "apop": "APOP",
         "deepallo": "DeepAllo", "p2rank": "P2Rank"}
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


def load(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit("    %s is empty" % path)
    return rows


def key_of(r):
    return (r["pdb_id"].strip().upper(), r["site_id"].strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.expanduser("~/allosite"))
    ap.add_argument("--chainmatched", action="store_true")
    ap.add_argument("--boot", type=int, default=B)
    ap.add_argument("--reading", choices=["same-file", "own-file"],
                    default=None,
                    help="force the AlloPlex column reading; default auto")
    ap.add_argument("--expect", default=None,
                    help="override reproduction targets, e.g. \"alloplex_exp=0.8,alloplex_af=0.2\"")
    args = ap.parse_args()

    d = os.path.join(args.base, "figures", "data")
    suf = "_chainmatched" if args.chainmatched else "_pooled"
    p_af = os.path.join(d, "step15f_af_tools%s.csv" % suf)
    p_ex = os.path.join(d, "step15f_afexp_tools%s.csv"
                        % ("_chainmatched" if args.chainmatched else "_pooled"))
    for p in (p_af, p_ex):
        if not os.path.exists(p):
            sys.exit("    missing: %s" % p)

    af_rows, ex_rows = load(p_af), load(p_ex)
    af = {key_of(r): r for r in af_rows}
    ex = {key_of(r): r for r in ex_rows}
    keys = sorted(set(af) & set(ex))
    print("    af file : %s  (%d rows)" % (os.path.basename(p_af), len(af_rows)))
    print("    exp file: %s  (%d rows)" % (os.path.basename(p_ex), len(ex_rows)))
    print("    shared site rows: %d" % len(keys))
    only_af = sorted(set(af) - set(ex))
    only_ex = sorted(set(ex) - set(af))
    if only_af:
        print("    ! only in af : %s" % ", ".join("%s/%s" % k for k in only_af[:8]))
    if only_ex:
        print("    ! only in exp: %s" % ", ".join("%s/%s" % k for k in only_ex[:8]))

    # Do the two files agree on AlloPlex?  They need not: each file may carry
    # its own arm's rank as the meaningful one, scored against that arm's
    # pockets.  Diagnose rather than assume.
    dis_af = [k for k in keys
              if rk(af[k]["rank_alloplex_af"]) != rk(ex[k]["rank_alloplex_af"])]
    dis_ex = [k for k in keys
              if rk(af[k]["rank_alloplex_exp"]) != rk(ex[k]["rank_alloplex_exp"])]
    print("    rank_alloplex_af  differs between files in %d of %d rows"
          % (len(dis_af), len(keys)))
    print("    rank_alloplex_exp differs between files in %d of %d rows"
          % (len(dis_ex), len(keys)))
    npk_dis = [k for k in keys
               if (af[k].get("n_pockets") or "").strip()
               != (ex[k].get("n_pockets") or "").strip()]
    print("    n_pockets differs between files in %d of %d rows  "
          "(expected if each file is scored against its own structures)"
          % (len(npk_dis), len(keys)))
    for k in keys[:4]:
        print("      %-5s %-10s af-file[af=%-6s exp=%-6s npk=%-4s]  "
              "exp-file[af=%-6s exp=%-6s npk=%-4s]"
              % (k[0], k[1], af[k]["rank_alloplex_af"], af[k]["rank_alloplex_exp"],
                 af[k].get("n_pockets", "?"), ex[k]["rank_alloplex_af"],
                 ex[k]["rank_alloplex_exp"], ex[k].get("n_pockets", "?")))

    # Two candidate readings for AlloPlex; the convention check picks one.
    READINGS = {
        "same-file": ("AlloPlex af and exp both from the af file",
                      lambda k: (rk(af[k]["rank_alloplex_af"]),
                                 rk(af[k]["rank_alloplex_exp"]))),
        "own-file": ("AlloPlex af from the af file, exp from the exp file",
                     lambda k: (rk(af[k]["rank_alloplex_af"]),
                                rk(ex[k]["rank_alloplex_exp"]))),
    }

    def build(reading):
        R = {"exp": {}, "af": {}}
        get = READINGS[reading][1]
        for k in keys:
            a, e = get(k)
            R["af"]["alloplex", k] = a
            R["exp"]["alloplex", k] = e
            for m in METHODS[1:]:
                R["af"][m, k] = rk(af[k]["rank_" + m])
                R["exp"][m, k] = rk(ex[k]["rank_" + m])
        return R

    R = build(args.reading) if args.reading else None

    fam_raw = {k: (af[k].get("family") or "").strip() for k in keys}
    n_blank = sum(1 for k in keys if not fam_raw[k])
    print("    family column: %d named, %d blank; %d distinct named"
          % (len(keys) - n_blank, n_blank,
             len({v for v in fam_raw.values() if v})))
    print("    structures: %d" % len({k[0] for k in keys}))

    def groups(conv):
        g = collections.defaultdict(list)
        for k in keys:
            f = fam_raw[k]
            if f:
                g[f].append(k)
            elif conv == "singleton":
                g["new::" + k[0]].append(k)
            else:
                g["new::pooled"].append(k)
        return g

    def vec(RR, arm, m, kk, conv):
        g = groups(conv)
        return np.array([np.mean([1.0 if RR[arm][m, k] <= kk else 0.0 for k in ks])
                         for _, ks in sorted(g.items())])

    # ---- pick the reading + family convention that reproduce the reported
    #      point estimates, so the bootstrap measures the same quantity -------
    PREV = {("alloplex", "exp"): 0.356, ("alloplex", "af"): 0.172,
            ("deepallo", "exp"): 0.227, ("deepallo", "af"): 0.146,
            ("apop", "exp"): 0.212, ("apop", "af"): 0.152,
            ("p2rank", "exp"): 0.202, ("p2rank", "af"): 0.131}
    for item in (args.expect or "").split(","):
        if item.strip():
            name, _, val = item.partition("=")
            m, _, arm = name.strip().rpartition("_")
            PREV[(m, arm)] = float(val)

    print()
    print("    --- reproduction check, hit@1 (reported values in brackets) ---")
    print("    families: singleton %d, pooled %d"
          % (len(groups("singleton")), len(groups("pooled"))))
    # The reading changes only AlloPlex -- the tool columns are identical
    # either way -- so the reading is chosen on AlloPlex alone.  The tool
    # deviation is reported beside it as a check on the family convention.
    cands = []
    for reading in ("same-file", "own-file"):
        RR = build(reading)
        for conv in ("singleton", "pooled"):
            vals = {(m, arm): vec(RR, arm, m, 1, conv).mean()
                    for m in METHODS for arm in ("exp", "af")}
            e_allo = max(abs(vals[("alloplex", a)] - PREV[("alloplex", a)])
                         for a in ("exp", "af"))
            e_tool = max(abs(vals[(m, a)] - PREV[(m, a)])
                         for m in METHODS[1:] for a in ("exp", "af"))
            cands.append((e_allo, e_tool, reading, conv, vals))
            print("    %-22s AlloPlex exp %.3f[%.3f] af %.3f[%.3f]  "
                  "dev: allo %.3f tools %.3f"
                  % ("%s / %s" % (reading, conv),
                     vals[("alloplex", "exp")], PREV[("alloplex", "exp")],
                     vals[("alloplex", "af")], PREV[("alloplex", "af")],
                     e_allo, e_tool))
    cands.sort(key=lambda c: (c[0], c[1]))
    if args.reading:
        forced = [c for c in cands if c[2] == args.reading]
        if forced:
            cands = forced + [c for c in cands if c[2] != args.reading]
            print()
            print("    --reading %s given; auto-selection overridden" % args.reading)
    e_allo, e_tool, reading, conv, _ = cands[0]
    print()
    print("    chosen: %s," % READINGS[reading][0])
    print("            %s family convention "
          "(AlloPlex deviation %.3f, tool deviation %.3f)"
          % (conv, e_allo, e_tool))
    if e_allo > 0.005:
        print("    !! AlloPlex does not reproduce the reported figures to 0.005.")
        print("       The bootstrap below may not be the same quantity as the")
        print("       numbers already in the letter -- check before quoting.")
    if e_tool > 0.005:
        print("    !! tool figures deviate by more than 0.005 too; the family")
        print("       convention or the input files may not be the ones used.")
    R = build(reading)

    rng = np.random.default_rng(20261214)

    def boot(a, b):
        n = len(a)
        idx = rng.integers(0, n, size=(args.boot, n))
        dd = a[idx].mean(axis=1) - b[idx].mean(axis=1)
        return float(a.mean() - b.mean()), float(np.percentile(dd, 2.5)), \
            float(np.percentile(dd, 97.5))

    out = []

    def say(s=""):
        print(s)
        out.append(s)

    say()
    say("=" * 70)
    say("AlphaFold arm, family-weighted (%s convention, %d families, %d sites)"
        % (conv, len(groups(conv)), len(keys)))
    say("bootstrap: %d resamples over families, paired" % args.boot)
    say("=" * 70)

    V = {(m, arm, kk): vec(R, arm, m, kk, conv)
         for m in METHODS for arm in ("exp", "af") for kk in (1, 3)}

    for kk in (1, 3):
        say()
        say("  hit@%d" % kk)
        say("    %-10s %9s %9s %24s" % ("method", "exper.", "AF3", "drop [95% CI]"))
        for m in METHODS:
            dd, lo, hi = boot(V[(m, "exp", kk)], V[(m, "af", kk)])
            say("    %-10s %9.3f %9.3f   %+0.3f [%+0.3f, %+0.3f]"
                % (LABEL[m], V[(m, "exp", kk)].mean(), V[(m, "af", kk)].mean(),
                   -dd, -hi, -lo))

        for arm, nm in (("exp", "experimental structures"),
                        ("af", "predicted structures")):
            say()
            say("    on %s, AlloPlex vs:" % nm)
            for m in METHODS[1:]:
                dd, lo, hi = boot(V[("alloplex", arm, kk)], V[(m, arm, kk)])
                star = "*" if (lo > 0 or hi < 0) else " "
                note = "   <-- AlloPlex behind" if dd < 0 else ""
                say("      %-10s %+0.3f [%+0.3f, %+0.3f]%s%s"
                    % (LABEL[m], dd, lo, hi, star, note))

        say()
        say("    difference of drops (AlloPlex drop minus the other's):")
        a_drop = V[("alloplex", "exp", kk)] - V[("alloplex", "af", kk)]
        for m in METHODS[1:]:
            m_drop = V[(m, "exp", kk)] - V[(m, "af", kk)]
            dd, lo, hi = boot(a_drop, m_drop)
            star = "*" if (lo > 0 or hi < 0) else " "
            say("      %-10s %+0.3f [%+0.3f, %+0.3f]%s" % (LABEL[m], dd, lo, hi, star))

    say()
    say("A starred interval excludes zero. Unstarred means the two are not")
    say("distinguishable on this set, whatever the point estimates show.")

    rp = os.path.join(d, "report_step15g_af_boot.txt")
    with open(rp, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print()
    print("    wrote: %s" % rp)


if __name__ == "__main__":
    main()
