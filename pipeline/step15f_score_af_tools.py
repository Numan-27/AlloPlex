#!/usr/bin/env python
"""
step15f_score_af_tools.py - the competing tools on the AlphaFold 3 models

WHY
    The competing predictors are run on BOTH prospective sets. The
    time-split half is done. This is the AlphaFold half, and it also decides
    Question: if DeepAllo, APOP and P2Rank lose accuracy on predicted structures
    too, the drop is a property of AF3 models rather than a weakness of
    AlloPlex. If AlloPlex's drop is the largest, that is a finding against us
    and this script is built so that it would show it.

HOW IT STAYS COMPARABLE
    Pocket universe: the fpocket run over processed/alphafold_ext/structures/
    <PDB>/stripped.pdb, which is a byte-identical copy of the af_renumbered.pdb
    that step10d scored; the regenerated pocket counts reproduce the recorded
    n_pockets_af for 99 of 99 structures.
    Numbering: af_renumbered.pdb is renumbered via mapping.json into the same
    (chain, residue) space as sites_mapped.csv's residues_assembly, so sites,
    pockets and recorded ranks share one coordinate system.
    Ranking: step10d_alphafold.py's site_ranks, transcribed - positive is the
    best-Jaccard pocket at J_MIN; every pocket sharing any residue with any
    site is dropped from the negatives; rank = 1 + (neg>s) + 0.5*(neg==s).
    Tool pockets are mapped onto ours at J >= 0.5, as step15c does, honouring
    all_chains (P2Rank and APOP saw whole models, DeepAllo single chains).

SELF-CHECK (always runs, before any number is reported)
    AlloPlex's rank_af cannot be recomputed here - its per-pocket scores are
    not stored. But the positive-pocket determination depends only on pockets
    and sites, not on scores, so for every site "does any pocket reach J_MIN"
    must agree with "is s13d's rank_af finite". Disagreement means the pocket
    parsing or the site mapping is wrong and the run aborts.

USE
    python scripts/step15f_score_af_tools.py --check     # self-check only
    python scripts/step15f_score_af_tools.py
"""
import argparse, glob, json, math, os, re
from pathlib import Path

import numpy as np
import pandas as pd

J_TOOL = 0.5
J_MIN = 0.1
TOOLS = {"apop": "apop_af.json", "deepallo": "deepallo_af.json", "p2rank": "p2rank_af.json"}
SEED = 20261214


def pocket_residues(pdir):
    files = glob.glob(os.path.join(pdir, "pocket*_atm.pdb"))
    files.sort(key=lambda f: int(re.search(r"pocket(\d+)_atm", os.path.basename(f)).group(1)))
    out = []
    for f in files:
        s = set()
        with open(f) as fh:
            for l in fh:
                if l.startswith(("ATOM  ", "HETATM")):
                    try:
                        s.add((l[21], int(l[22:26])))
                    except ValueError:
                        pass
        out.append(s)
    return out


def tool_residues(raw, fallback_chain):
    out = set()
    for r in raw or []:
        if isinstance(r, str) and ":" in r:
            a, b = r.split(":", 1)
            for n, c in ((a, b), (b, a)):
                try:
                    out.add((c.strip(), int(n)))
                    break
                except ValueError:
                    continue
        else:
            try:
                out.add((fallback_chain, int(r)))
            except (TypeError, ValueError):
                pass
    return out


def jac(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def tool_scores(entry, pres, exported_chain):
    """one score per OUR pocket, from the best-matching tool pocket at J >= J_TOOL"""
    sc = np.full(len(pres), np.nan)
    if not entry or entry.get("status") != "ok":
        return sc
    whole = bool(entry.get("all_chains"))
    tp = [(tool_residues(p.get("residues"), exported_chain), p.get("score"))
          for p in entry.get("pockets", [])]
    for i, mine in enumerate(pres):
        m = mine if whole else {x for x in mine if x[0] == exported_chain}
        if not m:
            continue
        best, bsc = 0.0, None
        for res, s in tp:
            r = res if whole else {x for x in res if x[0] == exported_chain}
            j = jac(m, r)
            if j > best:
                best, bsc = j, s
        if best >= J_TOOL and bsc is not None:
            sc[i] = float(bsc)
    return sc


def pooled_scores(entries, pres):
    """entries: {chain: tool entry}. One score per OUR pocket: best match over any chain."""
    sc = np.full(len(pres), np.nan)
    per_chain = {}
    for ch, e in entries.items():
        if not e or e.get("status") != "ok":
            continue
        per_chain[ch] = [(tool_residues(q.get("residues"), ch), q.get("score"))
                         for q in e.get("pockets", [])]
    for i, mine in enumerate(pres):
        best, bsc = 0.0, None
        for ch, tp in per_chain.items():
            m = {x for x in mine if x[0] == ch}
            if not m:
                continue
            for res, q in tp:
                r = {x for x in res if x[0] == ch}
                j = jac(m, r)
                if j > best:
                    best, bsc = j, q
        if best >= J_TOOL and bsc is not None:
            sc[i] = float(bsc)
    return sc


def positives(pres, sites_here):
    """step10d: positive = best-Jaccard pocket at J_MIN; touched = shares a residue with ANY site"""
    allres = set().union(*sites_here.values()) if sites_here else set()
    touched = {i for i, p in enumerate(pres) if p & allres}
    keep_neg = [i for i in range(len(pres)) if i not in touched]
    pos = {}
    for sid, S in sites_here.items():
        if not pres:
            continue
        js = [jac(p, S) for p in pres]
        b = int(np.argmax(js))
        if js[b] >= J_MIN:
            pos[sid] = b
    return pos, keep_neg


def rank_of(sc, b, keep_neg):
    s = sc[b]
    if not np.isfinite(s):
        return math.inf
    neg = sc[keep_neg]
    neg = neg[np.isfinite(neg)]
    return 1.0 + float((neg > s).sum()) + 0.5 * float((neg == s).sum())


def boot(fm, a_col, b_col, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    A, B = fm[a_col].values, fm[b_col].values
    idx = rng.integers(0, len(A), (n, len(A)))
    d = A[idx].mean(1) - B[idx].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--arm", choices=("af", "exp"), default="af",
                    help="af: the AlphaFold 3 models. exp: the experimental structures of the same "
                         "99 complexes, scored over the same pocket rule, so the two give a matched "
                         "paired drop per method")
    ap.add_argument("--check", action="store_true", help="run the self-check and stop")
    ap.add_argument("--deepallo-pooled", dest="pooled", metavar="JSON",
                    nargs="?", const="deepallo_afall.json",
                    help="use a per-chain DeepAllo run over EVERY chain of each model and pool it, "
                         "so DeepAllo competes over the same whole-model pocket pool as AlloPlex. "
                         "Pockets spanning two chains get no DeepAllo score, which is a real "
                         "property of a single-chain method, not an artefact of this protocol")
    ap.add_argument("--chain-matched", dest="chain_matched", action="store_true",
                    help="restrict every method's candidate pockets to the exported chain, so the "
                         "single-chain tool (DeepAllo) and the whole-model tools compete over the "
                         "same pool; without it a single-chain tool only competes against pockets "
                         "on its own chain, which flatters it")
    args = ap.parse_args()
    base = Path(args.base) if args.base else Path(__file__).resolve().parent.parent

    EXP = args.arm == "exp"
    STRUCT = "exp_structures" if EXP else "structures"
    SUF = "_afexp" if EXP else "_af"
    RANKCOL = "rank_exp" if EXP else "rank_af"
    NPOCK = "n_pockets_exp" if EXP else "n_pockets_af"
    if args.pooled in (None, "deepallo_afall.json") and args.pooled is not None:
        args.pooled = "deepallo_afexp.json" if EXP else "deepallo_afall.json"

    T = base / "processed" / "dataset_v2" / "tools"
    man = pd.read_csv(T / ("manifest_step15c%s.csv" % SUF))
    s13 = pd.read_csv(base / "figures" / "data" / "s13d_alphafold_combined.csv")
    s13 = s13.drop_duplicates("site_id").set_index("site_id")

    sm = pd.read_csv(base / "processed" / "structures" / "sites_mapped.csv", low_memory=False)
    site_res = {r.site_id: {(c, int(n)) for c, n, *_ in json.loads(r.residues_assembly)}
                for r in sm.itertuples() if isinstance(getattr(r, "residues_assembly", None), str)}

    pooled = {}
    if args.pooled:
        pp = T / "results" / args.pooled
        if pp.exists():
            raw = json.load(open(pp))
            for k, v in raw.items():
                parts = k.split("__")
                if len(parts) == 3:
                    pooled.setdefault(parts[1], {})[parts[2]] = v
            print(f"pooled DeepAllo: {len(raw)} chain entries over {len(pooled)} structures "
                  f"(from {args.pooled})")
        else:
            raise SystemExit(f"not found: {pp}")

    results = {}
    for t, fn in TOOLS.items():
        p = T / "results" / (t + SUF + ".json")
        results[t] = json.load(open(p)) if p.exists() else {}
        if not results[t]:
            print(f"  WARNING: {p.name} missing or empty")

    rows, mismatches = [], []
    for pdb, grp in man.groupby("pdb_id"):
        pdir = base / "processed" / "alphafold_ext" / STRUCT / str(pdb) / "stripped_out" / "pockets"
        if not pdir.exists():
            continue
        pres_all = pocket_residues(str(pdir))
        pres = pres_all
        sids = []
        for v in grp.sites:
            sids += [x.strip() for x in str(v).split(",") if x.strip()]
        sites_here = {s: site_res[s] for s in dict.fromkeys(sids) if s in site_res}
        pos, keep_neg = positives(pres, sites_here)

        for sid in sites_here:
            rec = s13.loc[sid] if sid in s13.index else None
            rec_finite = bool(rec is not None and np.isfinite(getattr(rec, RANKCOL)))
            ours_finite = sid in pos
            if rec is not None and rec_finite != ours_finite:
                mismatches.append((pdb, sid, getattr(rec, RANKCOL), ours_finite))

        for r in grp.itertuples():
            key = r.key
            if args.chain_matched:
                keep_idx = [i for i, p in enumerate(pres_all) if any(x[0] == r.chain for x in p)]
                pres = [pres_all[i] for i in keep_idx]
                pos_c, keep_neg_c = positives(pres, sites_here)
            else:
                pos_c, keep_neg_c = pos, keep_neg
            for sid in [x.strip() for x in str(r.sites).split(",") if x.strip()]:
                if sid not in sites_here:
                    continue
                row = {"pdb_id": pdb, "site_id": sid, "n_pockets": len(pres),
                       "family": (s13.loc[sid].family if sid in s13.index else pdb),
                       "rank_alloplex_af": (getattr(s13.loc[sid], RANKCOL) if sid in s13.index else np.nan),
                       "rank_alloplex_exp": (s13.loc[sid].rank_exp if sid in s13.index else np.nan)}
                for t in TOOLS:
                    if t == "deepallo" and args.pooled:
                        sc = pooled_scores(pooled.get(str(pdb), {}), pres)
                    else:
                        sc = tool_scores(results[t].get(key), pres, r.chain)
                    row["rank_" + t] = rank_of(sc, pos_c[sid], keep_neg_c) if sid in pos_c else math.inf
                    row["scored_" + t] = bool(results[t].get(key, {}).get("status") == "ok")
                rows.append(row)

    d = pd.DataFrame(rows).drop_duplicates("site_id")
    print(("POOLED-DEEPALLO " if args.pooled else "") +
          ("CHAIN-MATCHED: " if args.chain_matched else "AS DELIVERED: ") +
          f"sites scored: {len(d)}  structures: {d.pdb_id.nunique()}  families: {d.family.nunique()}")
    if args.chain_matched:
        print("  AlloPlex's rank_af is NOT chain-matched (it is read from s13d), so its column is")
        print("  unchanged; use this run for the tool-vs-tool comparison, not against AlloPlex.")
    print(f"SELF-CHECK positive-pocket determination vs recorded {RANKCOL}: "
          f"{len(d) - len(mismatches)}/{len(d)} agree")
    if mismatches:
        print("  MISMATCHES (pocket parsing or site mapping is wrong - not reporting numbers):")
        for m in mismatches[:10]:
            print(f"    {m[0]} {m[1]} recorded rank_af={m[2]} ours_finite={m[3]}")
        raise SystemExit(1)
    if args.check:
        print("self-check passed; stopping as asked")
        return

    M = ["alloplex_af", "apop", "deepallo", "p2rank"]
    for k in (1, 3):
        fm = d.assign(**{m: (d["rank_" + m] <= k).astype(float) for m in M}) \
              .groupby("family")[M].mean()
        mu = fm.mean()
        print(f"\nTop-{k} on {'experimental structures' if EXP else 'AlphaFold 3 models'}, "
                  f"family-weighted ({len(fm)} families)")
        for m in M:
            print(f"  {m:<14} {mu[m]:.3f}")
        if k == 1:
            for m in M[1:]:
                lo, hi = boot(fm, "alloplex_af", m)
                star = "  *" if lo > 0 or hi < 0 else ""
                print(f"    AlloPlex minus {m:<10} {mu['alloplex_af']-mu[m]:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")

    fin = d[np.isfinite(d.rank_alloplex_exp)]
    e1 = (fin.rank_alloplex_exp <= 1).astype(float).groupby(fin.family).mean().mean()
    a1 = (fin.rank_alloplex_af <= 1).astype(float).groupby(fin.family).mean().mean()
    if not EXP:
        print(f"\nAlloPlex experimental -> predicted, same sites: {e1:.3f} -> {a1:.3f}  (drop {e1-a1:+.3f})")
        print("  Run with --arm exp for the same table on the experimental structures; the paired")
        print("  drop per method is then the difference between the two runs.")

    out = base / "figures" / "data" / (("step15f%s_tools" % SUF) + "%s%s.csv" % ("_chainmatched" if args.chain_matched else "",
                                                             "_pooled" if args.pooled else ""))
    d.to_csv(out, index=False)
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
