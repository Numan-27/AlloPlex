#!/usr/bin/env python
"""
step15c_score_tools.py  --  score the published tools on the time-split set.

WHAT THIS IS FOR
  step10e_new_test_set.py `score` evaluates AlloPlex, fpocket druggability and raw fpocket
  score on the 105 complexes released from 2024 on, and produced Table 7 (AlloPlex Top-1
  0.467, druggability 0.390, paired +0.076 [+0.000, +0.146]). It does not score the
  external tools. This adds APOP, DeepAllo and P2Rank from results_step15c/, in the same
  convention, in one pass, so all six methods are ranked on identical pocket tables.

  step10e is left untouched: the published numbers stay reproducible from the script that
  made them, and this script's figures can be compared against them directly.

THE CONVENTION, inherited from step10e.ranks_with_copies
  - positive = the pocket with the best Jaccard against the annotated site, requiring >= 0.1
  - pockets touching the site, or the same residues on a chain of the same entity, are
    removed from the negatives rather than counted as hits: that is the symmetry credit
    the symmetry correction turns on
  - rank = 1 + (negatives above) + 0.5 * (negatives tied), i.e. the expected rank under
    random tie-breaking
  - a complex where nothing reaches Jaccard 0.1 is a miss (rank infinity), not a drop

ONE TRAP THIS SCRIPT EXISTS TO AVOID
  In that formula the positive's own score is `s`. If a tool produced no score for the
  positive pocket, s is NaN, every comparison against it is False, and the method is
  handed rank 1 -- a perfect hit for a tool that found nothing. So a positive without a
  finite score is scored as a miss here, which is the same as-delivered rule step15a uses.
  Unscored NEGATIVES are left as NaN, which correctly counts them as ranked below.

CHAIN MATCHING
  P2Rank and APOP ran on whole newset assemblies; DeepAllo accepts one chain and received
  the chain holding most of each site's residues. That is the same inequality corrected on
  the main benchmark, and the abstract now claims the protocol "gives every method the same
  chain", so --chain-matched is the figure to report. It restricts every method, AlloPlex
  included, to pockets touching the chain the step15c export used. Run both ways: the
  unmatched numbers are what Table 7 currently holds, and the difference is worth showing.

RUN (from ~/allosite)
    python scripts/step15c_score_tools.py --chain-matched
    python scripts/step15c_score_tools.py                  # unmatched, for comparison

  Writes figures/data/report_step15c_tools{_chainmatched}.txt and a per-complex CSV.
  Needs a GPU-capable environment (it recomputes the pocket tables through ESM-2); add
  --cpu to force CPU, and --limit N for a quick check first.
"""

import argparse
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

N = BASE / "processed" / "newset"
T = BASE / "processed" / "dataset_v2" / "tools"
OUT = BASE / "figures" / "data"

TOOL_FILES = {"apop": "apop.json", "deepallo": "deepallo.json", "p2rank": "p2rank.json"}
J_TOOL = 0.5          # step7y's threshold for mapping a tool pocket onto one of ours
J_SITE = 0.1          # step10e's threshold for a pocket counting as the site

_LOG = []


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg)
    _LOG.append(msg)


# --------------------------------------------------------------------------- tool loading
def load_tools(rdir):
    """-> {tool: {key: entry}}; a missing file is reported and skipped, never silently"""
    out = {}
    for name, fn in TOOL_FILES.items():
        p = rdir / fn
        if not p.exists():
            say(f"  {name}: {p} not found, skipped")
            continue
        d = json.load(open(p))
        ok = sum(1 for v in d.values() if v.get("status") == "ok" and v.get("pockets"))
        say(f"  {name}: {len(d)} keys, {ok} with pockets")
        out[name] = d
    return out


def tool_pocket_sets(entry, chains_here, exported_chain):
    """tool pockets -> [(score, residue set)], exactly as step7y.scores_for_tool does it.

    Two cases, and the difference decides whether a per-chain tool is scored fairly:

      all_chains true  (APOP, P2Rank): the tool ran on the whole assembly and its
        residues carry chain labels, so the set is {(chain, resnum)} and it is compared
        against our whole pocket.

      all_chains absent (DeepAllo): the tool saw ONE chain and emits bare residue
        numbers on it, so the set is {resnum} and it must be compared against our
        pocket's residues RESTRICTED to that chain. Comparing a single-chain prediction
        against a pocket spanning several chains can never reach Jaccard 0.5, which
        silently scores the tool as having found nothing.
    """
    import step7y_score_tools as s7
    whole = bool(entry.get("all_chains"))
    out = []
    for p in entry.get("pockets") or []:
        raw = p.get("residues") or []
        try:
            score = float(p.get("score"))
        except (TypeError, ValueError):
            continue
        if whole:
            res = {(c, n) for c in chains_here for n in s7.tool_residues(raw, c)}
        else:
            res = set(s7.tool_residues(raw, exported_chain))      # bare residue numbers
        if res:
            out.append((score, res))
    return out


def tool_scores_on_pockets(entry, pres, chains_here, exported_chain):
    """-> np.array over our pockets: the best-matching tool pocket's score, else NaN"""
    whole = bool(entry.get("all_chains"))
    sc = np.full(len(pres), np.nan)
    tp = tool_pocket_sets(entry, chains_here, exported_chain)
    if not tp:
        return sc
    for i, p in enumerate(pres):
        # step7y's rule: a whole-assembly tool is matched against the full pocket, a
        # per-chain tool against the pocket's residues on the chain it was given
        mine = p if whole else {n for c, n in p if c == exported_chain}
        if not mine:
            continue
        best, bj = np.nan, 0.0
        for s, t in tp:
            j = len(mine & t) / len(mine | t)
            if j >= J_TOOL and j > bj:
                best, bj = s, j
        sc[i] = best
    return sc


# ------------------------------------------------------------------------------ ranking
def rank_with_copies(pres, scores, site, ent):
    """step10e.ranks_with_copies, with the NaN-positive trap closed.

    Returns (rank or inf, n_candidates). A positive the method did not score is a miss,
    because otherwise `neg > nan` is False everywhere and it would be handed rank 1.
    """
    scores = np.asarray(scores, float)
    sc = {(ent.get(c, c), n) for c, n in site}
    js = [len(p & site) / len(p | site) if p else 0.0 for p in pres]
    if not js:
        return math.inf, 0
    b = int(np.argmax(js))
    touched = {i for i, p in enumerate(pres)
               if (p & site) or ({(ent.get(c, c), n) for c, n in p} & sc)}
    neg = scores[[i for i in range(len(pres)) if i not in touched]]
    if js[b] < J_SITE:
        return math.inf, len(neg) + 1
    s = scores[b]
    if not np.isfinite(s):                      # the trap
        return math.inf, len(neg) + 1
    above = np.nansum(neg > s)
    tied = np.nansum(neg == s)
    return 1 + float(above) + 0.5 * float(tied), len(neg) + 1


# ------------------------------------------------------------------------------- reporting
def boot_family(fam, vals, n=2000, seed=20261213):
    rng = np.random.default_rng(seed)
    fam = np.asarray(fam)
    vals = np.asarray(vals, float)
    uf = np.unique(fam)
    out = []
    for _ in range(n):
        pick = rng.choice(uf, len(uf), replace=True)
        num = den = 0.0
        for f in pick:
            v = vals[fam == f]
            num += np.nansum(v)
            den += len(v)
        out.append(num / den if den else np.nan)
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def report(d, methods):
    grp = d.nearest_training_family.where(d.nearest_training_family != "", d.pdb_id).to_numpy()
    say("")
    say(f"COVERAGE: complexes for which each method produced a usable score")
    for m in methods:
        n_ok = int(np.isfinite(d[f"score_present_{m}"]).sum()) if f"score_present_{m}" in d else len(d)
        say(f"  {m:<22} {int(d[f'score_present_{m}'].sum()):>4} of {len(d)}"
            if f"score_present_{m}" in d else f"  {m:<22} {len(d):>4} of {len(d)}")
    say("")
    say("TOP-1 and TOP-3, mean [95% family-bootstrap interval] on Top-1")
    for m in methods:
        r = d[f"rank_{m}"].to_numpy(float)
        t1 = (r <= 1).astype(float)
        t3 = (r <= 3).astype(float)
        lo, hi = boot_family(grp, t1)
        say(f"  {m:<22} Top-1 {t1.mean():.3f} [{lo:.3f}, {hi:.3f}]   Top-3 {t3.mean():.3f}")
    say("")
    say("PAIRED DIFFERENCES, AlloPlex minus each method, on all complexes")
    say("     a method that produced nothing for a complex is charged a miss there,")
    say("     which is the as-delivered rule used throughout the paper")
    ra = d["rank_alloplex"].to_numpy(float)
    for m in methods:
        if m == "alloplex":
            continue
        rm = d[f"rank_{m}"].to_numpy(float)
        bits = []
        for k in (1, 3):
            diff = (ra <= k).astype(float) - (rm <= k).astype(float)
            lo, hi = boot_family(grp, diff)
            star = "  *" if not (lo <= 0 <= hi) else ""
            bits.append(f"Top-{k} {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")
        say(f"  vs {m:<20} " + "   ".join(bits))
    say("      * interval excludes zero")

    # the same, restricted to complexes the competing method actually scored
    say("")
    say("WHERE BOTH PRODUCED A SCORE (coverage separated from ranking)")
    for m in methods:
        if m == "alloplex" or f"score_present_{m}" not in d:
            continue
        keep = d[f"score_present_{m}"].to_numpy(bool) & d["score_present_alloplex"].to_numpy(bool)
        if keep.sum() == 0:
            say(f"  vs {m:<20} no complex scored by both")
            continue
        g2 = grp[keep]
        bits = []
        for k in (1, 3):
            diff = (ra[keep] <= k).astype(float) - (d[f"rank_{m}"].to_numpy(float)[keep] <= k).astype(float)
            lo, hi = boot_family(g2, diff)
            star = "  *" if not (lo <= 0 <= hi) else ""
            bits.append(f"Top-{k} {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")
        say(f"  vs {m:<20} n {int(keep.sum()):>3}/{len(d):<3} " + "   ".join(bits))

    say("")
    say("BY FAMILY STATUS (new family = no training family above 30% identity)")
    for st, g in d.groupby("family_status"):
        parts = [f"{m} {(g[f'rank_{m}'].to_numpy(float) <= 1).mean():.3f}" for m in methods]
        say(f"  {st:<34} n={len(g):>3}  Top-1: " + ", ".join(parts))


# ----------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain-matched", action="store_true",
                    help="restrict every method to pockets touching the exported chain")
    ap.add_argument("--results-dir", default="results_step15c")
    ap.add_argument("--manifest", default="manifest_step15c_newset.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    import torch
    import alloplex_predict as pp
    import step10e_new_test_set as s10e
    import step6x_train_models as s6

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    say(f"TIME-SPLIT TOOL COMPARISON   device {device}   "
        f"chain-matched {bool(args.chain_matched)}")

    man = pd.read_csv(T / args.manifest)
    chain_of = {str(r.pdb_id): str(r.chain) for r in man.itertuples()}
    say(f"manifest {args.manifest}: {len(man)} rows, {len(chain_of)} structures")

    say(f"tool results from {args.results_dir}:")
    tools = load_tools(T / args.results_dir)
    if not tools:
        sys.exit("no tool result files found; nothing to compare")
    key_of = {p: f"newset__{p}__{c}" for p, c in chain_of.items()}

    b = pd.read_csv(N / "built.csv")
    b = b[b.used]
    if args.limit:
        b = b.head(args.limit)
    root = N / "structures"

    seqs = {}
    for r in b.itertuples():
        site = json.loads(r.residues_assembly)
        main = Counter(x[0] for x in site).most_common(1)[0][0]
        ch = pp.chains_of(root / r.pdb_id / "stripped.pdb").get(main, [])
        seqs[r.pdb_id] = "".join(x[2] for x in ch)
    hits = s10e.family_hits(seqs)

    folds = pd.read_csv(s6.B / "folds.csv", dtype={"family": str})
    fold = folds[folds.repeat == 0].set_index("family").fold
    mroot = next((BASE / "models" / m for m in ("alloplex_v1", "prism_v1")
                  if (BASE / "models" / m).exists()))
    members = {"all": pp.load_members(mroot, device)}
    esm = pp.ESM(device)
    fpocket = shutil.which("fpocket") or str(
        Path.home() / "apps" / "miniforge3" / "envs" / "allosite" / "bin" / "fpocket")

    own = [("alloplex", "alloplex_score"), ("druggability", "druggability_score"),
           ("fpocket", "score")]
    methods = [m for m, _ in own] + list(tools)
    rows, mismatches = [], 0

    for r in b.itertuples():
        ident, fam = hits.get(r.pdb_id, (0.0, ""))
        k = int(fold.get(fam, -1)) if ident >= 0.3 else -1
        kk = f"f{k}" if k >= 0 else "all"
        if kk not in members:
            members[kk] = pp.load_members(mroot, device, f"member_{kk}_s*.pt")
        try:
            P = pp.score_structure(root / r.pdb_id / "stripped.pdb", N / "work" / r.pdb_id,
                                   fpocket, esm, members[kk], device)
        except Exception as e:                                       # noqa: BLE001
            say(f"  {r.pdb_id}: failed - {type(e).__name__}: {e}")
            continue

        site = {(c, int(n)) for c, n, *_ in json.loads(r.residues_assembly)}
        cm = json.load(open(root / r.pdb_id / "chainmap.json"))
        ent = {c: v.get("entity") for c, v in cm.items()}
        pres = [{(c, int(n)) for c, n, *_ in row} for row in P.residues]
        chains_here = {c for p in pres for c, _ in p}
        exported = chain_of.get(r.pdb_id, "")

        keep = list(range(len(pres)))
        if args.chain_matched and exported:
            m_keep = [i for i, p in enumerate(pres) if any(c == exported for c, _ in p)]
            if m_keep:                       # never empty the pool
                keep = m_keep
        pres_k = [pres[i] for i in keep]

        out = {"pdb_id": r.pdb_id, "release": r.release, "modulator": r.modulator,
               "n_pockets": len(P), "n_pockets_used": len(pres_k),
               "exported_chain": exported,
               "identity_to_training": round(ident, 3),
               "nearest_training_family": fam if ident >= 0.3 else "",
               "family_status": "seen family (held-out networks)" if k >= 0 else "new family"}

        for name, col in own:
            sc = P[col].to_numpy(float)[keep]
            rk, _ = rank_with_copies(pres_k, sc, site, ent)
            out[f"rank_{name}"] = rk
            out[f"score_present_{name}"] = True
            # cross-check against step10e on the unrestricted pool, to prove the
            # reimplementation of its rule is faithful
            if not args.chain_matched:
                ref, _ = s10e.ranks_with_copies(P, site, cm, col)
                if np.isfinite(ref) != np.isfinite(rk) or (
                        np.isfinite(ref) and abs(ref - rk) > 1e-9):
                    out[f"mismatch_{name}"] = f"{rk} vs step10e {ref}"
                    globals()["_MM"] = True

        for tname, data in tools.items():
            entry = data.get(key_of.get(r.pdb_id, ""), None)
            if not entry or entry.get("status") != "ok" or not entry.get("pockets"):
                out[f"rank_{tname}"] = math.inf
                out[f"score_present_{tname}"] = False
                continue
            sc_all = tool_scores_on_pockets(entry, pres, chains_here, exported)
            sc = sc_all[keep]
            rk, _ = rank_with_copies(pres_k, sc, site, ent)
            out[f"rank_{tname}"] = rk
            out[f"score_present_{tname}"] = bool(np.isfinite(sc).any())

        rows.append(out)
        say(f"  {r.pdb_id} ({out['family_status']}, {len(pres_k)}/{len(P)} pockets): "
            + ", ".join(f"{m} {out[f'rank_{m}']}" for m in methods))

    if not rows:
        sys.exit("no complexes scored")
    d = pd.DataFrame(rows)
    for m in methods:
        if f"score_present_{m}" not in d:
            d[f"score_present_{m}"] = True
        d[f"score_present_{m}"] = d[f"score_present_{m}"].fillna(False).astype(bool)

    mm = [c for c in d.columns if c.startswith("mismatch_")]
    if mm and d[mm].notna().any().any():
        say("")
        say("WARNING: this script's ranking disagrees with step10e.ranks_with_copies on")
        say("some complexes. The published figures come from step10e, so investigate")
        say("before reporting anything below.")
        for c in mm:
            for v in d[c].dropna().head(5):
                say(f"  {c}: {v}")
    elif not args.chain_matched:
        say("")
        say("cross-check: ranking matches step10e.ranks_with_copies on every complex for")
        say("AlloPlex, druggability and raw fpocket score, so the convention is faithful")

    report(d, methods)

    tag = "_chainmatched" if args.chain_matched else ""
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / f"step15c_tools{tag}.csv", index=False)
    (OUT / f"report_step15c_tools{tag}.txt").write_text("\n".join(_LOG) + "\n")
    print(f"\nwrote {OUT / f'report_step15c_tools{tag}.txt'} and step15c_tools{tag}.csv")


if __name__ == "__main__":
    main()
