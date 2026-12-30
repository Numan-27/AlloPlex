#!/usr/bin/env python
"""
STEP 15A: THE AS-DELIVERED EVALUATION
=====================================
The paper's primary metric drops, from both training and evaluation, every pocket that overlaps an annotated
site or a symmetry-equivalent copy of one. A user is given a score for every pocket, so the headline number
must be the one with nothing removed. This script produces it.

What changes and what does not:
  - the MODEL IS UNCHANGED. Training uses exactly the step-6x rows (y >= 0), the same folds, the same inner
    split rule and the same seeds. Only the set of pockets that gets SCORED widens to every pocket.
  - the METRIC becomes multi-positive and per structure: a structure is a hit at rank k when any of its top-k
    pockets matches any allosteric site that this structure is the primary evidence for, symmetry-equivalent
    copies counted as hits. A structure whose site no pocket matches is a miss, not an exclusion.
  - the same rule scores every method on its own ranked pockets, which addresses the concern that the
    labelling criteria differed between tools.
  - family-weighted is primary; structure-weighted is printed beside it.

Because the extra pockets that overlap a site are neither clearly right nor clearly wrong, the report brackets
the answer instead of picking one convention:
  STRICT   positives are the best-matching pocket of a site and symmetry copies; every other overlapping
           pocket counts as a negative. This is the harsh end, and the honest counterpart of Table S8.
  LENIENT  positives also include any pocket sharing at least one residue with one of the structure's sites.
  JACCARD  where site residues can be compared in the structure's own numbering, positives are pockets whose
           residue Jaccard index to one of its sites reaches --tau. Not available for transferred partner
           sites, and the report says so rather than reporting a wrong number.

RUN (from ~/allosite, env allosite):
    python scripts/step15a_as_delivered.py check
    python scripts/step15a_as_delivered.py labels
    nohup python scripts/step15a_as_delivered.py score --seeds 10 > step15a.log 2>&1 &
    python scripts/step15a_as_delivered.py report --tools          # only after score has finished
Outputs: processed/dataset_v2/bench/pocket_labels_step15a.csv
         processed/dataset_v2/bench/preds_step15a/mlp__B__r{rep}__f{fold}.npz
         figures/data/report_step15a.txt, per_structure_step15a.csv
"""
import os
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6x_train_models as s6  # noqa: E402

BASE, B, D = s6.BASE, s6.B, s6.D
PRED = B / "preds_step15a"
LABELS = B / "pocket_labels_step15a.csv"
DATA = BASE / "figures" / "data"
SETS = ("stripped", "partner", "holo")
EVAL_SETS = ("partner", "stripped")          # preference order for the primary structure of a site
TAUS = (0.1, 0.2, 0.3)
RES_COLS = ("residues_assembly", "residues_mapped", "site_residues", "residues")
PPI_COLS = ("position_class", "position", "site_position", "is_ppi", "ppi")
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def save_log(name):
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / name).write_text("\n".join(LOG) + "\n")


def residue_set(cell):
    """accepts a JSON string or an already-parsed list of [chain, resnum, ...] records"""
    if isinstance(cell, str):
        if not cell.strip().startswith("["):
            return set()
        try:
            cell = json.loads(cell)
        except ValueError:
            return set()
    if not isinstance(cell, (list, tuple)):
        return set()
    try:
        return {(str(r[0]), int(r[1])) for r in cell if isinstance(r, (list, tuple)) and len(r) >= 2}
    except (ValueError, TypeError, IndexError):
        return set()


def residues_from_json(root):
    """<root>/<PDB>/sites.json as written by step 2z: site_id -> residues in that structure's numbering"""
    if not root.exists():
        return None
    out = {}
    files = 0
    for p in sorted(root.glob("*/sites.json")):
        try:
            rec = json.load(open(p))
        except (ValueError, OSError):
            continue
        files += 1
        items = rec.items() if isinstance(rec, dict) else [(None, r) for r in rec]
        for key, r in items:
            if not isinstance(r, dict):
                if key is not None:
                    out[str(key)] = residue_set(r)
                continue
            sid = str(r.get("site_id", key))
            res = r.get("residues", r.get("residues_assembly", r.get("residues_mapped")))
            if sid and res is not None:
                out[sid] = residue_set(res)
    if not files or not any(out.values()):
        return None
    say(f"    read {files} sites.json files under {root.name}, {sum(1 for v in out.values() if v)} sites with residues")
    return out


def id_set(cell):
    return {s for s in str(cell).split(",") if s and s != "nan"}


def pick(cols, wanted):
    for w in wanted:
        if w in cols:
            return w
    return None


def bools(P, col):
    if col not in P.columns:
        return np.zeros(len(P), bool)
    return P[col].astype(str).str.lower().isin(("true", "1", "1.0", "yes")).to_numpy()


def pocket_frame(set_name):
    path = D / f"pockets_{set_name}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, low_memory=False, keep_default_na=False)


def site_list(set_name, valid_pdbs=None):
    """the sites this set evaluates: site_id, pdb_id, ppi_site. From sites_<set>.csv (status ok).

    The partner table carries both the holo and the partner entry, so the pdb column is chosen as the one
    that actually matches this set's scored structures."""
    path = D / f"sites_{set_name}.csv"
    if not path.exists():
        return None
    S = pd.read_csv(path, low_memory=False, keep_default_na=False)
    if "status" in S.columns:
        S = S[S.status.astype(str) == "ok"]
    cands = [c for c in ("pdb_id", "partner_pdb", "structure_id", "holo_pdb") if c in S.columns]
    if not cands:
        return None
    col = cands[0]
    if valid_pdbs is not None and len(cands) > 1:
        col = max(cands, key=lambda c: S[c].astype(str).isin(valid_pdbs).sum())
    out = pd.DataFrame({"site_id": S.site_id.astype(str), "pdb_id": S[col].astype(str)})
    pc = pick(S.columns, PPI_COLS)
    if pc:
        out["ppi_site"] = S[pc].astype(str).str.contains("ppi", case=False).to_numpy()
    else:
        pc, ppi = ppi_sites()
        out["ppi_site"] = out.site_id.isin(ppi).to_numpy()
    out.attrs["ppi_col"] = pc
    out.attrs["pdb_col"] = col
    return out


_PPI_CACHE = None


def ppi_sites():
    """site_ids annotated as PPI-interface sites, from wherever position_class lives"""
    global _PPI_CACHE
    if _PPI_CACHE is None:
        _PPI_CACHE = (None, set())
        for path in (BASE / "processed" / "structures" / "sites_mapped.csv",
                     BASE / "processed" / "master" / "allosteric_master.csv"):
            if not path.exists():
                continue
            T = pd.read_csv(path, low_memory=False, keep_default_na=False)
            pc = pick(T.columns, PPI_COLS)
            if pc is None or "site_id" not in T.columns:
                continue
            flag = T[pc].astype(str).str.contains("ppi", case=False)
            _PPI_CACHE = (f"{pc} in {path.name}", set(T.site_id.astype(str)[flag]))
            break
    return _PPI_CACHE


def site_residues(set_name):
    """site residues in THIS set's numbering, or None when they are not on disk for this set"""
    for path in (D / f"sites_{set_name}.csv",
                 BASE / "processed" / "structures" / "sites_mapped.csv" if set_name in ("stripped", "holo") else None):
        if path is None or not path.exists():
            continue
        S = pd.read_csv(path, low_memory=False, keep_default_na=False)
        rc = pick(S.columns, RES_COLS)
        if rc is None:
            continue
        if "status" in S.columns:
            S = S[S.status.astype(str) == "ok"]
        say(f"  {set_name}: site residues from {path.name} (column '{rc}')")
        return {str(a): residue_set(b) for a, b in zip(S.site_id, S[rc])}
    root = BASE / "processed" / ("structures_partner" if set_name == "partner" else "structures")
    got = residues_from_json(root)
    if got:
        say(f"  {set_name}: site residues from {root.name}/*/sites.json (transferred by step 2z)")
        return got
    say(f"  {set_name}: no site residues in this set's numbering; the Jaccard variant is unavailable here")
    return None


# ----------------------------------------------------------------------------------------------- check
def check(args):
    say("FILES AND COUNTS")
    for n in SETS:
        f = B / f"features_{n}.npz"
        P = pocket_frame(n)
        if not f.exists() or P is None:
            say(f"  {n:<9} missing features or pockets table")
            continue
        y = np.load(f)["y"]
        sc = bools(P, "symmetric_copy")
        say(f"  {n:<9} pockets {len(P):>7}  features {len(y):>7}  positives {int((y == 1).sum()):>5}  "
            f"negatives {int((y == 0).sum()):>7}  excluded {int((y == -1).sum()):>6} "
            f"(copies {int(sc.sum())}, other overlapping {int((y == -1).sum() - sc.sum())})  "
            f"structures {P.pdb_id.nunique():>5}")
        if len(y) != len(P):
            say("    WARNING: features and the pockets table differ in length; the report cannot align them")
        for c in ("sites_primary", "sites_any"):
            if c not in P.columns:
                say(f"    WARNING: no '{c}' column; the {c.split('_')[1]} positives cannot be built")
        S = site_list(n, set(P.pdb_id.astype(str)))
        if S is None:
            say(f"    WARNING: no usable sites_{n}.csv")
        else:
            say(f"    sites_{n}.csv: {len(S)} sites, pdb column '{S.attrs.get('pdb_col')}' "
                f"(matching {int(S.pdb_id.isin(set(P.pdb_id.astype(str))).sum())}), "
                f"PPI column '{S.attrs.get('ppi_col') or 'none found'}', "
                f"PPI-annotated {int(S.ppi_site.sum())}")
    say("")
    nf = len(sorted(PRED.glob("mlp__B__r*__f*.npz"))) if PRED.exists() else 0
    say(f"PREDICTIONS in {PRED}: {nf} fold files (5 per repeat; 15 for all three repeats)")
    tools = D / "tools" / "results"
    got = sorted(p.name for p in tools.glob("*.json")) if tools.exists() else []
    say(f"TOOL RESULTS: {', '.join(got) if got else 'none found'}")
    save_log("report_step15a_check.txt")


# ----------------------------------------------------------------------------------------------- labels
_CA = {}

COV_TAUS = (0.25, 0.5)
DCC_TAUS = (4.0, 6.0, 8.0)


def ca_coords(pdb):
    """(chain, resnum) -> CA coordinate for one structure; {} when no file is found"""
    if pdb in _CA:
        return _CA[pdb]
    out = {}
    folder = s6.BASE / "processed" / "structures" / str(pdb)
    for name in ("stripped.pdb", "holo.pdb"):
        f = folder / name
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if not line.startswith("ATOM") or line[12:16].strip() != "CA":
                continue
            if line[16] not in (" ", "A"):
                continue
            try:
                num = int(line[22:26])
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            out.setdefault((line[21].strip(), num), xyz)
        if out:
            break
    _CA[pdb] = out
    return out


def centre(keys, co):
    pts = [co[k] for k in keys if k in co]
    if not pts:
        return None
    return np.asarray(pts, float).mean(axis=0)


def labels(args):
    out = []
    for n in SETS:
        P = pocket_frame(n)
        if P is None:
            continue
        say(f"{n}:")
        sres = site_residues(n)
        prim = [id_set(c) for c in P.get("sites_primary", pd.Series([""] * len(P)))]
        anys = [id_set(c) for c in P.get("sites_any", pd.Series([""] * len(P)))]
        copy = bools(P, "symmetric_copy")
        jmax = np.zeros(len(P))
        cov = np.zeros(len(P))
        dcc = np.full(len(P), np.inf)
        if sres is not None:
            pdbs = P.pdb_id.astype(str).to_numpy()
            n_nocoord = 0
            for i, cell in enumerate(P.residues if "residues" in P.columns else [""] * len(P)):
                pr = residue_set(cell)
                if not pr:
                    continue
                co = ca_coords(pdbs[i])
                cp = centre(pr, co) if co else None
                if co and cp is None:
                    n_nocoord += 1
                for sid in anys[i] | prim[i]:
                    sr = sres.get(sid)
                    if not sr:
                        continue
                    jmax[i] = max(jmax[i], len(pr & sr) / len(pr | sr))
                    cov[i] = max(cov[i], len(pr & sr) / len(sr))
                    if cp is not None:
                        cs = centre(sr, co)
                        if cs is not None:
                            dcc[i] = min(dcc[i], float(np.linalg.norm(cp - cs)))
            if n_nocoord:
                say(f"  {n_nocoord} pockets had residues but no CA coordinates; their DCC is left infinite")
        t = pd.DataFrame({"set": n, "row": np.arange(len(P)), "pdb_id": P.pdb_id.astype(str),
                          "sites_primary": [",".join(sorted(s)) for s in prim],
                          "sites_any": [",".join(sorted(s)) for s in anys],
                          "symmetric_copy": copy, "jmax": jmax.round(4),
                          "covmax": cov.round(4), "dccmin": np.round(dcc, 3),
                          "jmax_ok": sres is not None})
        say(f"  pockets with a best-match site {int((t.sites_primary != '').sum()):>6}; "
            f"sharing a residue with a site {int((t.sites_any != '').sum()):>6}; "
            f"symmetry copies {int(copy.sum()):>6}")
        if sres is not None:
            for tau in TAUS:
                say(f"  Jaccard >= {tau}: {int((jmax >= tau).sum()):>6} pockets")
            for tau in COV_TAUS:
                say(f"  site coverage >= {tau}: {int((cov >= tau).sum()):>6} pockets")
            for tau in DCC_TAUS:
                say(f"  centroid within {tau:.0f} A: {int((dcc <= tau).sum()):>6} pockets "
                    f"({int(np.isinf(dcc).sum())} pockets have no computable DCC)")
        out.append(t)
    pd.concat(out).to_csv(LABELS, index=False)
    say(f"wrote {LABELS}")
    save_log("report_step15a_labels.txt")


# ----------------------------------------------------------------------------------------------- score
def run_fold(rep, fold, sets, groups, args, device):
    """step-6x training, widened scoring: tests are ALL rows of the held-out families, y = -1 included"""
    out = PRED / f"mlp__B__r{rep}__f{fold}.npz"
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
    parts = [s6.matrix(S, "B", va)] + [s6.matrix(sets[en], "B", tests[en]) for en in evals]
    Xtr, Xva, *Xt = s6.standardise(s6.matrix(S, "B", tr), *parts)
    preds = s6.train_mlp(Xtr, S["y"][tr], Xva, S["y"][va], Xt, range(args.seeds), device)
    np.savez(out, **{f"{en}_rows": tests[en] for en in evals},
             **{f"{en}_pred": p for en, p in zip(evals, preds)})


def score(args):
    import torch
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    PRED.mkdir(parents=True, exist_ok=True)
    sets = {n: s6.load_set(n) for n in SETS if (B / f"features_{n}.npz").exists()}
    folds = pd.read_csv(B / "folds.csv", dtype={"family": str})
    say(f"scoring every pocket of {', '.join(sets)} on {device}; training rows unchanged from step 6x")
    for rep in [int(r) for r in args.repeats.split(",")]:
        gb = {k: list(g.family) for k, g in folds[folds.repeat == rep].groupby("fold")}
        groups = {n: {"group": S["meta"].family.astype(str), "groups_by_fold": gb} for n, S in sets.items()}
        for fold in range(5):
            run_fold(rep, fold, sets, groups, args, device)
            say(f"  repeat {rep} fold {fold} done")
    save_log("report_step15a_score.txt")


# ----------------------------------------------------------------------------------------------- report
def collect_all(set_name, n_rows, repeats):
    acc, cnt = np.zeros(n_rows), np.zeros(n_rows)
    for rep in repeats:
        for fold in range(5):
            f = PRED / f"mlp__B__r{rep}__f{fold}.npz"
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


def boot_family(fam, vals, n=2000, seed=20261013):
    """95% interval for the mean of per-family means, resampling families"""
    fam, vals = np.asarray(fam), np.asarray(vals, float)
    ufam = np.unique(fam)
    idx = {f: np.where(fam == f)[0] for f in ufam}
    rng = np.random.default_rng(seed)
    est = np.array([np.mean([vals[idx[f]].mean() for f in rng.choice(ufam, len(ufam), replace=True)])
                    for _ in range(n)])
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def structures(sets, rows_of):
    """(set, pdb) -> the sites for which this structure is the primary evidence"""
    primary = {}
    for n in EVAL_SETS:
        if n not in sets:
            continue
        S = site_list(n, set(rows_of[n]))
        if S is None:
            continue
        say(f"  {n}: {len(S)} sites, pdb column '{S.attrs.get('pdb_col')}', "
            f"matching this set's structures: {int(S.pdb_id.isin(set(rows_of[n])).sum())}")
        for sid, pdb in zip(S.site_id, S.pdb_id):
            primary.setdefault(sid, (n, pdb))
    held = {}
    for sid, key in primary.items():
        held.setdefault(key, set()).add(sid)
    _ex = {x.strip().upper() for x in
           os.environ.get("EXCLUDE_PDBS", "").replace(",", " ").split() if x.strip()}
    if _ex:
        _before = len(held)
        held = {k: v for k, v in held.items() if str(k[1]).upper() not in _ex}
        _nsites = sum(len(v) for v in held.values())
        say(f"  EXCLUDE_PDBS {sorted(_ex)}: removed {_before - len(held)} of {_before} "
            f"structure entries, {len(held)} left covering {_nsites} sites")
    return held


def evaluate(name, by_struct, fam_of, score_of, pos_of, ks=(1, 3)):
    rows = []
    for key, sites in by_struct.items():
        s, p = score_of(key), pos_of(key, sites)
        r = {"set": key[0], "pdb_id": key[1], "family": fam_of[key], "n_sites": len(sites)}
        if s is None or len(s) == 0 or not np.isfinite(s).any():
            for k in ks:
                r[f"hit{k}"] = 0
        else:
            ok = np.isfinite(s)
            pp = p[ok][np.argsort(-s[ok])]
            for k in ks:
                r[f"hit{k}"] = int(pp[:k].any())
        rows.append(r)
    h = pd.DataFrame(rows)
    fam = h.family.to_numpy()
    parts = []
    for k in ks:
        v = h[f"hit{k}"].to_numpy()
        fw = np.mean([v[fam == f].mean() for f in np.unique(fam)])
        lo, hi = boot_family(fam, v)
        parts.append(f"hit@{k} {fw:.3f} [{lo:.3f}, {hi:.3f}] (per structure {v.mean():.3f})")
    say(f"  {name:<24} " + "   ".join(parts))
    return h


def tie_bounds(by_struct, fam_of, score_of, pos_of, ks=(1, 3)):
    """per-structure hit@k under the best and worst possible tie-breaking"""
    rows = []
    for key, sites in by_struct.items():
        v, p = score_of(key), pos_of(key, sites)
        r = {"set": key[0], "pdb_id": key[1], "family": fam_of[key]}
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        vv, pp = v[ok], np.asarray(p, bool)[ok]
        for k in ks:
            if len(vv) == 0 or not pp.any():
                r[f"hit{k}_opt"] = r[f"hit{k}_pess"] = 0
                r[f"hit{k}_exp"] = 0.0
                continue
            t = np.sort(vv)[::-1][min(k, len(vv)) - 1]      # the k-th largest value, with multiplicity
            r[f"hit{k}_opt"] = int(bool((pp & (vv >= t)).any()))
            gt = (vv[None, :] > vv[:, None]).sum(axis=1)     # pockets scoring strictly above each pocket
            eq = (vv[None, :] == vv[:, None]).sum(axis=1)    # pockets tied with it, itself included
            r[f"hit{k}_pess"] = int(bool((pp & ((gt + eq) <= k)).any()))
            # expectation over uniformly random tie-breaking
            above = vv > t
            if (pp & above).any():
                r[f"hit{k}_exp"] = 1.0
            else:
                m = int(above.sum())
                slots = k - m
                at_t = vv == t
                n_t, p_t = int(at_t.sum()), int((pp & at_t).sum())
                if slots <= 0 or p_t == 0:
                    r[f"hit{k}_exp"] = 0.0
                elif n_t - p_t < slots:
                    r[f"hit{k}_exp"] = 1.0
                else:
                    r[f"hit{k}_exp"] = 1.0 - (math.comb(n_t - p_t, slots) / math.comb(n_t, slots))
        rows.append(r)
    return pd.DataFrame(rows)


def paired(hs, ref="AlloPlex", ks=(1, 3)):
    """AlloPlex minus each other method on the same structures, family-weighted with a family bootstrap"""
    if ref not in hs:
        return
    base = hs[ref].set_index(["set", "pdb_id"]).sort_index()
    if len(hs) < 2:
        return
    say(f"    paired differences, {ref} minus each method on {len(base)} structures, family-weighted")
    for name, h in hs.items():
        if name == ref:
            continue
        o = h.set_index(["set", "pdb_id"]).sort_index()
        common = base.index.intersection(o.index)
        fam = base.loc[common, "family"].to_numpy()
        bits = []
        for k in ks:
            d = (base.loc[common, f"hit{k}"] - o.loc[common, f"hit{k}"]).to_numpy()
            fw = np.mean([d[fam == f].mean() for f in np.unique(fam)])
            lo, hi = boot_family(fam, d)
            star = "" if lo <= 0 <= hi else "  *"
            bits.append(f"hit@{k} {fw:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")
        say(f"      vs {name:<22} " + "   ".join(bits))
    say("      * interval excludes zero")


def paired_covered(hs, cov, ref="AlloPlex", ks=(1, 3)):
    """AlloPlex minus each method on the structures where BOTH produced a prediction.

    paired() above is the as-delivered view: a method that returned nothing for a
    structure is charged a miss, which is the right headline rule -- a tool that cannot
    accept an assembly has not found the site in it.  But that folds coverage into
    ranking, and the tools do not fail at the same rate (APOP refuses any assembly over
    2000 residues, i.e. the largest complexes; PASSer returned no pockets for 98 and was
    never submitted for 85).  This block asks the narrower question: where the method did
    produce an answer, how do the rankings compare?

    A margin that holds in both views is about ranking.  One that appears only in the
    as-delivered view is partly about coverage and must be described that way.
    """
    if ref not in hs or len(hs) < 2:
        return
    base = hs[ref].set_index(["set", "pdb_id"]).sort_index()
    say("    where both produced a prediction (coverage separated from ranking)")
    for name, h in hs.items():
        if name == ref:
            continue
        keep = cov.get(name)
        if keep is None:
            continue
        keep = keep & cov.get(ref, keep)
        o = h.set_index(["set", "pdb_id"]).sort_index()
        common = base.index.intersection(o.index)
        idx = common[[k in keep for k in common]]
        if len(idx) == 0:
            say(f"      vs {name:<22} no structure with a prediction from both")
            continue
        fam = base.loc[idx, "family"].to_numpy()
        bits = []
        for k in ks:
            d = base.loc[idx, f"hit{k}"].to_numpy() - o.loc[idx, f"hit{k}"].to_numpy()
            fw = np.mean([d[fam == f].mean() for f in np.unique(fam)])
            lo, hi = boot_family(fam, d)
            star = "  *" if not (lo <= 0 <= hi) else ""
            bits.append(f"hit@{k} {fw:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")
        say(f"      vs {name:<22} n {len(idx):4d}/{len(base):<4d} " + "   ".join(bits))
    say("      n below the full count means that method returned nothing for the rest;")
    say("      read each line against the as-delivered line directly above it.")


def base_chain(ch):
    """assembly chain label -> author chain ('A-2' -> 'A'), matching step7x's single-character export"""
    return str(ch).split("-")[0].strip()


def exported_chains(held):
    """(set, pdb) -> the chains step7x exported for that structure's sites"""
    try:
        import step7x_export_for_tools as s7x
    except Exception as e:                                            # noqa: BLE001
        say(f"  chain matching unavailable: cannot import step7x ({type(e).__name__}: {e})")
        return {}
    # step7x names the ligand-stripped holo set "holo"; step15a calls the same set "stripped".
    # site_chains() branches only on "holo", so any other name silently reads the partner directory.
    S7X_SET = {"stripped": "holo"}
    per_set = {}
    for n in {k[0] for k in held}:
        try:
            per_set[n] = s7x.site_chains(S7X_SET.get(n, n))
        except Exception as e:                                        # noqa: BLE001
            say(f"  chain matching unavailable for {n}: {type(e).__name__}: {e}")
            per_set[n] = {}
    out = {}
    resolved = {n: [0, 0] for n in per_set}
    for key, sites in held.items():
        sc = per_set.get(key[0], {})
        ch = {base_chain(sc[sid][1]) for sid in sites if sid in sc}
        resolved[key[0]][0] += sum(1 for sid in sites if sid in sc)
        resolved[key[0]][1] += len(sites)
        if ch:
            out[key] = ch
    for n, (got, tot) in sorted(resolved.items()):
        src = S7X_SET.get(n, n)
        if tot and not got:
            say(f"  WARNING: {n}: step7x.site_chains('{src}') resolved 0 of {tot} sites to a chain, so every "
                f"{n} structure is UNMASKED and its numbers are the whole-assembly ones. Do not report this "
                f"run as chain-matched for {n}.")
        else:
            say(f"  {n}: {got} of {tot} sites resolved to an exported chain "
                f"(via step7x set '{src}')")
    return out


def pocket_chains(set_name):
    """pocket row -> the set of chains its residues lie on"""
    pk = pd.read_csv(D / f"pockets_{set_name}.csv", low_memory=False, keep_default_na=False)
    return [{base_chain(c) for c, *_rest in json.loads(r)} if r else set() for r in pk.residues]


def report(args):
    if not hasattr(args, "chain_matched"):
        args.chain_matched = False
    for _f in ("by_provenance", "one_per_family", "sensitivity"):
        if not hasattr(args, _f):
            setattr(args, _f, False)
    if not LABELS.exists():
        raise SystemExit("run 'labels' first")
    repeats = [int(r) for r in args.repeats.split(",")]
    have = [f"r{rep}f{fold}" for rep in repeats for fold in range(5)
            if (PRED / f"mlp__B__r{rep}__f{fold}.npz").exists()]
    if len(have) < 5 * len(repeats):
        raise SystemExit(f"predictions incomplete: {len(have)} of {5 * len(repeats)} fold files in {PRED}. "
                         f"'score' must finish before 'report'; use --repeats to report the finished ones.")
    L = pd.read_csv(LABELS, low_memory=False, keep_default_na=False)
    sets = {n: s6.load_set(n) for n in SETS if (B / f"features_{n}.npz").exists()}
    say(f"AS-DELIVERED EVALUATION: every pocket ranked, nothing removed; repeats {repeats}")
    say("family-weighted mean of per-family means, 95% family-bootstrap interval")

    scores, lab, fams, rows_of = {}, {}, {}, {}
    for n, S in sets.items():
        meta = S["meta"]
        l = L[L.set == n].sort_values("row")
        if len(l) != len(meta) or not (l.pdb_id.to_numpy() == meta.pdb_id.astype(str).to_numpy()).all():
            raise SystemExit(f"{n}: labels and features are not row-aligned ({len(l)} vs {len(meta)}); rerun 'labels'")
        scores[n] = collect_all(n, len(meta), repeats)
        lab[n] = l.reset_index(drop=True)
        fams[n] = meta.family.astype(str).to_numpy()
        m = meta.pdb_id.astype(str).to_numpy()
        rows_of[n] = {pdb: np.where(m == pdb)[0] for pdb in pd.unique(m)}

    held = structures(sets, rows_of)
    held = {k: v for k, v in held.items() if k[0] in sets and k[1] in rows_of[k[0]]}
    if args.nonppi:
        ppi = set()
        for n in EVAL_SETS:
            S = site_list(n, set(rows_of[n])) if n in rows_of else None
            if S is not None:
                ppi |= set(S.site_id[S.ppi_site])
        held = {k: (v - ppi) for k, v in held.items()}
        held = {k: v for k, v in held.items() if v}
        say(f"restricted to non-PPI sites: {len(ppi)} PPI-annotated sites dropped")
    fam_of = {k: fams[k[0]][rows_of[k[0]][k[1]]][0] for k in held}
    if getattr(args, "one_per_family", False):
        rng = np.random.default_rng(20261207)
        by_fam = {}
        for k in sorted(held):
            by_fam.setdefault(fam_of[k], []).append(k)
        keep = set()
        for f in sorted(by_fam):
            ks = by_fam[f]
            keep.add(ks[int(rng.integers(len(ks)))])
        say(f"ONE SITE PER FAMILY: {len(keep)} of {len(held)} structures kept, one per family, seed 20261207.")
        say("  The most conservative view: no family contributes more than one structure. Intervals widen")
        say("  accordingly; report this as a robustness check, not as the headline.")
        held = {k: v for k, v in held.items() if k in keep}
        fam_of = {k: fam_of[k] for k in held}
    say(f"structures evaluated: {len(held)} in {len(set(fam_of.values()))} families, "
        f"covering {sum(len(v) for v in held.values())} sites "
        f"({sum(1 for k in held if k[0] == 'partner')} partner, "
        f"{sum(1 for k in held if k[0] == 'stripped')} ligand-stripped holo)")

    def pos_builder(kind, tau=None):
        def f(key, sites):
            n, pdb = key
            r = rows_of[n][pdb]
            l = lab[n].iloc[r]
            copy = l.symmetric_copy.astype(str).str.lower().isin(("true", "1", "1.0", "yes")).to_numpy()
            if kind == "jaccard":
                return (l.jmax.to_numpy() >= tau) | copy
            if kind == "coverage":
                if "covmax" not in l.columns:
                    raise SystemExit("labels has no 'covmax' column - re-run 'labels' after this patch")
                return (l["covmax"].to_numpy(float) >= tau) | copy
            if kind == "dcc":
                if "dccmin" not in l.columns:
                    raise SystemExit("labels has no 'dccmin' column - re-run 'labels' after this patch")
                return (l["dccmin"].to_numpy(float) <= tau) | copy
            col = "sites_primary" if kind == "strict" else "sites_any"
            hit = np.array([bool(id_set(c) & sites) for c in l[col]])
            return hit | copy
        return f

    mask_of = {}
    if args.chain_matched:
        exp = exported_chains(held)
        pch = {}
        for n in sets:
            try:
                pch[n] = pocket_chains(n)
            except Exception as e:                                    # noqa: BLE001
                say(f"  pocket chains unavailable for {n}: {type(e).__name__}: {e}")
        kept = dropped = 0
        for key in held:
            n, pdb = key
            r = rows_of[n][pdb]
            ch = exp.get(key)
            if ch is None or n not in pch:
                mask_of[key] = np.ones(len(r), bool)
                continue
            m = np.array([bool(pch[n][i] & ch) for i in r], bool)
            if not m.any():                       # no pocket on the exported chain: leave the structure alone
                m = np.ones(len(r), bool)
            mask_of[key] = m
            kept += int(m.sum())
            dropped += int((~m).sum())
        n_noexp = sum(1 for k in held if k not in exp)
        say(f"CHAIN-MATCHED: candidate pockets restricted to the chain step7x exported for each site.")
        say(f"  {kept} pockets kept, {dropped} masked out; "
            f"{n_noexp} of {len(held)} structures had no exported chain and were left unmasked.")
        say("  The same restriction is applied to every method, AlloPlex and tools alike.")

    def masked(getter):
        if not args.chain_matched:
            return lambda k: getter(k[0], rows_of[k[0]][k[1]])

        def f(k):
            v = np.asarray(getter(k[0], rows_of[k[0]][k[1]]), float).copy()
            m = mask_of.get(k)
            if m is not None and len(m) == len(v):
                v[~m] = np.nan
            return v
        return f

    say("POOL SIZES: candidate pockets each method ranks per structure (finite scores only)")
    say("     hit@k is easier from a smaller pool, so these must be comparable for the hit@k")
    say("     differences below to mean anything.")
    for _name, _getter in methods(sets, scores, args):
        _g = masked(_getter)
        _fin, _nz, _dis, _tie, _atmax = [], [], [], [], []
        for _k in held:
            _v = np.asarray(_g(_k), float)
            _f = _v[np.isfinite(_v)]
            _fin.append(len(_f))
            _nz.append(int((_f != 0).sum()))
            if len(_f):
                _u, _n = np.unique(_f, return_counts=True)
                _dis.append(len(_u))
                _tie.append(int(_n.max()))
                _atmax.append(int(_n[np.argmax(_u)]))
            else:
                _dis.append(0)
                _tie.append(0)
                _atmax.append(0)
        _fin = np.asarray(_fin, float)
        say(f"  {_name:<24} finite {np.median(_fin):5.1f}  nonzero {np.median(_nz):5.1f}  "
            f"distinct {np.median(_dis):5.1f}  top tie {np.median(_tie):5.1f}  "
            f"tie at max {np.median(_atmax):4.1f}  no-score structures {int((_fin == 0).sum())}")
    say("     distinct close to finite with a small top tie means real per-pocket scores. A large top tie")
    say("     with nonzero far below finite means the ranking is mostly a padded block broken by row order.")
    say("     tie at max above 1 means the method's own top-1 is being picked by row order, not by score.")
    say("")

    out = []

    def convention(kind, label, tau=None, only=None):
        say(label)
        use = held if only is None else {k: v for k, v in held.items() if k[0] in only}
        hs, tb, cov = {}, {}, {}
        for name, getter in methods(sets, scores, args):
            _gc = masked(getter)
            cov[name] = {k for k in use
                         if np.isfinite(np.asarray(_gc(k), float)).any()}
            h = evaluate(name, use, {k: fam_of[k] for k in use},
                         masked(getter),
                         pos_builder(kind, tau))
            h["method"], h["convention"] = name, kind if tau is None else f"{kind}{tau}"
            h["chain_matched"] = int(bool(args.chain_matched))
            hs[name] = h
            out.append(h)
            tb[name] = tie_bounds(use, {k: fam_of[k] for k in use},
                                  masked(getter), pos_builder(kind, tau))
        paired(hs)
        paired_covered(hs, cov)
        if "AlloPlex" in tb and len(tb) > 1:
            say("    expected over random tie-breakings (the figure to quote)")
            base = tb["AlloPlex"].set_index(["set", "pdb_id"]).sort_index()
            for name, t in tb.items():
                if name == "AlloPlex":
                    continue
                o = t.set_index(["set", "pdb_id"]).sort_index()
                j = base.join(o, how="inner", rsuffix="_o")
                fam = j.family.to_numpy()
                bits = []
                for k in (1, 3):
                    d = (j[f"hit{k}_exp"].to_numpy(float) - j[f"hit{k}_exp_o"].to_numpy(float))
                    fw = np.mean([d[fam == f].mean() for f in np.unique(fam)])
                    lo, hi = boot_family(fam, d)
                    bits.append(f"hit@{k} {fw:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                                + ("  *" if not (lo <= 0 <= hi) else " "))
                say(f"      vs {name:<22} " + "   ".join(bits))
            say("    worst case over all tie-breakings: AlloPlex pessimistic minus each method optimistic")
            base = tb["AlloPlex"].set_index(["set", "pdb_id"]).sort_index()
            for name, t in tb.items():
                if name == "AlloPlex":
                    continue
                o = t.set_index(["set", "pdb_id"]).sort_index()
                j = base.join(o, how="inner", rsuffix="_o")
                fam = j.family.to_numpy()
                bits = []
                for k in (1, 3):
                    d = (j[f"hit{k}_pess"].to_numpy(float) - j[f"hit{k}_opt_o"].to_numpy(float))
                    fw = np.mean([d[fam == f].mean() for f in np.unique(fam)])
                    lo, hi = boot_family(fam, d)
                    bits.append(f"hit@{k} {fw:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                                + ("  *" if not (lo <= 0 <= hi) else " "))
                say(f"      vs {name:<22} " + "   ".join(bits))
            say("      * holds under every tie-breaking; unstarred means the difference depends on row order")

    convention("strict", "STRICT: positives are the best-matching pocket of a site, plus symmetry copies")
    convention("lenient", "LENIENT: positives are any pocket sharing a residue with a site, plus symmetry copies")
    ok = {n for n in EVAL_SETS if n in lab and str(lab[n].jmax_ok.iloc[0]).lower() in ("true", "1")}
    n_ok = sum(1 for k in held if k[0] in ok)
    if n_ok:
        miss = ", ".join(sorted(set(EVAL_SETS) & set(lab) - ok))
        convention("jaccard", f"JACCARD >= {args.tau} on the {n_ok} of {len(held)} structures whose site residues "
                              f"are on disk in their own numbering"
                              + (f" ({miss} sites were transferred by alignment in step 2z and their residues were "
                                 f"not kept, so those structures are left out of this variant)" if miss else ""),
                   args.tau, only=ok)
    else:
        say("JACCARD variant skipped: no set has site residues in its own numbering.")

    if getattr(args, "sensitivity", False):
        if not n_ok:
            say("")
            say("SENSITIVITY skipped: no set has site residues in its own numbering, so neither coverage")
            say("nor DCC can be computed.")
        else:
            say("")
            say("POCKET-DEFINITION SENSITIVITY: the same comparison under two further definitions")
            say("     coverage f = the pocket holds at least fraction f of the SITE's residues; asymmetric,")
            say("     so a large pocket that swallows the site counts, where Jaccard marks it down.")
            say("     DCC d = the pocket centroid lies within d angstroms of the site centroid; independent")
            say("     of pocket size. Read across all three definitions: a comparison that survives only")
            say("     one of them is about pocket geometry, not about allostery.")
            for tau in COV_TAUS:
                say("")
                convention("coverage", f"COVERAGE >= {tau} on the {n_ok} structures with site residues on disk",
                           tau, only=ok)
            for tau in DCC_TAUS:
                say("")
                convention("dcc", f"CENTROID WITHIN {tau:.0f} A on the {n_ok} structures with site residues "
                                  f"on disk", tau, only=ok)
    if getattr(args, "by_provenance", False):
        say("")
        say("BY STRUCTURE PROVENANCE: each source scored on its own structures")
        say("     partner = the modulator was never present in this structure.")
        say("     stripped = a holo structure with the modulator removed, so the pocket may keep its imprint;")
        say("     this is the optimistic half, and the partner half is the honest test.")
        names = {"partner": "partner structures, modulator never present",
                 "stripped": "ligand-stripped holo structures"}
        for n in sorted(sets):
            n_here = sum(1 for k in held if k[0] == n)
            if not n_here:
                continue
            say("")
            convention("strict", f"STRICT on {n_here} {names.get(n, n)}", only={n})
            convention("lenient", f"LENIENT on {n_here} {names.get(n, n)}", only={n})

    DATA.mkdir(parents=True, exist_ok=True)
    tag = "_chainmatched" if args.chain_matched else ""
    # a non-default results directory goes in the tag, so scoring a second set of
    # tool files cannot overwrite the report from the first
    _rd = os.environ.get("TOOLS_RESULTS_DIR", "results")
    if _rd != "results":
        tag += "_" + _rd.replace("results_", "").strip("_")
    if getattr(args, "sensitivity", False):
        tag += "_sens"
    if getattr(args, "by_provenance", False):
        tag += "_prov"
    if getattr(args, "one_per_family", False):
        tag += "_1perfam"
    pd.concat(out).to_csv(DATA / f"per_structure_step15a{tag}.csv", index=False)
    save_log(f"report_step15a{tag}.txt")
    say(f"wrote {DATA / f'report_step15a{tag}.txt'} and per_structure_step15a{tag}.csv")


def methods(sets, scores, args):
    out = [("AlloPlex", lambda n, r: scores[n][r]),
           ("fpocket druggability", lambda n, r: sets[n]["fp"][r, 1].astype(float))]
    if not args.tools:
        return out
    try:
        import step7y_score_tools as s7
        man = pd.read_csv(D / "tools" / "manifest.csv")
        pocket_res = {}
        for n in sets:
            pk = pd.read_csv(D / f"pockets_{n}.csv", low_memory=False, keep_default_na=False)
            pocket_res[n] = [[(c, int(num)) for c, num, *_ in json.loads(r)] for r in pk.residues]
        _rdir = os.environ.get("TOOLS_RESULTS_DIR", "results")
        for path in sorted((D / "tools" / _rdir).glob("*.json")):
            sc, _ = s7.scores_for_tool(json.load(open(path)), man, sets, pocket_res)
            out.append((path.stem, lambda n, r, sc=sc: sc[n][r] if n in sc else np.full(len(r), np.nan)))
    except Exception as e:                                            # noqa: BLE001
        say(f"  tools skipped: {type(e).__name__}: {e}")
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("labels")
    s = sub.add_parser("score")
    s.add_argument("--seeds", type=int, default=10)
    s.add_argument("--repeats", default="0,1,2")
    s.add_argument("--cpu", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--tau", type=float, default=0.2, choices=TAUS)
    r.add_argument("--repeats", default="0,1,2")
    r.add_argument("--nonppi", action="store_true", help="drop PPI-annotated sites (the paper's scope)")
    r.add_argument("--by-provenance", dest="by_provenance", action="store_true",
                       help="also score partner and stripped-holo structures separately")
    r.add_argument("--one-per-family", dest="one_per_family", action="store_true",
                       help="keep one structure per family, the most conservative view")
    r.add_argument("--sensitivity", action="store_true",
                       help="also score under coverage and DCC pocket definitions")
    r.add_argument("--chain-matched", dest="chain_matched", action="store_true",
                       help="restrict every method to the chain step7x exported for each site")
    r.add_argument("--tools", action="store_true")
    a = ap.parse_args()
    {"check": check, "labels": labels, "score": score, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
