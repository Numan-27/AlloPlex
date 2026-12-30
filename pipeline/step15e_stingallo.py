#!/usr/bin/env python
"""
STEP 15E: BENCHMARKING STINGALLO
================================
A pocket-independent predictor gives an orthogonal check; STINGAllo (10.1016/j.csbj.2024.10.036) is used here. Two
properties of that service decide how it can be benchmarked at all, and both belong in the paper:

  RATE LIMIT   the public API allows 100 requests and 30 distinct PDB entries per IP per day. Querying all
               2,234 benchmark structures would take about 75 days, so the comparison must run on a
               family-stratified subset, built up over several days. This script is resumable: it caches
               every response and queries only --max-pdbs new entries per run.
  NO SCORES    it returns a plain list of residue numbers, with no per-residue score and no site ranking.
               Top-1 and hit@k cannot be computed for it. The comparison therefore has to be residue-level:
               precision, recall and F1 of predicted residues against the annotated allosteric site, with
               the same measure computed for our own top-ranked pocket.

RUN (from ~/allosite, env allosite; needs network access to the service):
    python scripts/step15e_stingallo.py check                  # one live request, and the chain mapping
    python scripts/step15e_stingallo.py fetch --max-pdbs 28    # run once a day; resumable
    python scripts/step15e_stingallo.py report
Outputs: processed/dataset_v2/tools/stingallo/<PDB>_<CHAIN>.json
         figures/data/report_step15e.txt
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6x_train_models as s6  # noqa: E402
import step15a_as_delivered as s15a  # noqa: E402

BASE, B, D = s6.BASE, s6.B, s6.D
CACHE = D / "tools" / "stingallo"
DATA = BASE / "figures" / "data"
API = "https://stingallo.cbi.cnptia.embrapa.br/api/afrs"
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def save_log(name):
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / name).write_text("\n".join(LOG) + "\n")


def base_chain(ch):
    """assembly chain label -> original author chain ('A-2' -> 'A')"""
    return str(ch).split("-")[0].strip()


def site_residues():
    """site_id -> (pdb_id, {(chain, resnum)}) in author numbering, chains de-suffixed"""
    out = {}
    for path in (BASE / "processed" / "structures" / "sites_mapped.csv", D / "sites_stripped.csv"):
        if not path.exists():
            continue
        S = pd.read_csv(path, low_memory=False, keep_default_na=False)
        rc = next((c for c in ("residues_assembly", "residues") if c in S.columns), None)
        if rc is None:
            continue
        if "status" in S.columns:
            S = S[S.status.astype(str) == "ok"]
        for r in S.itertuples():
            res = {(base_chain(c), n) for c, n in s15a.residue_set(getattr(r, rc))}
            if res:
                out[str(r.site_id)] = (str(r.pdb_id), res)
        say(f"  site residues from {path.name} (column '{rc}'): {len(out)} sites")
        return out
    raise SystemExit("no site table with a residue column found")


def targets(args):
    """the (pdb, chain) pairs to query, family-stratified, one row per site-bearing chain"""
    sites = site_residues()
    meta = pd.read_csv(B / "meta_stripped.csv", keep_default_na=False)
    fam = meta.drop_duplicates("pdb_id").set_index("pdb_id").family.astype(str)
    if args.pdbs:
        want = {l.strip().upper() for l in open(args.pdbs) if l.strip()}
        rows = [(p, c) for _s, (p, res) in sites.items() for c in {x[0] for x in res} if p.upper() in want]
    else:
        rng = np.random.default_rng(7)
        by_fam = {}
        for sid, (p, res) in sites.items():
            f = fam.get(p)
            if f is None:
                continue
            by_fam.setdefault(f, []).append((p, sorted({x[0] for x in res})))
        rows = []
        for f in sorted(by_fam):
            pick = by_fam[f]
            idx = rng.permutation(len(pick))[: args.per_family]
            for i in idx:
                p, chains = pick[i]
                for c in chains[: args.max_chains]:
                    rows.append((p, c))
    seen, out = set(), []
    for p, c in rows:
        if (p, c) not in seen and c.isalnum():
            seen.add((p, c))
            out.append((p, c))
    return out, sites


def fetch_one(pdb, chain, timeout=30, api=API):
    url = f"{api}?pdb_id={pdb}&chain_id={chain}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


# ----------------------------------------------------------------------------------------------- check
def check(args):
    rows, sites = targets(args)
    say(f"queryable (pdb, chain) pairs: {len(rows)} over {len({p for p, _ in rows})} entries")
    say(f"cached already: {len(list(CACHE.glob('*.json'))) if CACHE.exists() else 0}")
    say("")
    say("EXAMPLE OF THE RESIDUE KEYS WE WILL COMPARE AGAINST")
    for sid, (p, res) in list(sites.items())[:3]:
        say(f"  {sid} ({p}): {sorted(res)[:8]}{' ...' if len(res) > 8 else ''}")
    say("  (chain labels are de-suffixed, so an assembly chain 'A-2' is queried as 'A')")
    say("")
    if rows:
        p, c = rows[0]
        say(f"ONE LIVE REQUEST: {args.api}?pdb_id={p}&chain_id={c}")
        try:
            got = fetch_one(p, c, api=args.api)
            say(f"  ok: {json.dumps(got)[:300]}")
            say("  the service is reachable from this machine")
        except urllib.error.HTTPError as e:
            say(f"  HTTP {e.code}: {e.reason}"
                + ("  (404 just means no prediction for that chain)" if e.code == 404 else "")
                + ("  (429 means the daily limit is already used up)" if e.code == 429 else ""))
        except Exception as e:                                          # noqa: BLE001
            say(f"  FAILED: {type(e).__name__}: {e}")
            say("  if this is a network error, the service cannot be reached from this machine and the")
            say("  comparison has to be run from somewhere with outbound access")
    save_log("report_step15e_check.txt")


def write_list(args):
    """the target list, so the fetching can be done on any machine with outbound access"""
    rows, _sites = targets(args)
    out = DATA / "stingallo_targets.csv"
    DATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["pdb_id", "chain_id"]).to_csv(out, index=False)
    say(f"wrote {out}: {len(rows)} (entry, chain) pairs over {len({p for p, _ in rows})} entries")
    say("Fetch them anywhere with outbound access using fetch_stingallo.py, then copy the JSON files into")
    say(f"  {CACHE}")
    save_log("report_step15e_list.txt")


# ----------------------------------------------------------------------------------------------- fetch
def fetch(args):
    CACHE.mkdir(parents=True, exist_ok=True)
    rows, _sites = targets(args)
    done_pdb = {f.stem.split("_")[0] for f in CACHE.glob("*.json")}
    todo, new_pdbs = [], set()
    for p, c in rows:
        if (CACHE / f"{p}_{c}.json").exists():
            continue
        if p not in done_pdb and p not in new_pdbs:
            if len(new_pdbs) >= args.max_pdbs:
                continue
            new_pdbs.add(p)
        todo.append((p, c))
    say(f"{len(todo)} requests for {len(new_pdbs)} new entries "
        f"(daily limits: 100 requests, 30 entries; --max-pdbs {args.max_pdbs})")
    ok = err = 0
    for i, (p, c) in enumerate(todo, 1):
        if i > args.max_requests:
            say(f"  stopping at the request cap ({args.max_requests})")
            break
        try:
            got = fetch_one(p, c, api=args.api)
            (CACHE / f"{p}_{c}.json").write_text(json.dumps(got))
            ok += 1
        except urllib.error.HTTPError as e:
            # RETRYABLE: a rate limit or a server fault says nothing about this entry, so it is not cached
            if e.code in (400, 404):
                (CACHE / f"{p}_{c}.json").write_text(json.dumps({"error": e.code}))
            err += 1
            if e.code == 429:
                say(f"  429 at request {i}: the daily allowance is used up, stopping. "
                    f"{len(list(CACHE.glob('*.json')))} entries cached so far; run again tomorrow.")
                break
            if e.code >= 500:
                say(f"  HTTP {e.code} at request {i}: the service is having trouble, stopping. "
                    f"Nothing was cached for it; try again later.")
                break
        except Exception as e:                                          # noqa: BLE001
            say(f"  {p}_{c}: {type(e).__name__}: {e}")
            err += 1
        time.sleep(args.sleep)
    say(f"fetched {ok}, errors {err}; cache now holds "
        f"{len(list(CACHE.glob('*.json')))} responses for {len({f.stem.split('_')[0] for f in CACHE.glob('*.json')})} entries")
    save_log("report_step15e_fetch.txt")


# ----------------------------------------------------------------------------------------------- report
def prf(pred, true):
    if not pred:
        return 0.0, 0.0, 0.0
    tp = len(pred & true)
    p = tp / len(pred)
    r = tp / len(true) if true else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


_COORDS = {}

# STINGAllo's published test set, transcribed from Tables 4 and 5 of Omage et al. 2024
# (Comput Struct Biotechnol J, doi:10.1016/j.csbj.2024.10.036). These are the chains the paper states were
# held out of training. The paper's text says 91 test chains; this transcription holds the entries printed in
# the two tables, so check it against the published tables before relying on the split.
# Everything NOT in here is of unknown status: it may never have been in ASBench at all, or it may have been
# in the training or validation split. Do not describe the complement as contaminated.
STING_TEST = {
    # Table 4 - all AFRs inside FPocket pockets
    ("3ETE", "C"), ("1EFA", "B"), ("2W4I", "E"), ("2Q5O", "A"), ("4AVC", "A"), ("3HQP", "C"),
    ("1ZDS", "B"), ("2HIM", "A"), ("2PUV", "D"), ("1EFA", "C"), ("4ETZ", "A"), ("3LSF", "B"),
    ("4HYW", "B"), ("2W4I", "B"), ("3UO9", "B"), ("2HVW", "B"), ("1H9G", "A"), ("4KFB", "B"),
    ("3L3V", "A"), ("3FUD", "A"), ("4KFB", "A"), ("4EJ8", "A"), ("4I1R", "A"),
    # Table 5 - only a fraction of AFRs inside FPocket pockets
    ("2V4Y", "F"), ("1XXA", "B"), ("3ETG", "A"), ("2ZFZ", "B"), ("1LDB", "D"), ("2ZFZ", "F"),
    ("1XXA", "F"), ("3ETG", "D"), ("4A2U", "F"), ("2I7N", "B"), ("3GCD", "D"), ("3PTZ", "D"),
    ("3NWY", "E"), ("3R6S", "C"), ("3PG9", "B"), ("1XTU", "C"), ("1XTU", "D"), ("4MBS", "A"),
    ("2I7P", "C"), ("3IFA", "C"), ("1G3L", "C"), ("4KZT", "Y"), ("3DBA", "B"), ("1G3L", "B"),
    ("1B4B", "A"), ("1B4B", "B"), ("3I54", "D"), ("2D60", "A"), ("1B4B", "C"), ("3R6S", "A"),
    ("4JKT", "A"), ("3NWY", "F"), ("2D5Z", "B"), ("1EM6", "B"), ("1G3L", "A"), ("3S87", "A"),
    ("3MWB", "B"), ("1F2U", "A"), ("4NBN", "A"), ("3N25", "D"), ("1QW7", "B"), ("2QMX", "B"),
    ("3E3N", "B"), ("2Q8M", "B"), ("1I7S", "A"), ("4BQH", "A"), ("2RDE", "A"), ("2NW8", "A"),
    ("1PCQ", "A"), ("3QEL", "C"), ("2IEG", "A"), ("1F2U", "D"), ("2NW8", "B"), ("1LVW", "C"),
    ("2D5X", "B"), ("2WU1", "A"), ("3KGF", "B"), ("3UO9", "D"), ("3BZ7", "A"), ("3VQ8", "B"),
    ("2YLO", "A"), ("1MP3", "A"), ("4G1N", "A"), ("4LRL", "D"), ("4G1N", "D"), ("2ATS", "A"),
    ("2BU6", "A"), ("1F2U", "C"), ("2VD3", "A"), ("1CE8", "A"), ("1BGA", "A"), ("1H78", "A"),
    ("3F6G", "A"),
}
STING_TEST_PDBS = {p for p, _c in STING_TEST}

DCC_OK = 4.0  # Angstroms; the success threshold used by Omage et al. 2024


def coords_for(pdb):
    """(chain, resnum) -> CA coordinate, read from the structure on disk. {} if no structure is found."""
    if pdb in _COORDS:
        return _COORDS[pdb]
    out = {}
    folder = BASE / "processed" / "structures" / str(pdb)
    for name in ("stripped.pdb", "holo.pdb"):
        f = folder / name
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            if line[16] not in (" ", "A"):      # keep one altloc only
                continue
            try:
                num = int(line[22:26])
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            out.setdefault((line[21].strip(), num), xyz)
        if out:
            break
    _COORDS[pdb] = out
    return out


def centroid(keys, co):
    """mean CA position of the residues that resolve, and how many did"""
    pts = [co[k] for k in keys if k in co]
    if not pts:
        return None, 0
    a = np.asarray(pts, float)
    return a.mean(axis=0), len(pts)


def dcc(pred, true, co, min_true_frac=0.5):
    """distance between predicted and annotated centroids.

    nan  = the annotated site itself could not be placed, so the site tells us nothing and is excluded.
    inf  = the site was placed but the method gave no placeable prediction. That is a failure, not a
           missing measurement, and it must stay in the denominator: dropping it would quietly remove
           every entry where a method returned nothing.
    """
    ct, nt = centroid(true, co)
    if ct is None or not true or nt / len(true) < min_true_frac:
        return float("nan")
    cp, _npd = centroid(pred, co)
    if cp is None:
        return float("inf")
    return float(np.linalg.norm(cp - ct))


def dcc_nearest(pred, pdb, sites, co, min_true_frac=0.5):
    """DCC to the nearest annotated site in the same structure - credits a symmetry-equivalent copy"""
    best = float("nan")
    for _sid, (q, res) in sites.items():
        if q != pdb:
            continue
        d = dcc(pred, res, co, min_true_frac)
        if np.isnan(d):
            continue
        if np.isnan(best) or d < best:
            best = d
    return best


def report(args):
    if not CACHE.exists() or not list(CACHE.glob("*.json")):
        raise SystemExit("nothing cached yet - run 'fetch' first")
    sites = site_residues()
    meta = pd.read_csv(B / "meta_stripped.csv", keep_default_na=False)
    fam = meta.drop_duplicates("pdb_id").set_index("pdb_id").family.astype(str)
    P = pd.read_csv(D / "pockets_stripped.csv", low_memory=False, keep_default_na=False)
    pres = [{(base_chain(c), n) for c, n in s15a.residue_set(x)} for x in P.residues]
    ppdb = P.pdb_id.astype(str).to_numpy()
    scores = s15a.collect_all("stripped", len(P), [int(r) for r in args.repeats.split(",")])

    # STINGAllo predictions, pooled over the chains fetched for each entry
    sting, queried = {}, {}
    for f in sorted(CACHE.glob("*.json")):
        pdb, chain = f.stem.split("_", 1)
        queried.setdefault(pdb, set()).add(base_chain(chain))
        try:
            rec = json.loads(f.read_text())
        except ValueError:
            continue
        if "allosteric_residues" not in rec:
            continue
        got = set()
        for v in rec["allosteric_residues"]:
            try:
                n = int(str(v).strip())
            except ValueError:
                continue
            if n <= 0:
                continue            # 0 and -1 are the service's "nothing found" sentinel, not a residue
            got.add((chain, n))
        sting.setdefault(pdb, set()).update(got)   # an entry with no usable residue stays, as an empty set
    say(f"STINGAllo predictions for {len(sting)} entries "
        f"({len(list(CACHE.glob('*.json')))} responses cached)")

    rows = []
    for sid, (pdb, true) in sites.items():
        if pdb not in sting:
            continue
        f = fam.get(pdb)
        if f is None:
            continue
        idx = np.where(ppdb == pdb)[0]
        if not len(idx):
            continue
        sc = scores[idx]
        if not np.isfinite(sc).any():
            continue
        top = idx[int(np.nanargmax(np.where(np.isfinite(sc), sc, -np.inf)))]
        # the chain-matched counterpart: best pocket among those touching the chain we queried
        qc = queried.get(pdb, set())
        cand = [k for k in idx if {c for c, _n in pres[k]} & qc]
        ctop, c_restricted = top, 0
        if cand:
            csc = scores[cand]
            if np.isfinite(csc).any():
                ctop = cand[int(np.nanargmax(np.where(np.isfinite(csc), csc, -np.inf)))]
                c_restricted = 1
        ap, ar, af = prf(pres[top], true)
        sp, sr, sf = prf(sting[pdb], true)
        co = coords_for(pdb)
        prim = {x.strip() for x in str(P.sites_primary.iloc[top]).split(",") if x.strip()}
        anys = {x.strip() for x in str(P.sites_any.iloc[top]).split(",") if x.strip()}
        symc = bool(P.symmetric_copy.iloc[top])
        rows.append({"site_id": sid, "pdb_id": pdb, "family": f,
                     "alloplex_dcc": dcc(pres[top], true, co),
                     "sting_dcc": dcc(sting[pdb], true, co),
                     "alloplex_p_chain": prf(pres[ctop], true)[0],
                     "alloplex_f1_chain": prf(pres[ctop], true)[2],
                     "alloplex_d1_chain": int(len(pres[ctop] & true) >= 1),
                     "alloplex_d2_chain": int(len(pres[ctop] & true) >= 2),
                     "alloplex_dcc_chain": dcc(pres[ctop], true, co),
                     "n_pocket_chain": len(pres[ctop]),
                     "chain_restricted": c_restricted,
                     "alloplex_hit_strict": int(sid in prim or symc),
                     "alloplex_hit_lenient": int(sid in anys),
                     "sting_none": int(not sting[pdb]),
                     "sting_tested": int(pdb.upper() in STING_TEST_PDBS),
                     "alloplex_p": ap, "alloplex_r": ar, "alloplex_f1": af,
                     "sting_p": sp, "sting_r": sr, "sting_f1": sf,
                     "alloplex_d1": int(len(pres[top] & true) >= 1),
                     "alloplex_d2": int(len(pres[top] & true) >= 2),
                     "sting_d1": int(len(sting[pdb] & true) >= 1),
                     "sting_d2": int(len(sting[pdb] & true) >= 2),
                     "n_true": len(true), "n_sting": len(sting[pdb]), "n_pocket": len(pres[top])})
    if not rows:
        raise SystemExit("no site could be compared; check that the cached entries are in the benchmark")
    T = pd.DataFrame(rows)
    say(f"sites compared: {len(T)} in {T.family.nunique()} families, {T.pdb_id.nunique()} entries")
    say("")
    say("RESIDUE-LEVEL AGREEMENT WITH THE ANNOTATED SITE (family-weighted, 95% family bootstrap)")
    famv = T.family.to_numpy()
    for name, cols in (("AlloPlex top-ranked pocket", ("alloplex_p", "alloplex_r", "alloplex_f1")),
                       ("STINGAllo predicted residues", ("sting_p", "sting_r", "sting_f1"))):
        bits = []
        for lab, c in zip(("precision", "recall", "F1"), cols):
            v = T[c].to_numpy()
            fw = np.mean([v[famv == f].mean() for f in np.unique(famv)])
            lo, hi = s15a.boot_family(famv, v)
            bits.append(f"{lab} {fw:.3f} [{lo:.3f}, {hi:.3f}]")
        say(f"  {name:<30} " + "  ".join(bits))
    d = (T.alloplex_f1 - T.sting_f1).to_numpy()
    fw = np.mean([d[famv == f].mean() for f in np.unique(famv)])
    lo, hi = s15a.boot_family(famv, d)
    say(f"  paired difference in F1, AlloPlex minus STINGAllo: {fw:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        + ("  *" if not (lo <= 0 <= hi) else ""))
    say("")
    say("DETECTION: did the prediction touch the annotated site at all (size-independent)")
    for name, cols in (("AlloPlex top-ranked pocket", ("alloplex_d1", "alloplex_d2")),
                       ("STINGAllo predicted residues", ("sting_d1", "sting_d2"))):
        bits = []
        for lab, c in zip(("overlap >= 1 residue", "overlap >= 2 residues"), cols):
            v = T[c].to_numpy(float)
            fw = np.mean([v[famv == f].mean() for f in np.unique(famv)])
            lo, hi = s15a.boot_family(famv, v)
            bits.append(f"{lab} {fw:.3f} [{lo:.3f}, {hi:.3f}]")
        say(f"  {name:<30} " + "  ".join(bits))
    for lab, c in (("overlap >= 1", ("alloplex_d1", "sting_d1")),
                   ("overlap >= 2", ("alloplex_d2", "sting_d2"))):
        d = (T[c[0]].astype(float) - T[c[1]].astype(float)).to_numpy()
        fw = np.mean([d[famv == f].mean() for f in np.unique(famv)])
        lo, hi = s15a.boot_family(famv, d)
        say(f"  paired difference, AlloPlex minus STINGAllo, {lab}: {fw:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            + ("  *" if not (lo <= 0 <= hi) else ""))
    say("")
    say("The two views disagree by construction: precision rewards a sparse prediction, detection rewards a")
    say("broad one. Report both, with the residue counts below, and state that no single metric is fair")
    say("between a residue-level and a pocket-level method.")
    say("")
    say("")
    say(f"DCC: distance between predicted and annotated site centroids, success at <= {DCC_OK:.0f} A")
    say("     (the metric Omage et al. 2024 report STINGAllo's 78% on; it does not depend on set size)")
    nnone = int(T.sting_none.sum())
    if nnone:
        say(f"  STINGAllo returned no prediction for {nnone} of {len(T)} sites "
            f"(a single residue numbered 0 or -1). Those count as failures below, not as missing data.")
    Tdcc = T[~T.alloplex_dcc.isna() & ~T.sting_dcc.isna()]
    if len(Tdcc) < 5:
        say(f"  only {len(Tdcc)} of {len(T)} sites could be placed - DCC not reported.")
    else:
        if len(Tdcc) < len(T):
            say(f"  {len(T) - len(Tdcc)} of {len(T)} sites excluded: the annotated site itself "
                f"could not be placed")
        dfam = Tdcc.family.to_numpy()
        for title, ca, cs in (("whole assembly (AlloPlex ranks every subunit)", "alloplex_dcc", "sting_dcc"),
                              ("chain-matched (both methods on the queried chain)",
                               "alloplex_dcc_chain", "sting_dcc")):
            say(f"  {title}:")
            for name, c in (("AlloPlex top-ranked pocket", ca), ("STINGAllo predicted residues", cs)):
                v = Tdcc[c].to_numpy(float)
                hit = (v <= DCC_OK).astype(float)
                fin = v[np.isfinite(v)]
                hfw = np.mean([hit[dfam == f].mean() for f in np.unique(dfam)])
                hlo, hhi = s15a.boot_family(dfam, hit)
                med = f"{np.median(fin):5.1f}" if len(fin) else "   na"
                say(f"    {name:<30} median DCC {med} A (n={len(fin)})  "
                    f"success {hfw:.3f} [{hlo:.3f}, {hhi:.3f}]")
            dh = ((Tdcc[ca] <= DCC_OK).astype(float) - (Tdcc[cs] <= DCC_OK).astype(float)).to_numpy()
            fw = np.mean([dh[dfam == f].mean() for f in np.unique(dfam)])
            lo, hi = s15a.boot_family(dfam, dh)
            say(f"    paired difference in success, AlloPlex minus STINGAllo: "
                f"{fw:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("  *" if not (lo <= 0 <= hi) else ""))
    say("")
    say("CHAIN-MATCHED COMPARISON (both methods restricted to the chain the API was asked about)")
    say("     The queries were built from each site's own chain, so STINGAllo never had to find the right")
    say("     subunit. Restricting AlloPlex to pockets touching that chain equalises what each was given;")
    say("     this is the comparison to report, and the whole-assembly figures above are the unmatched one.")
    nrestr = int(T.chain_restricted.sum())
    say(f"  {nrestr} of {len(T)} sites had a pocket on the queried chain to rank; "
        f"the rest fall back to the whole-assembly pocket.")
    famv3 = T.family.to_numpy()
    for lab, ca, cs in (("precision", "alloplex_p_chain", "sting_p"),
                        ("F1", "alloplex_f1_chain", "sting_f1"),
                        ("detection >= 1", "alloplex_d1_chain", "sting_d1"),
                        ("detection >= 2", "alloplex_d2_chain", "sting_d2")):
        a = T[ca].to_numpy(float)
        b = T[cs].to_numpy(float)
        afw = np.mean([a[famv3 == f].mean() for f in np.unique(famv3)])
        bfw = np.mean([b[famv3 == f].mean() for f in np.unique(famv3)])
        lo, hi = s15a.boot_family(famv3, a - b)
        say(f"  {lab:<16} AlloPlex {afw:.3f}  STINGAllo {bfw:.3f}  "
            f"difference {afw - bfw:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            + ("  *" if not (lo <= 0 <= hi) else ""))
    say(f"  median residues in the chain-matched pocket: {T.n_pocket_chain.median():.0f} "
        f"(whole-assembly pocket {T.n_pocket.median():.0f}, STINGAllo {T.n_sting.median():.0f})")
    say("")
    say("POCKET-LEVEL HIT FOR AlloPlex under step15a's conventions (symmetry copies credited)")
    say("     STINGAllo has no pocket ranking, so there is no counterpart for it - this is here to show")
    say("     how much of the residue-level gap is the symmetry artefact reappearing.")
    famv2 = T.family.to_numpy()
    for lab, c in (("strict (site's own pocket or a symmetry copy)", "alloplex_hit_strict"),
                   ("lenient (any pocket the site is listed against)", "alloplex_hit_lenient")):
        v = T[c].to_numpy(float)
        fw = np.mean([v[famv2 == f].mean() for f in np.unique(famv2)])
        lo, hi = s15a.boot_family(famv2, v)
        say(f"  {lab:<48} {fw:.3f} [{lo:.3f}, {hi:.3f}]")
    say(f"  residue-overlap detection on the same sites, for contrast: "
        f"{np.mean([T.alloplex_d1.to_numpy(float)[famv2 == f].mean() for f in np.unique(famv2)]):.3f}")
    say("")
    say("CONFIRMED OUT-OF-SAMPLE FOR STINGAllo (chains in its published test tables)")
    Tc = T[T.sting_tested == 1]
    say(f"  {len(Tc)} of {len(T)} compared sites are on entries STINGAllo states it held out of training;")
    say(f"  the rest are of unknown status - possibly never in ASBench, possibly in its training split.")
    if len(Tc) < 5:
        say("  too few to report separately. This is the comparison to ask the authors to make possible:")
        say("  their training/validation chain list would settle it for every entry.")
    else:
        cfam = Tc.family.to_numpy()
        for lab, ca, cs in (("F1 (whole assembly)", "alloplex_f1", "sting_f1"),
                            ("F1 (chain-matched)", "alloplex_f1_chain", "sting_f1"),
                            ("detection (whole assembly)", "alloplex_d1", "sting_d1"),
                            ("detection (chain-matched)", "alloplex_d1_chain", "sting_d1"),
                            ("DCC success (whole assembly)", "alloplex_dcc", "sting_dcc"),
                            ("DCC success (chain-matched)", "alloplex_dcc_chain", "sting_dcc")):
            a = Tc[ca].to_numpy(float)
            b = Tc[cs].to_numpy(float)
            if lab.startswith("DCC success"):
                ok = ~np.isnan(a) & ~np.isnan(b)   # inf is a failure, not missing data - keep it
                if ok.sum() < 5:
                    say(f"  {lab:<28} too few sites whose annotated site could be placed")
                    continue
                a, b, ff = (a[ok] <= DCC_OK).astype(float), (b[ok] <= DCC_OK).astype(float), cfam[ok]
            else:
                ff = cfam
            afw = np.mean([a[ff == f].mean() for f in np.unique(ff)])
            bfw = np.mean([b[ff == f].mean() for f in np.unique(ff)])
            lo, hi = s15a.boot_family(ff, a - b)
            say(f"  {lab:<28} AlloPlex {afw:.3f}  STINGAllo {bfw:.3f}  "
                f"difference {afw - bfw:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                + ("  *" if not (lo <= 0 <= hi) else ""))
    say("")
    say(f"median residues predicted: STINGAllo {T.n_sting.median():.0f}, "
        f"our top pocket {T.n_pocket.median():.0f}, annotated site {T.n_true.median():.0f}")
    say("Note for the paper: STINGAllo returns an unranked residue list with no scores, so Top-1 and hit@k")
    say("cannot be computed for it. Report the chain-matched view: the queries were built from each")
    say("site's own chain, so only there is the information equal. DCC is their own published")
    say("metric and is independent of how many residues each method emits. The subset is")
    say("set by the service's limit of 30 entries per IP per day.")
    T.to_csv(DATA / "stingallo_step15e.csv", index=False)
    save_log("report_step15e.txt")
    say(f"wrote {DATA / 'report_step15e.txt'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "list", "fetch", "report"):
        p = sub.add_parser(name)
        p.add_argument("--pdbs", default="", help="file of PDB IDs to use instead of a stratified sample")
        p.add_argument("--per-family", type=int, default=1, dest="per_family")
        p.add_argument("--max-chains", type=int, default=1, dest="max_chains")
        if name in ("check", "fetch"):
            p.add_argument("--api", default=API, help="override the service URL (try the www. host)")
        if name == "fetch":
            p.add_argument("--max-pdbs", type=int, default=28, dest="max_pdbs")
            p.add_argument("--max-requests", type=int, default=95, dest="max_requests")
            p.add_argument("--sleep", type=float, default=1.5)
        if name == "report":
            p.add_argument("--repeats", default="0,1,2")
    a = ap.parse_args()
    {"check": check, "list": write_list, "fetch": fetch, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
