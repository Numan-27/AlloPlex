#!/usr/bin/env python
"""
STEP 14A: DOES ALLOPLEX HOLD UP WITH STRICTER PROTEIN FAMILIES?
=========================================================================================================
The paper's families are MMseqs2 clusters at >= 30 % identity / 50 % coverage. Remote homologs (same fold,
< 30 % identity) can therefore sit in different cross-validation folds. This script merges the paper's
families into stricter "superfamilies" and repeats cross-validation with whole superfamilies held out:

  seq      two families are merged when any of their chains align at >= --min-id identity (default 0.20)
           and >= --cov coverage (MMseqs2, high sensitivity)
  fold     (optional, --foldseek) also merged when any two structures share a fold: Foldseek alignment
           TM-score >= --tm (default 0.5) - catches homologs that sequence search misses

Everything else is identical to the paper and to step 13c: feature set B, the AlloPlex MLP, focal loss,
same inner-validation rule, --seeds networks per fold, evaluation on PRIMARY sites. The reference is the
step-13c 'baseline' run (paper families, folds.csv repeat 0, same seeds); if it is missing it is trained here.

RUN (from ~/allosite, env allosite; GPU; mmseqs on PATH; foldseek optional):
    python scripts/step14a_strict_families.py cluster                 # superfamilies at 20 % identity
    python scripts/step14a_strict_families.py cluster --foldseek      # + structure (fold) similarity
    python scripts/step14a_strict_families.py train                   # 5 folds x 3 seeds (~1 h on a GPU)
    python scripts/step14a_strict_families.py report
Output: processed/dataset_v2/bench/strict_families.csv, preds_step14a/*.npz,
        figures/data/report_step14a.txt
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6x_train_models as s6  # noqa: E402
import step13_common as c13  # noqa: E402

BASE = s6.BASE
STRUCT = BASE / "processed" / "structures"
FAM_CSV = s6.B / "strict_families.csv"
PRED = s6.B / "preds_step14a"
REF = s6.B / "preds_step13c"
DATA = BASE / "figures" / "data"
LOG = []
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
         "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
         "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M"}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


class UF:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def chain_seqs(pdb_path):
    seqs, seen = {}, set()
    for line in open(pdb_path):
        if line.startswith("ATOM  "):
            ch, num, ic = line[21], line[22:26], line[26]
            if (ch, num, ic) in seen:
                continue
            seen.add((ch, num, ic))
            seqs[ch] = seqs.get(ch, "") + THREE.get(line[17:20].strip(), "X")
    return {c: s for c, s in seqs.items() if len(s.replace("X", "")) >= 20}


def pdb_family():
    meta = pd.read_csv(s6.B / "meta_stripped.csv", usecols=["pdb_id", "family"], keep_default_na=False)
    return meta.drop_duplicates("pdb_id").set_index("pdb_id").family.astype(str)


def cluster(args):
    fam = pdb_family()
    pdbs = [p for p in fam.index if (STRUCT / p / "stripped.pdb").exists()]
    say(f"structures: {len(pdbs)}; paper families: {fam.loc[pdbs].nunique()}")
    uf = UF(sorted(set(fam.loc[pdbs])))
    work = Path(tempfile.mkdtemp(prefix="step14a_"))
    # ---- sequence edges
    mm = shutil.which("mmseqs")
    if not mm:
        raise SystemExit("mmseqs not on PATH")
    fs = shutil.which("foldseek")
    if args.foldseek and not fs:
        say("--foldseek was given but foldseek is not on PATH, so only the sequence search is used; "
            "install it with  conda install -c conda-forge -c bioconda foldseek  for a stricter merge")
    fa = work / "chains.fa"
    with open(fa, "w") as f:
        for p in pdbs:
            for c, s in chain_seqs(STRUCT / p / "stripped.pdb").items():
                f.write(f">{p}__{c}\n{s}\n")
    m8 = work / "seq.m8"
    subprocess.run([mm, "easy-search", str(fa), str(fa), str(m8), str(work / "tmp"), "--min-seq-id",
                    str(args.min_id), "-c", str(args.cov), "--cov-mode", "0", "-s", "7.5", "-e", "1e-3",
                    "--format-output", "query,target,pident,qcov,tcov,evalue", "--threads", str(args.threads)],
                   check=True, stdout=subprocess.DEVNULL)
    h = pd.read_csv(m8, sep="\t", header=None, names=["q", "t", "pid", "qcov", "tcov", "e"])
    h["fq"] = h.q.str.split("__").str[0].map(fam)
    h["ft"] = h.t.str.split("__").str[0].map(fam)
    h = h[(h.fq != h.ft) & h.fq.notna() & h.ft.notna()]
    for a, b in zip(h.fq, h.ft):
        uf.union(a, b)
    n_seq = len({tuple(sorted(x)) for x in zip(h.fq, h.ft)})
    say(f"sequence search (>= {args.min_id:.0%} identity, >= {args.cov:.0%} coverage): {n_seq} family pairs linked")
    # ---- optional fold edges
    if args.foldseek and fs:
        sdir = work / "structs"
        sdir.mkdir()
        for p in pdbs:
            (sdir / f"{p}.pdb").symlink_to(STRUCT / p / "stripped.pdb")
        f8 = work / "fold.m8"
        subprocess.run([fs, "easy-search", str(sdir), str(sdir), str(f8), str(work / "ftmp"), "--format-output",
                        "query,target,alntmscore,evalue", "-e", "1e-3", "--threads", str(args.threads)],
                       check=True, stdout=subprocess.DEVNULL)
        g = pd.read_csv(f8, sep="\t", header=None, names=["q", "t", "tm", "e"])
        g["q"] = g.q.str.replace(r"\.pdb.*$", "", regex=True).str.split("_").str[0]
        g["t"] = g.t.str.replace(r"\.pdb.*$", "", regex=True).str.split("_").str[0]
        g = g[g.tm >= args.tm]
        g["fq"], g["ft"] = g.q.map(fam), g.t.map(fam)
        g = g[(g.fq != g.ft) & g.fq.notna() & g.ft.notna()]
        for a, b in zip(g.fq, g.ft):
            uf.union(a, b)
        say(f"Foldseek (TM-score >= {args.tm}): {len({tuple(sorted(x)) for x in zip(g.fq, g.ft)})} family pairs linked")
    shutil.rmtree(work, ignore_errors=True)
    out = pd.DataFrame({"family": sorted(uf.p)})
    out["strict"] = ["S" + uf.find(f) for f in out.family]
    sites = pd.read_csv(s6.D / "sites_stripped.csv", low_memory=False)
    sites = sites[sites.status == "ok"]
    per = sites.pdb_id.map(fam).map(out.set_index("family").strict).value_counts()
    out.to_csv(FAM_CSV, index=False)
    sz = out.strict.value_counts()
    say(f"paper families {len(out)} -> strict groups {out.strict.nunique()}; families merged into a larger group: "
        f"{int((out.strict.map(sz) > 1).sum())}; largest group: {sz.iloc[0]} families, {int(per.iloc[0])} sites "
        f"({per.iloc[0] / per.sum():.1%} of sites)")
    say(f"wrote {FAM_CSV}")


def strict_groups(meta, st):
    """strict group of every pocket row; a family missing from strict_families.csv keeps its own group"""
    f = meta.family.astype(str)
    return f.map(st).fillna("S" + f)


def strict_folds(meta, st, seed):
    """greedy: largest strict groups (by positive pockets) first, each to the fold with the fewest so far"""
    grp = strict_groups(meta, st)
    n = (meta.y == 1).groupby(grp).sum()
    rng = np.random.default_rng(seed)
    order = sorted(n.index, key=lambda g: (-n[g], rng.random()))
    load, gbf = [0] * 5, {k: [] for k in range(5)}
    for g in order:
        k = int(np.argmin(load))
        gbf[k].append(g)
        load[k] += int(n[g])
    return grp, gbf, load


def run_fold(tag, fold, sets, groups, args, device):
    out = PRED / f"{tag}__r0__f{fold}.npz"
    if out.exists():
        return
    S, g = sets["stripped"], groups["stripped"]
    lab = S["y"] >= 0
    test_g = set(g["groups_by_fold"][fold])
    is_test = g["group"].isin(test_g).to_numpy()
    train_groups = sorted(set(g["group"][~is_test & lab]))
    rng = np.random.default_rng(s6.SEED + fold)                      # same rule as step 6x (repeat 0)
    inner = set(rng.choice(train_groups, max(1, int(s6.INNER_FRAC * len(train_groups))), replace=False))
    is_inner = g["group"].isin(inner).to_numpy()
    tr, va = np.where(lab & ~is_test & ~is_inner)[0], np.where(lab & ~is_test & is_inner)[0]
    evals = [e for e in ("stripped", "partner") if e in sets]
    tests = {en: np.where(groups[en]["group"].isin(test_g).to_numpy() & (sets[en]["y"] >= 0))[0] for en in evals}
    Xtr, Xva, *Xt = s6.standardise(s6.matrix(S, "B", tr), s6.matrix(S, "B", va),
                                   *[s6.matrix(sets[en], "B", tests[en]) for en in evals])
    members = c13.train_members(Xtr, S["y"][tr], Xva, S["y"][va], range(args.seeds), device)
    preds = [np.zeros(len(x)) for x in Xt]
    for s, state, best in members:
        m = c13.load_state(state, Xtr.shape[1], device)
        for k, X in enumerate(Xt):
            preds[k] += c13.predict(m, X, device) / len(members)
    np.savez(out, **{f"{en}_rows": tests[en] for en in evals}, **{f"{en}_pred": p for en, p in zip(evals, preds)})


def train(args):
    import torch
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    PRED.mkdir(parents=True, exist_ok=True)
    sets = {n: s6.load_set(n) for n in ("stripped", "partner") if (s6.B / f"features_{n}.npz").exists()}
    st = pd.read_csv(FAM_CSV, dtype=str).set_index("family").strict
    _, gbf, load = strict_folds(sets["stripped"]["meta"], st, s6.SEED)
    say(f"strict folds: {sum(len(v) for v in gbf.values())} groups; positive pockets per fold {load}")
    t0 = time.time()
    groups = {n: {"group": strict_groups(S["meta"], st), "groups_by_fold": gbf} for n, S in sets.items()}
    for fold in range(5):
        run_fold("strict", fold, sets, groups, args, device)
        say(f"  done strict fold {fold} ({time.time() - t0:.0f} s)")
    if not all((REF / f"baseline__r0__f{k}.npz").exists() for k in range(5)):
        folds = pd.read_csv(s6.B / "folds.csv", dtype={"family": str})
        gb = {k: list(g.family) for k, g in folds[folds.repeat == 0].groupby("fold")}
        groups = {n: {"group": S["meta"].family.astype(str), "groups_by_fold": gb} for n, S in sets.items()}
        for fold in range(5):
            run_fold("family30", fold, sets, groups, args, device)
            say(f"  done reference (paper families) fold {fold} ({time.time() - t0:.0f} s)")
    (DATA / "report_step14a_train.txt").write_text("\n".join(LOG) + "\n")


def load_scores(folder, tag, name, n):
    sc = np.full(n, np.nan)
    files = sorted(folder.glob(f"{tag}__r0__f*.npz"))
    if len(files) < 5:
        return None
    for f in files:
        z = np.load(f)
        if f"{name}_rows" in z:
            sc[z[f"{name}_rows"]] = z[f"{name}_pred"]
    return sc


def primary(sets, tabs, folder, tag):
    parts = {}
    for n in sets:
        sc = load_scores(folder, tag, n, len(sets[n]["meta"]))
        if sc is None:
            return None
        parts[n] = s6.score_sites(tabs[n], sets[n]["meta"], sc)
    p = parts["stripped"]
    if "partner" in parts:
        p = pd.concat([parts["partner"], p[~p.site_id.isin(parts["partner"].site_id)]])
    p["site_id"] = p.site_id.astype(str)
    return p.set_index("site_id")


def report(args):
    sets = {n: s6.load_set(n) for n in ("stripped", "partner") if (s6.B / f"features_{n}.npz").exists()}
    tabs = {n: s6.site_table(n, sets[n]["meta"], s6.D / f"sites_{n}.csv") for n in sets}
    st = pd.read_csv(FAM_CSV, dtype=str).set_index("family").strict
    strict = primary(sets, tabs, PRED, "strict")
    ref = primary(sets, tabs, REF, "baseline")
    if ref is None:
        ref = primary(sets, tabs, PRED, "family30")
    if strict is None or ref is None:
        raise SystemExit("predictions incomplete - run 'train' first")
    common = strict.index.intersection(ref.index)
    a, b = strict.loc[common], ref.loc[common]
    grp = a.family.astype(str).map(st).fillna(a.family.astype(str)).to_numpy()
    say(f"PRIMARY sites scored in both runs: {len(common)}; strict groups {len(set(grp))} "
        f"(paper families {a.family.nunique()})")
    for lab, t in (("paper families (30 % identity)", b), ("strict groups", a)):
        lo, hi = s6.boot(grp, t.top1.to_numpy())
        say(f"  {lab:<32} Top-1 {t.top1.mean():.3f} [{lo:.3f}, {hi:.3f}]  Top-3 {t.top3.mean():.3f}  "
            f"site AUROC {t.site_auc.mean():.3f}")
    d = (a.top1 - b.top1).to_numpy()
    lo, hi = s6.boot(grp, d)
    say(f"  strict minus paper families: Top-1 {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  (bootstrap over strict groups)")
    merged = a.family.astype(str).map(st).map(st.value_counts()).fillna(1).to_numpy() > 1
    for lab, m in (("sites in merged families", merged), ("sites in unmerged families", ~merged)):
        if m.sum():
            say(f"  {lab:<28} n={int(m.sum()):>5}: Top-1 paper {b.top1[m].mean():.3f}, strict {a.top1[m].mean():.3f}, "
                f"difference {d[m].mean():+.3f}")
    say("(same seeds, architecture and inner-validation rule in both runs; only the grouping of families differs)")
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "report_step14a.txt").write_text("\n".join(LOG) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cluster")
    c.add_argument("--min-id", type=float, default=0.20)
    c.add_argument("--cov", type=float, default=0.5)
    c.add_argument("--foldseek", action="store_true")
    c.add_argument("--tm", type=float, default=0.5)
    c.add_argument("--threads", type=int, default=8)
    t = sub.add_parser("train")
    t.add_argument("--seeds", type=int, default=3)
    t.add_argument("--cpu", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    {"cluster": cluster, "train": train, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
