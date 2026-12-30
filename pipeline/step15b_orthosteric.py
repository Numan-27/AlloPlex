#!/usr/bin/env python
"""
STEP 15B: DOES ALLOPLEX FIND ALLOSTERIC SITES, OR MERELY LIGANDABLE ONES?
=========================================================================
A question the paper never measured:
how often is the top-ranked pocket an orthosteric, catalytic or cofactor site rather than the allosteric one?
In the 5OLK case study the second and third pockets are Mn2+ cofactor sites, which is what prompted the question.

This needs no downloads. Every structure folder already holds holo.pdb, with the ligands still in it and in the
same numbering as the pockets, and modulators.json, naming the annotated allosteric modulator. So:

  COMPETING SITE   the contact residues (within --cut A) of any ligand in holo.pdb that is NOT the annotated
                   modulator and is not a crystallisation additive or a bulk ion. Each is classified as
                   cofactor (NAD, FAD, ATP, SAM, HEM, PLP, CoA ...), metal (Zn, Mn, Mg, Fe, Ca ...) or
                   other-ligand (anything else large enough to be a substrate, analogue or second drug).

Two numbers come out of it:

  ATTRIBUTION      what each method's top-ranked pocket actually is: the allosteric site, a competing site of
                   one of those classes, or no annotated site at all.
  DISCRIMINATION   on the structures that contain both an annotated allosteric site and a competing site, how
                   often the allosteric site's pocket is ranked above the competing site's pocket. Chance is
                   0.5. This is the direct answer to "does it discriminate, or just rank ligandable pockets".

RUN (from ~/allosite, env allosite; needs step15a's labels first):
    python scripts/step15b_orthosteric.py check                 # what the ligand files look like; run first
    python scripts/step15b_orthosteric.py ligands --workers 8   # contact residues, ~20-40 min
    python scripts/step15b_orthosteric.py report --tools
Outputs: processed/dataset_v2/bench/competing_sites_step15b.csv
         figures/data/report_step15b.txt, attribution_step15b.csv
"""
import argparse
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6x_train_models as s6  # noqa: E402
import step15a_as_delivered as s15a  # noqa: E402

BASE, B, D = s6.BASE, s6.B, s6.D
ROOTS = {"stripped": BASE / "processed" / "structures",
         "holo": BASE / "processed" / "structures",
         "partner": BASE / "processed" / "structures_partner"}
COMP = B / "competing_sites_step15b.csv"
DATA = BASE / "figures" / "data"
CUT = 4.5

# bulk solvent, cryoprotectants, buffers and counter-ions: never a site of interest
ADDITIVE = {
    "HOH", "DOD", "GOL", "EDO", "PEG", "PG4", "PGE", "P6G", "1PE", "2PE", "MPD", "DMS", "DMF", "ACT", "ACY",
    "FMT", "EOH", "IPA", "MOH", "TRS", "EPE", "MES", "HEPES", "BTB", "CIT", "FLC", "TLA", "MLA", "MLI", "SCN",
    "AZI", "CYN", "NO3", "SO4", "SO3", "PO4", "2PO", "BO3", "CO3", "ACE", "IMD", "BME", "DTT", "DTU", "TCE",
    "PGO", "BU3", "SIN", "OXL", "NH4", "URE", "GAI", "TAM", "BEN", "XYP", "UNX", "UNL",
    "NA", "K", "LI", "RB", "CS", "CL", "BR", "IOD", "F", "SR", "BA", "AU", "AG", "HG", "PB", "TL", "XE", "KR",
}
METAL = {"ZN", "MN", "MG", "CA", "FE", "FE2", "FES", "SF4", "F3S", "CU", "CU1", "CO", "3CO", "NI", "MO", "MOO",
         "W", "V", "VO4", "CD", "4MO", "6MO"}
COFACTOR = {
    "NAD", "NAI", "NAP", "NDP", "NAX", "FAD", "FDA", "FMN", "FNR", "ATP", "ADP", "AMP", "ANP", "ACP", "AGS",
    "APC", "ADX", "GTP", "GDP", "GNP", "GSP", "GTG", "CTP", "CDP", "UTP", "UDP", "UMP", "TTP", "DTP",
    "SAM", "SAH", "COA", "ACO", "CMX", "COO", "PLP", "PMP", "TPP", "TDP", "THD", "BTN", "BTI", "B12", "COB",
    "HEM", "HEC", "HEB", "HAS", "SRM", "MGD", "H4B", "THF", "FOL", "MTX", "GSH", "GDS", "ASC", "PQQ", "TOP",
    "5GP", "3GP", "IMP", "XMP", "FBP", "F6P", "G6P", "G1P", "R5P", "PEP", "2PG", "3PG", "13P",
}
LOG = []
MOD_BY_PDB = {}                              # pdb_id -> {ligand codes annotated as the modulator}


def modulator_aliases():
    """ligand codes annotated as allosteric modulators, per structure, from the master table"""
    path = BASE / "processed" / "master" / "allosteric_master.csv"
    if not path.exists():
        return {}
    M = pd.read_csv(path, low_memory=False, keep_default_na=False,
                    dtype={"modulator_alias": str, "pdb_id": str})
    col = next((c for c in ("modulator_alias", "modulator", "ligand_id", "modulator_id") if c in M.columns), None)
    if col is None:
        return {}
    out = {}
    for pdb, g in M.groupby(M.pdb_id.astype(str)):
        names = {str(v).strip().upper()[:3] for v in g[col] if str(v).strip() and str(v).strip().lower() != "nan"}
        if names:
            out[pdb] = names
    return out


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def ligand_class(resname):
    r = resname.strip().upper()
    if r in ADDITIVE:
        return None
    if r in METAL:
        return "metal"
    if r in COFACTOR:
        return "cofactor"
    return "other-ligand"


def parse_holo(path):
    """protein residues and hetero groups of a holo assembly, with coordinates"""
    prot_xyz, prot_key, het = [], [], defaultdict(list)
    for line in open(path, errors="ignore"):
        rec = line[:6]
        if rec not in ("ATOM  ", "HETATM"):
            continue
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        resname, chain, num, icode = line[17:20], line[21], line[22:26].strip(), line[26]
        if not num.lstrip("-").isdigit():
            continue
        if rec == "ATOM  ":
            prot_xyz.append(xyz)
            prot_key.append((chain, int(num)))
        else:
            if resname.strip().upper() in ("HOH", "DOD"):
                continue
            het[(resname.strip().upper(), chain, int(num), icode)].append(xyz)
    return np.asarray(prot_xyz, float), prot_key, het


def modulator_keys(path):
    """whatever shape modulators.json has, pull out (resname, chain, resnum) where available"""
    if not path.exists():
        return set(), set()
    try:
        rec = json.load(open(path))
    except (ValueError, OSError):
        return set(), set()
    items = rec if isinstance(rec, list) else rec.get("modulators", rec.get("ligands", [rec]))
    if isinstance(items, dict):
        items = [dict(v, **{"key": k}) if isinstance(v, dict) else {"resname": k} for k, v in items.items()]
    keys, names = set(), set()
    for it in items if isinstance(items, list) else []:
        if isinstance(it, str):
            names.add(it.strip().upper()[:3])
            continue
        if not isinstance(it, dict):
            continue
        name = str(it.get("resname", it.get("name", it.get("comp_id", it.get("ligand", ""))))).strip().upper()
        ch = it.get("chain", it.get("auth_chain", it.get("asym_id")))
        num = it.get("resnum", it.get("seq_id", it.get("auth_seq_id", it.get("resi"))))
        if name:
            names.add(name[:3])
        try:
            if name and ch is not None and num is not None:
                keys.add((name[:3], str(ch), int(num)))
        except (ValueError, TypeError):
            pass
    return keys, names


def one(job):
    set_name, pdb = job
    d = ROOTS[set_name] / pdb
    holo = d / "holo.pdb"
    if not holo.exists():
        holo = d / "stripped.pdb"           # partner entries are modulator-free; ligands may only be here
        if not holo.exists():
            return set_name, pdb, [], "no_structure"
    try:
        xyz, keys, het = parse_holo(holo)
    except OSError:
        return set_name, pdb, [], "unreadable"
    if len(xyz) == 0:
        return set_name, pdb, [], "no_protein_atoms"
    mod_keys, mod_names = modulator_keys(d / "modulators.json")
    mod_names |= MOD_BY_PDB.get(pdb, set())
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(xyz)
        near = lambda L: {keys[i] for i in set().union(*tree.query_ball_point(L, CUT))} if len(L) else set()
    except ImportError:
        def near(L):
            out = set()
            for p in L:
                dd = np.linalg.norm(xyz - np.asarray(p), axis=1)
                out |= {keys[i] for i in np.where(dd <= CUT)[0]}
            return out
    rows = []
    for (name, ch, num, _ic), coords in het.items():
        if (name, ch, num) in mod_keys or (not mod_keys and name in mod_names):
            continue                        # the annotated allosteric modulator itself
        cls = ligand_class(name)
        if cls is None:
            continue
        res = near(np.asarray(coords, float))
        if len(res) < 3:
            continue
        rows.append({"set": set_name, "pdb_id": pdb, "ligand": name, "chain": ch, "resnum": num,
                     "ligand_class": cls, "n_contact": len(res),
                     "residues": json.dumps(sorted([c, n] for c, n in res))})
    return set_name, pdb, rows, "ok"


# ----------------------------------------------------------------------------------------------- check
def check(args):
    say("STRUCTURE FOLDERS AND LIGAND FILES")
    for set_name, root in (("stripped", ROOTS["stripped"]), ("partner", ROOTS["partner"])):
        if not root.exists():
            say(f"  {set_name}: {root} does not exist")
            continue
        dirs = sorted(p for p in root.iterdir() if p.is_dir())
        say(f"  {set_name}: {len(dirs)} folders under {root.name}"
            + ("  (partner entries are modulator-free, so no modulator is expected)" if set_name == "partner" else ""))
        for d in dirs[:args.n]:
            files = sorted(p.name for p in d.iterdir() if p.is_file())
            mk, mn = modulator_keys(d / "modulators.json")
            holo = d / "holo.pdb"
            msg = ""
            if holo.exists():
                _, _, het = parse_holo(holo)
                kept = {k[0]: ligand_class(k[0]) for k in het}
                msg = (f"holo.pdb het groups {len(het)}; "
                       f"kept {sum(1 for v in kept.values() if v)} of {len(kept)} distinct "
                       f"({', '.join(sorted(k for k, v in kept.items() if v)[:8]) or 'none'})")
            else:
                msg = "no holo.pdb"
            say(f"    {d.name}: modulator keys {sorted(mk)[:3] or 'none'} names {sorted(mn)[:3] or 'none'}; {msg}")
            if not mk and not mn and set_name != "partner":
                say(f"      WARNING: modulators.json gave nothing; files present: {', '.join(files)}")
    say("")
    mb = modulator_aliases()
    say(f"modulator codes from allosteric_master.csv: {len(mb)} structures; "
        f"e.g. " + "; ".join(f"{k} {sorted(v)}" for k, v in list(mb.items())[:4]))
    say(f"step15a labels: {'present' if s15a.LABELS.exists() else 'MISSING - run step15a labels first'}")
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "report_step15b_check.txt").write_text("\n".join(LOG) + "\n")


# ----------------------------------------------------------------------------------------------- ligands
def ligands(args):
    global MOD_BY_PDB
    MOD_BY_PDB = modulator_aliases()
    say(f"modulator codes from the master table for {len(MOD_BY_PDB)} structures")
    jobs = []
    for set_name in ("stripped", "partner"):
        f = B / f"features_{set_name}.npz"
        if not f.exists():
            continue
        meta = pd.read_csv(B / f"meta_{set_name}.csv", usecols=["pdb_id"], keep_default_na=False)
        jobs += [(set_name, p) for p in pd.unique(meta.pdb_id.astype(str))]
    say(f"scanning {len(jobs)} structures for competing ligand sites (cut-off {CUT} A)")
    rows, stat = [], defaultdict(int)
    with Pool(args.workers) as pool:
        for i, (sn, pdb, r, st) in enumerate(pool.imap_unordered(one, jobs, chunksize=8), 1):
            rows += r
            stat[st] += 1
            if i % 250 == 0:
                say(f"  {i}/{len(jobs)}")
    T = pd.DataFrame(rows)
    T.to_csv(COMP, index=False)
    unknown = [p for _s, p in jobs if p not in MOD_BY_PDB]
    if unknown:
        say(f"no modulator code for {len(unknown)} of {len(jobs)} structures "
            f"(expected for the 375 modulator-free partner entries)")
    say(f"status: {dict(stat)}")
    if len(T):
        say(f"competing sites: {len(T)} in {T.pdb_id.nunique()} structures; "
            f"by class {dict(T.ligand_class.value_counts())}")
        say("most frequent ligands: " + ", ".join(f"{k} {v}" for k, v in T.ligand.value_counts().head(12).items()))
    say(f"wrote {COMP}")
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "report_step15b_ligands.txt").write_text("\n".join(LOG) + "\n")


# ----------------------------------------------------------------------------------------------- report
def jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 0.0


def report(args):
    if not COMP.exists():
        raise SystemExit("run 'ligands' first")
    if not s15a.LABELS.exists():
        raise SystemExit("run step15a 'labels' first")
    repeats = [int(r) for r in args.repeats.split(",")]
    missing = [(rep, f) for rep in repeats for f in range(5)
               if not (s15a.PRED / f"mlp__B__r{rep}__f{f}.npz").exists()]
    if missing:
        raise SystemExit(f"step15a predictions incomplete ({len(missing)} fold files missing)")
    L = pd.read_csv(s15a.LABELS, low_memory=False, keep_default_na=False)
    T = pd.read_csv(COMP, low_memory=False, keep_default_na=False)
    sets = {n: s6.load_set(n) for n in ("stripped", "partner") if (B / f"features_{n}.npz").exists()}
    say(f"ALLOSTERIC VERSUS COMPETING LIGAND SITES (contact cut-off {CUT} A, overlap >= {args.min_j})")

    scores, lab, fams, rows_of, pres = {}, {}, {}, {}, {}
    for n, S in sets.items():
        meta = S["meta"]
        l = L[L.set == n].sort_values("row").reset_index(drop=True)
        if len(l) != len(meta):
            raise SystemExit(f"{n}: step15a labels do not match features; rerun step15a labels")
        scores[n] = s15a.collect_all(n, len(meta), repeats)
        lab[n] = l
        fams[n] = meta.family.astype(str).to_numpy()
        m = meta.pdb_id.astype(str).to_numpy()
        rows_of[n] = {pdb: np.where(m == pdb)[0] for pdb in pd.unique(m)}
        P = pd.read_csv(D / f"pockets_{n}.csv", low_memory=False, keep_default_na=False)
        pres[n] = [s15a.residue_set(c) for c in P.residues]

    held = s15a.structures(sets, rows_of)
    held = {k: v for k, v in held.items() if k[0] in sets and k[1] in rows_of[k[0]]}
    fam_of = {k: fams[k[0]][rows_of[k[0]][k[1]]][0] for k in held}
    keep = set(args.classes.split(",")) if args.classes else None
    if keep:
        before = len(T)
        T = T[T.ligand_class.isin(keep)]
        say(f"restricted to competing sites of class {sorted(keep)}: {len(T)} of {before} ligand sites")
    comp = defaultdict(list)
    for r in T.itertuples():
        comp[(r.set, str(r.pdb_id))].append((r.ligand, r.ligand_class, s15a.residue_set(r.residues)))
    say(f"structures evaluated: {len(held)}; with at least one ligand besides additives: "
        f"{sum(1 for k in held if comp.get(k))}")

    def allo_mask(key, sites):
        n, pdb = key
        l = lab[n].iloc[rows_of[n][pdb]]
        copy = l.symmetric_copy.astype(str).str.lower().isin(("true", "1", "1.0", "yes")).to_numpy()
        hit = np.array([bool(s15a.id_set(c) & sites) for c in l.sites_primary])
        return hit | copy

    dropped = defaultdict(int)

    def comp_pockets(key):
        """pocket index (within the structure) -> class of the competing site it best matches

        A ligand whose best-matching pocket is one of the structure's allosteric pockets is NOT a competing
        site: it is the annotated modulator, or something sharing its pocket. Excluding it structurally makes
        this independent of whether the ligand could be identified by name."""
        n, pdb = key
        rows = rows_of[n][pdb]
        allo = allo_cache[key]
        out = {}
        for lig, cls, res in comp.get(key, ()):
            best, bj = None, args.min_j
            for j, ri in enumerate(rows):
                v = jaccard(pres[n][ri], res)
                if v >= bj:
                    best, bj = j, v
            if best is None:
                dropped["no pocket matched"] += 1
            elif allo[best]:
                dropped["sits in an allosteric pocket"] += 1
            else:
                out.setdefault(best, cls)
        return out

    allo_cache = {k: allo_mask(k, v) for k, v in held.items()}
    comp_cache = {k: comp_pockets(k) for k in held}
    say(f"competing ligand sites: {sum(len(v) for v in comp_cache.values())} kept; "
        + ", ".join(f"{v} {k}" for k, v in sorted(dropped.items(), key=lambda x: -x[1])))
    say(f"structures with a competing site distinct from the allosteric one: "
        f"{sum(1 for v in comp_cache.values() if v)} of {len(held)}")

    wins_by = {}
    for name, getter in s15a.methods(sets, scores, args):
        att = defaultdict(int)
        wins, fams_w, keys_w = [], [], []
        for key, sites in held.items():
            n, pdb = key
            rows = rows_of[n][pdb]
            s = np.asarray(getter(n, rows), float)
            ok = np.isfinite(s)
            if not ok.any():
                att["no prediction"] += 1
                continue
            order = np.argsort(-np.where(ok, s, -np.inf))
            a, c = allo_cache[key], comp_cache[key]
            top = order[0]
            att["allosteric site" if a[top] else c.get(top, "no annotated site")] += 1
            r_allo = next((i for i, j in enumerate(order) if a[j]), None)
            r_comp = next((i for i, j in enumerate(order) if j in c), None)
            if r_allo is not None and r_comp is not None:
                wins.append(int(r_allo < r_comp))
                fams_w.append(fam_of[key])
                keys_w.append(key)
        tot = sum(att.values())
        say(f"  {name}")
        say("    top-ranked pocket: " + "; ".join(
            f"{k} {v} ({v / tot:.1%})" for k, v in sorted(att.items(), key=lambda x: -x[1])))
        if wins:
            w, fw = np.array(wins), np.array(fams_w)
            fam_rate = np.mean([w[fw == f].mean() for f in np.unique(fw)])
            lo, hi = s15a.boot_family(fw, w)
            say(f"    allosteric site ranked above the competing site: {fam_rate:.3f} [{lo:.3f}, {hi:.3f}] "
                f"family-weighted, {w.mean():.3f} over {len(w)} structures (chance 0.5)")
            wins_by[name] = dict(zip(keys_w, wins))
        else:
            say("    no structure had both an allosteric and a competing site matched to a pocket")
    if "AlloPlex" in wins_by and len(wins_by) > 1:
        base = wins_by["AlloPlex"]
        say(f"  paired differences in discrimination, AlloPlex minus each method on {len(base)} structures,"
            f" family-weighted")
        for name, w in wins_by.items():
            if name == "AlloPlex":
                continue
            common = sorted(set(base) & set(w))
            d = np.array([base[k] - w[k] for k in common], float)
            fw = np.array([fam_of[k] for k in common])
            pt = np.mean([d[fw == f].mean() for f in np.unique(fw)])
            lo, hi = s15a.boot_family(fw, d)
            say(f"    vs {name:<22} {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                + ("  *" if not (lo <= 0 <= hi) else "") + f"   n={len(common)}")
        say("    * interval excludes zero")
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "report_step15b.txt").write_text("\n".join(LOG) + "\n")
    say(f"wrote {DATA / 'report_step15b.txt'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--n", type=int, default=5)
    g = sub.add_parser("ligands")
    g.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("report")
    r.add_argument("--repeats", default="0,1,2")
    r.add_argument("--min-j", type=float, default=0.1, dest="min_j")
    r.add_argument("--classes", default="", help="comma-separated subset of cofactor,metal,other-ligand")
    r.add_argument("--tools", action="store_true")
    a = ap.parse_args()
    {"check": check, "ligands": ligands, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
