#!/usr/bin/env python
"""
STEP 15C: EXPORT THE TIME-SPLIT AND ALPHAFOLD SETS FOR THE OTHER TOOLS
======================================================================
The competing methods were not run on the independent sets. The 105 time-split
complexes are the cleanest prospective-style test in the paper, yet only
AlloPlex was run on them. Correcting this needs no new science, only the same export step 7x did
for the main benchmark, pointed at the two extra sets.

This writes one single-chain PDB per (set, structure, chain) plus a manifest, in exactly step 7x's format
and key convention, so the runners on the other server need no changes:

    newset__<PDB>__<chain>     the 105 complexes released from 2024 onward (processed/newset/structures)
    af__<PDB>__<chain>         the AlphaFold 3 models (processed/alphafold_ext/models)

The chain is the one holding most of the site's residues, which is what step 7x used for the main set;
keeping the rule identical is the point, since the comparison has to be like for like.

For the AlphaFold models the chain has to be translated: the models were built from a chain order recorded
in processed/alphafold_ext/inputs/mapping.json, so stripped chain order[i] is model chain chr(65+i).

RUN (from ~/allosite):
    python scripts/step15c_export_tools.py check     # what is on disk; run this first and send me the output
    python scripts/step15c_export_tools.py export
Then copy processed/dataset_v2/tools/tools_input_step15c.tar.gz to the tools server, run DeepAllo, APOP,
PASSer and P2Rank exactly as before, and bring back one JSON per tool in the same format.
"""
import argparse
import json
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step7x_export_for_tools as s7x  # noqa: E402

BASE = s7x.BASE
D = BASE / "processed" / "dataset_v2"
OUT = D / "tools"
NEW = BASE / "processed" / "newset"
EXT = BASE / "processed" / "alphafold_ext"
RES_COLS = ("residues_assembly", "residues_mapped", "site_residues", "residues")
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def residue_rows(cell):
    if not isinstance(cell, str) or not cell.strip().startswith("["):
        return []
    try:
        return [(str(r[0]), int(r[1])) for r in json.loads(cell)
                if isinstance(r, (list, tuple)) and len(r) >= 2]
    except (ValueError, TypeError, IndexError):
        return []


def best_chain(res):
    """the chain holding most of the site's residues - step 7x's rule"""
    if not res:
        return None
    return Counter(c for c, _n in res).most_common(1)[0][0]


def find_table(paths, need_site=True):
    """first csv that has a site residue column; returns (frame, residue column, path)"""
    for p in paths:
        if not p.exists():
            continue
        T = pd.read_csv(p, low_memory=False, keep_default_na=False)
        rc = next((c for c in RES_COLS if c in T.columns), None)
        if rc is None and need_site:
            continue
        return T, rc, p
    return None, None, None


def newset_jobs():
    """(pdb, chain) -> [site_id] for the time-split complexes"""
    T, rc, p = find_table([NEW / "sites_mapped.csv", NEW / "results.csv", NEW / "sites.csv",
                           NEW / "built.csv"])
    if T is None:
        return None, "no table with a site residue column under processed/newset"
    if "status" in T.columns:
        T = T[T.status.astype(str).isin(("ok", "True", "true"))]
    final, note = None, ""
    rp = NEW / "results.csv"
    if rp.exists():
        R = pd.read_csv(rp, low_memory=False)
        if "pdb_id" in R.columns:
            final = set(R.pdb_id.astype(str).str.strip())
            before = T.pdb_id.astype(str).str.strip().nunique()
            T = T[T.pdb_id.astype(str).str.strip().isin(final)]
            note = (f", restricted to the {len(final)} complexes in results.csv "
                    f"(from {before} built candidates)")
    jobs = defaultdict(list)
    for r in T.itertuples():
        pdb = str(getattr(r, "pdb_id", "")).strip()
        sid = str(getattr(r, "site_id", pdb))
        ch = best_chain(residue_rows(getattr(r, rc)))
        if pdb and ch:
            jobs[(pdb, ch)].append(sid)
    return jobs, f"{len(jobs)} chains from {p.name} (residue column '{rc}'){note}"


def af_jobs():
    """(pdb, model chain) -> [site_id] for the AlphaFold models, via the recorded chain order"""
    mp = EXT / "inputs" / "mapping.json"
    if not mp.exists():
        return None, f"{mp} not found"
    try:
        mapping = json.load(open(mp))
    except ValueError:
        return None, f"{mp} is not valid JSON"
    T, rc, p = find_table([BASE / "processed" / "structures" / "sites_mapped.csv",
                           D / "sites_stripped.csv"])
    if T is None:
        return None, "no site residue table for the benchmark structures"
    if "status" in T.columns:
        T = T[T.status.astype(str) == "ok"]
    jobs, missing = defaultdict(list), 0
    for r in T.itertuples():
        pdb = str(getattr(r, "pdb_id", "")).strip()
        if pdb not in mapping:
            continue
        order = mapping[pdb].get("chains") or []
        ch = best_chain(residue_rows(getattr(r, rc)))
        if ch is None:
            continue
        base = ch.split("-")[0]
        if base not in order:
            missing += 1
            continue
        jobs[(pdb, chr(65 + order.index(base)))].append(str(getattr(r, "site_id", pdb)))
    return jobs, f"{len(jobs)} chains over {len({p for p, _c in jobs})} complexes " \
                 f"({missing} sites whose chain is absent from the recorded order)"


def af_structure(pdb):
    """the model file for a complex, whatever the unpacked folders are called"""
    md = EXT / "models"
    if not md.exists():
        return None
    for pat in (f"fold_{pdb.lower()}*", f"fold_{pdb}*", f"{pdb.lower()}*", f"{pdb}*"):
        for d in sorted(md.glob(pat)):
            if d.is_dir():
                for g in ("*model_0.cif", "*model_0.pdb", "*model.cif", "*.cif", "*.pdb"):
                    hit = sorted(d.glob(g))
                    if hit:
                        return hit[0]
    for g in (f"{pdb.lower()}*.cif", f"{pdb}*.cif", f"{pdb.lower()}*.pdb"):
        hit = sorted(md.glob(g))
        if hit:
            return hit[0]
    return None


def write_chain_any(src, chain, dst):
    """single-chain PDB from either a .pdb (step 7x) or an mmCIF model (AlphaFold)"""
    src = Path(src)
    if src.suffix.lower() not in (".cif", ".mmcif"):
        return s7x.write_chain(src, chain, dst)
    cols, rows, inloop, header = {}, [], False, True
    for line in src.open(errors="ignore"):
        t = line.strip()
        if t.startswith("_atom_site."):
            inloop, header = True, True
            cols[t.split(".", 1)[1]] = len(cols)
            continue
        if inloop and header:
            if not t or t.startswith(("#", "loop_", "_")):
                if t.startswith(("#", "loop_")) and rows:
                    break
                continue
            header = False
        if inloop and not header:
            if not t or t.startswith(("#", "loop_", "_", "data_")):
                break
            rows.append(t.split())
    if not cols or not rows:
        return 0

    def col(rec, *names, default=""):
        for n in names:
            i = cols.get(n)
            if i is not None and i < len(rec):
                return rec[i]
        return default

    n, serial = 0, 0
    with open(dst, "w") as out:
        out.write("CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1\n")
        seen = set()
        for rec in rows:
            if col(rec, "group_PDB", default="ATOM") not in ("ATOM", "HETATM"):
                continue
            if col(rec, "pdbx_PDB_model_num", default="1") not in ("1", ".", ""):
                continue
            ch = col(rec, "auth_asym_id", "label_asym_id")
            if ch != chain:
                continue
            num = col(rec, "auth_seq_id", "label_seq_id")
            if not num.lstrip("-").isdigit():
                continue
            name = col(rec, "label_atom_id", "auth_atom_id").strip('"')
            resn = col(rec, "label_comp_id", "auth_comp_id")
            try:
                x, y, z = (float(col(rec, c)) for c in ("Cartn_x", "Cartn_y", "Cartn_z"))
            except ValueError:
                continue
            serial += 1
            an = f" {name:<3}" if len(name) < 4 else name[:4]
            out.write(f"ATOM  {serial:5d} {an}{'':1}{resn:>3} {chain[:1]}{int(num):4d}{'':1}   "
                      f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00\n")
            seen.add(int(num))
            n = len(seen)
        out.write("END\n")
    return n


# ----------------------------------------------------------------------------------------------- check
def check(args):
    say("WHAT IS ON DISK")
    for name, path in (("time-split structures", NEW / "structures"),
                       ("AlphaFold models", EXT / "models"),
                       ("AlphaFold inputs", EXT / "inputs")):
        n = len([p for p in path.iterdir() if p.is_dir()]) if path.exists() else 0
        say(f"  {name:<24} {path}  {'-> ' + str(n) + ' folders' if path.exists() else 'MISSING'}")
    for p in (NEW / "results.csv", NEW / "sites_mapped.csv", NEW / "built.csv", EXT / "results.csv"):
        if p.exists():
            T = pd.read_csv(p, nrows=3, low_memory=False)
            say(f"  {p.relative_to(BASE)}: {len(pd.read_csv(p, low_memory=False))} rows; "
                f"columns {list(T.columns)[:12]}")
    say("")
    say("EXISTING TOOL RESULTS")
    rd = OUT / "results"
    say(f"  {rd}: {sorted(p.name for p in rd.glob('*.json')) if rd.exists() else 'MISSING'}")
    if (OUT / "manifest.csv").exists():
        m = pd.read_csv(OUT / "manifest.csv")
        say(f"  manifest.csv: {len(m)} keys, sets {dict(m['set'].value_counts())}")
    say("")
    say("WHAT WOULD BE EXPORTED")
    for label, fn in (("newset", newset_jobs), ("af", af_jobs)):
        jobs, note = fn()
        say(f"  {label}: {note}")
        if jobs:
            ex = sorted(jobs)[:3]
            for pdb, ch in ex:
                src = (NEW / "structures" / pdb / "stripped.pdb") if label == "newset" else af_structure(pdb)
                ok = "found" if src and Path(src).exists() else "NOT FOUND"
                say(f"    {label}__{pdb}__{ch}  <- {src}  [{ok}]")
    DATA = BASE / "figures" / "data"
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "report_step15c_check.txt").write_text("\n".join(LOG) + "\n")


# ----------------------------------------------------------------------------------------------- export
def export(args):
    (OUT / "pdb").mkdir(parents=True, exist_ok=True)
    rows, skipped = [], Counter()
    for label, fn in (("newset", newset_jobs), ("af", af_jobs)):
        if label not in args.sets.split(","):
            continue
        jobs, note = fn()
        if not jobs:
            say(f"{label}: skipped - {note}")
            continue
        say(f"{label}: {note}")
        for (pdb, ch), sids in sorted(jobs.items()):
            src = (NEW / "structures" / pdb / "stripped.pdb") if label == "newset" else af_structure(pdb)
            if src is None or not Path(src).exists():
                skipped[f"{label}: no structure file"] += 1
                continue
            key = f"{label}__{pdb}__{ch}"
            dst = OUT / "pdb" / f"{key}.pdb"
            try:
                n = write_chain_any(src, ch, dst)
            except Exception as e:                                    # noqa: BLE001
                skipped[f"{label}: {type(e).__name__}"] += 1
                continue
            if not n:
                skipped[f"{label}: chain {ch} empty in the structure"] += 1
                continue
            rows.append({"key": key, "set": label, "pdb_id": pdb, "chain": ch,
                         "file": f"pdb/{key}.pdb", "n_residues": n, "sites": ",".join(sorted(sids))})
    if not rows:
        raise SystemExit("nothing exported - run 'check' and send me its output")
    man = pd.DataFrame(rows)
    mpath = OUT / "manifest_step15c.csv"
    man.to_csv(mpath, index=False)
    readme = OUT / "README_tools_step15c.txt"
    readme.write_text(
        "Single-chain structures for the independent test sets, same format and key convention as the\n"
        "main benchmark export (step 7x). Run each tool on every .pdb here and return one JSON per tool:\n"
        '  {"<key>": {"status": "ok", "pockets": [{"score": 0.81, "residues": ["45", ...]}, ...]}, ...}\n'
        "key = manifest_step15c.csv 'key' column = file name without .pdb. Keep ALL pockets the tool\n"
        "ranks, in its own order, with its own scores.\n"
        "  newset__* = complexes released from 2024 onward\n"
        "  af__*     = AlphaFold 3 models of benchmark complexes (model chains are A, B, ... in the\n"
        "              order recorded in processed/alphafold_ext/inputs/mapping.json)\n")
    tar = OUT / "tools_input_step15c.tar.gz"
    with tarfile.open(tar, "w:gz") as t:
        t.add(mpath, arcname="tools_input_step15c/manifest_step15c.csv")
        t.add(readme, arcname="tools_input_step15c/README_tools_step15c.txt")
        for r in rows:
            t.add(OUT / r["file"], arcname=f"tools_input_step15c/{r['file']}")
    say(f"exported {len(rows)} chains: " + ", ".join(f"{k} {v}" for k, v in man['set'].value_counts().items()))
    if skipped:
        say("skipped: " + "; ".join(f"{v} {k}" for k, v in skipped.items()))
    say(f"wrote {tar}")
    say("Copy it to the tools server, run the four tools as before, and bring back the JSONs into "
        f"{OUT / 'results'} named so they do not overwrite the main-benchmark ones "
        "(deepallo_step15c.json and so on).")
    DATA = BASE / "figures" / "data"
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "report_step15c_export.txt").write_text("\n".join(LOG) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    e = sub.add_parser("export")
    e.add_argument("--sets", default="newset,af", help="which of newset,af to export")
    a = ap.parse_args()
    {"check": check, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
