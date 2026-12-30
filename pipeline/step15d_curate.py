#!/usr/bin/env python
"""Step 15d: build the curation worksheet for the 105 time-split complexes.

The comment asks that each time-split ligand be confirmed as a genuine allosteric modulator against its
primary citation and ASD, and that the score guide be reported on all 105 complexes rather than the 31 at
the extremes. The confirmation is a judgement against the literature and cannot be automated. What can be
automated is everything around it: assembling each record, and ordering the work so the entries most likely
to be wrong are checked first.

This writes one row per complex with what a curator needs in front of them - the ligand code and name, the
other ligands in the same structure, the title and a DOI link, AlloPlex's rank - plus empty columns for the
verdict. It adds two automatic signals:

  flag           the ligand code appears in step15b's crystallisation-additive, metal or cofactor lists.
                 A glycerol or a sulfate recorded as the allosteric modulator is a pipeline error, not a
                 borderline call, and those rows should be read first.
  in_asd         the same ligand code is annotated as an allosteric modulator somewhere in
                 allosteric_master.csv. Not proof for this entry - the same compound can be allosteric in
                 one protein and orthosteric in another - but a code that appears nowhere in ASD deserves
                 more scrutiny than one that appears often.

priority sorts on those two: `check-first` for a flagged code, then `unknown-code` for one absent from ASD,
then `routine`. Within each group the rows are ordered by AlloPlex's rank, so a complex the model ranked
first gets looked at before one it ranked twentieth - a false positive in the top rank does more damage to
the score guide than one at the bottom.

Fill in the four verdict columns and keep the file; the scoring half of 15d reads it back.

  verdict          yes | no | unclear
  evidence         citation | asd | both | none
  contacts_catalytic   yes | no | unknown
  notes            free text

Run from ~/allosite:   python scripts/step15d_curate.py sheet
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6x_train_models as s6  # noqa: E402
import step15b_orthosteric as s15b  # noqa: E402

BASE = s6.BASE
NEWSET = BASE / "processed" / "newset"
DATA = BASE / "figures" / "data"
SHEET = DATA / "curation_step15d.csv"

LOG = []


def say(msg=""):
    print(msg)
    LOG.append(msg)


SMALL = 8          # below this, not a modulator of anything
BORDERLINE = 15    # below this, a small metabolite or a large buffer; the citation decides


def _count_cif(path, code):
    """heavy atoms of `code` per copy, from an mmCIF _atom_site loop"""
    cols, rows, in_loop, header = {}, [], False, True
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return {}
    for line in lines:
        t = line.strip()
        if t.startswith("_atom_site."):
            if not in_loop:
                in_loop, header, cols = True, True, {}
            cols[t.split(".", 1)[1]] = len(cols)
            continue
        if in_loop and header:
            if not t or t.startswith("#") or t.startswith("_") or t.startswith("loop_"):
                if t.startswith("_") or t.startswith("loop_"):
                    in_loop = False
                continue
            header = False
        if in_loop and not header:
            if not t or t.startswith("#") or t.startswith("loop_") or t.startswith("_"):
                break
            rows.append(t.split())
    need = ("label_comp_id",)
    if not rows or any(c not in cols for c in need):
        return {}
    ci = cols["label_comp_id"]
    ch = cols.get("auth_asym_id", cols.get("label_asym_id"))
    sq = cols.get("auth_seq_id", cols.get("label_seq_id"))
    ty = cols.get("type_symbol")
    per = {}
    for r in rows:
        if len(r) <= ci or r[ci].strip().strip('"\'').upper() != code:
            continue
        if ty is not None and len(r) > ty and r[ty].strip().upper() == "H":
            continue
        key = (r[ch] if ch is not None and len(r) > ch else "?",
               r[sq] if sq is not None and len(r) > sq else "?")
        per[key] = per.get(key, 0) + 1
    return per


def _count_pdb(path, code):
    per = {}
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return per
    for line in lines:
        if not line.startswith("HETATM"):
            continue
        if line[17:20].strip().upper() != code[:3]:
            continue
        if line[76:78].strip().upper() == "H" or line[12:16].strip().startswith("H"):
            continue
        key = (line[21].strip(), line[22:27].strip())
        per[key] = per.get(key, 0) + 1
    return per


def modulator_atoms(pdb, code):
    """(max heavy atoms in one copy, copies, which file it came from) for this ligand"""
    code = str(code).strip().upper()
    if not code:
        return 0, 0, ""
    folder = NEWSET / "structures" / str(pdb)
    cifs = sorted(folder.glob("*.cif")) + sorted(folder.glob("*.mmcif"))
    for c in (BASE / "data" / "structures" / "cif" / f"{str(pdb).lower()}.cif",
              BASE / "data" / "structures" / "cif" / f"{str(pdb).upper()}.cif"):
        if c.exists():
            cifs.append(c)
    for f in cifs:
        per = _count_cif(f, code)
        if per:
            return max(per.values()), len(per), "cif"
    for name in ("holo.pdb", "stripped.pdb"):
        f = folder / name
        if not f.exists():
            continue
        per = _count_pdb(f, code)
        if per:
            # a code of 4+ characters cannot be matched exactly in PDB format, only by its first three
            return max(per.values()), len(per), ("pdb-truncated" if len(code) > 3 else "pdb")
    return 0, 0, "none"


def classify(code):
    c = str(code).strip().upper()
    if not c:
        return ""
    if c in s15b.ADDITIVE:
        return "additive"
    if c in s15b.METAL:
        return "metal"
    if c in s15b.COFACTOR:
        return "cofactor"
    return ""


def asd_codes():
    """ligand codes annotated as allosteric modulators anywhere in the master table"""
    path = BASE / "processed" / "master" / "allosteric_master.csv"
    if not path.exists():
        say(f"  note: {path} not found, so the in_asd column will be blank")
        return None
    M = pd.read_csv(path, low_memory=False, keep_default_na=False)
    codes = set()
    for col in ("modulator", "modulator_alias", "ligand", "het_code"):
        if col in M.columns:
            for cell in M[col].astype(str):
                for part in cell.replace(";", ",").replace("|", ",").split(","):
                    p = part.strip().upper()
                    if p and p not in ("", "NAN", "NONE"):
                        codes.add(p)
    say(f"  allosteric_master.csv: {len(codes)} distinct modulator codes over {len(M)} rows")
    return codes


def sheet(args):
    res = NEWSET / "results.csv"
    bui = NEWSET / "built.csv"
    if not res.exists():
        raise SystemExit(f"{res} not found")
    R = pd.read_csv(res, low_memory=False, keep_default_na=False)
    say(f"results.csv: {len(R)} complexes")

    B = None
    if bui.exists():
        B = pd.read_csv(bui, low_memory=False, keep_default_na=False)
        B = B.drop_duplicates("pdb_id").set_index(B.drop_duplicates("pdb_id").pdb_id.astype(str))
        say(f"built.csv: {len(B)} built candidates, columns used: "
            f"{[c for c in ('modulator_name', 'ligands', 'citation', 'resolution', 'method') if c in B.columns]}")
    else:
        say(f"  note: {bui} not found, so modulator_name and the other-ligand list will be blank")

    codes = asd_codes()

    rows = []
    for r in R.itertuples():
        pdb = str(getattr(r, "pdb_id", "")).strip()
        mod = str(getattr(r, "modulator", "")).strip().upper()
        b = B.loc[pdb] if (B is not None and pdb in B.index) else None

        ligands = ""
        if b is not None and "ligands" in getattr(b, "index", []):
            others = [x.strip().upper() for x in str(b["ligands"]).replace(";", ",").split(",")]
            ligands = ", ".join(sorted({x for x in others if x and x != mod}))

        flag = classify(mod)
        in_asd = "" if codes is None else ("yes" if mod in codes else "no")
        n_heavy, n_copies, atom_source = modulator_atoms(pdb, mod)
        # Size drives the order. ASD membership is kept as a column but not as a tier: on a time-split set
        # almost every code is new, so it separates nothing. A metal keeps its own tier whatever its size,
        # because one zinc atom may still be a genuine allosteric metal.
        if flag == "metal":
            prio = "metal"
        elif flag == "additive" or (n_heavy and n_heavy < SMALL):
            prio = "likely-error"
        elif n_heavy == 0:
            prio = "no-ligand-found"
        elif n_heavy < BORDERLINE:
            prio = "small-ligand"
        elif flag == "cofactor":
            prio = "metabolite"
        else:
            prio = "routine"

        rows.append({
            "priority": prio,
            "flag": flag,
            "in_asd": in_asd,
            "pdb_id": pdb,
            "modulator": mod,
            "modulator_name": (str(b["modulator_name"]) if b is not None
                               and "modulator_name" in getattr(b, "index", []) else ""),
            "other_ligands": ligands,
            "n_heavy": n_heavy,
            "n_copies": n_copies,
            "atom_source": atom_source,
            "rank_alloplex": getattr(r, "rank_alloplex", ""),
            "n_pockets": getattr(r, "n_pockets", ""),
            "release": getattr(r, "release", ""),
            "identity_to_training": getattr(r, "identity_to_training", ""),
            "family_status": getattr(r, "family_status", ""),
            "title": str(getattr(r, "title", "")),
            "doi_link": (f"https://doi.org/{str(getattr(r, 'doi', '')).strip()}"
                         if str(getattr(r, "doi", "")).strip() else ""),
            "verdict": "",
            "evidence": "",
            "contacts_catalytic": "",
            "notes": "",
        })

    T = pd.DataFrame(rows)
    order = {"likely-error": 0, "no-ligand-found": 1, "small-ligand": 2,
             "metal": 3, "metabolite": 4, "routine": 5}
    T["_o"] = T.priority.map(order)
    T["_r"] = pd.to_numeric(T.rank_alloplex, errors="coerce").fillna(10 ** 6)
    T = T.sort_values(["_o", "_r", "pdb_id"]).drop(columns=["_o", "_r"]).reset_index(drop=True)

    DATA.mkdir(parents=True, exist_ok=True)
    T.to_csv(SHEET, index=False)

    say("")
    say("WORKSHEET BY PRIORITY")
    for p in ("likely-error", "no-ligand-found", "small-ligand", "metal", "metabolite", "routine"):
        sub = T[T.priority == p]
        if not len(sub):
            continue
        say(f"  {p:<13} {len(sub):>4} complexes")
        if p in ("likely-error", "no-ligand-found", "small-ligand"):
            for q in sub.itertuples():
                say(f"      {q.pdb_id}  {q.modulator:<5} {q.n_heavy:>3} atoms x{q.n_copies:<2} "
                    f"{q.flag:<9} rank {q.rank_alloplex}  {q.title[:44]}")
    say("")
    say(f"wrote {SHEET}")
    say("Fill in verdict, evidence, contacts_catalytic and notes, then keep the file in place.")
    nz = T[T.n_heavy > 0]
    say(f"  heavy atoms in the recorded modulator: median {T.n_heavy.median():.0f} over all, "
        f"{nz.n_heavy.median():.0f} over the {len(nz)} that resolved, "
        f"range {int(nz.n_heavy.min()) if len(nz) else 0} to {int(T.n_heavy.max())}")
    say(f"  counted from: " + ", ".join(f"{k} {v}" for k, v in
                                        sorted(T.atom_source.value_counts().to_dict().items())))
    long_pdb = T[(T.atom_source == "pdb-truncated")]
    if len(long_pdb):
        say(f"  {len(long_pdb)} modulators have codes of 4+ characters that resolved only from a PDB file,")
        say("  matched on their first three characters. Treat those atom counts as unverified.")
    n5 = int((T.modulator.str.len() > 3).sum())
    if n5:
        say(f"  {n5} of {len(T)} modulators carry a chemical component ID longer than three characters, "
            f"which PDB format cannot represent at all; these need the mmCIF.")
    if (T.priority == "likely-error").any():
        say("")
        say(f"likely-error rows are a crystallisation additive, or fewer than {SMALL} heavy atoms. A sulfate")
        say("is 5 atoms and glycerol 6; nothing that small is worth reporting as an allosteric modulator.")
        say("These are pipeline errors upstream of this analysis. Any sitting at a good AlloPlex rank is")
        say("inflating the score guide and should be traced before the curation goes further.")
    if (T.priority == "no-ligand-found").any():
        say("")
        say("no-ligand-found rows name a modulator code that does not appear as a HETATM in the complex's")
        say("own holo.pdb. Either the code is wrong or the structure on disk is not the one it describes.")
        say("Resolve these before curating them: there is nothing to curate until the ligand is located.")
    if (T.priority == "small-ligand").any():
        say("")
        say(f"small-ligand rows have {SMALL} to {BORDERLINE - 1} heavy atoms. Citrate is 13 and is a real")
        say("allosteric modulator; so are several buffers of the same size that are not. The citation")
        say("decides, and this is the tier where it decides most often.")
    say("")
    say("The in_asd column is kept as a weak counter-signal only. On a time-split set almost every code")
    say("postdates the ASD release behind the master table, so it separates nothing and no longer drives")
    say("the order.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sheet")
    a = ap.parse_args()
    {"sheet": sheet}[a.cmd](a)


if __name__ == "__main__":
    main()
