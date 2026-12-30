#!/usr/bin/env python
"""Measures how far each modulator sits from the structure's cofactor or substrate ligands.

Why this helps the curation. The question is whether each time-split ligand is a genuine allosteric modulator,
and one of the verdict columns is whether it contacts the catalytic site. Title screening cleared only 26
of 105 rows because most depositions just name a compound. But many of those structures contain a cofactor
or substrate as well, and the geometry then answers much of the question: a ligand 20 angstroms from the
bound ADP and creatine is at a distinct site; one overlapping them is not.

This is the calculation a curator would do by hand for each ambiguous entry, so it is worth doing once for
all of them. It adds four columns to the sheet:

  ref_ligand        the nearest cofactor, substrate or metal in the same structure, by ligand code
  ref_distance      closest atom-to-atom distance in angstroms between it and the modulator
  site_relation     overlapping (< 4 A) | adjacent (4-8) | distinct (> 8) | no-reference-ligand
  n_other_ligands   how many non-additive ligands the structure holds besides the modulator

What it is and is not. A distinct site is consistent with allostery and is what you would expect of a
genuine modulator; it is not proof, because a distinct pocket can still be an orthosteric site of a second
substrate, or a crystallisation artefact. An overlapping result is the stronger signal, and in the opposite
direction: a ligand sitting on top of the cofactor is almost certainly not allosteric, whatever the title
says. And no-reference-ligand means the structure holds nothing to measure against, so geometry is silent
and the paper is the only source.

Water, ions used as additives and the other common crystallisation agents are excluded as references, using
step15b's lists. Metals are kept, since a metal often marks the active site.

Run from ~/allosite:   python scripts/step15d_sites.py
Writes back to figures/data/curation_step15d.csv, preserving the verdict columns.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6x_train_models as s6  # noqa: E402
import step15b_orthosteric as s15b  # noqa: E402

BASE = s6.BASE
NEWSET = BASE / "processed" / "newset"
SHEET = BASE / "figures" / "data" / "curation_step15d.csv"

OVERLAP, ADJACENT = 4.0, 8.0
COORD, NEAR = 2.6, 5.0          # a metal's coordination shell sits inside ~2.5 A
BOND = 2.0                      # a covalent bond between two modelled residues

AA3 = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS",
       "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "SEC", "PYL", "MSE"}


def ligand_atoms(pdb):
    """ligand code -> (n, 3) coordinates, from the mmCIF if there is one, else the PDB files"""
    folder = NEWSET / "structures" / str(pdb)
    cifs = sorted(folder.glob("*.cif")) + sorted(folder.glob("*.mmcif"))
    for c in (BASE / "data" / "structures" / "cif" / f"{str(pdb).lower()}.cif",
              BASE / "data" / "structures" / "cif" / f"{str(pdb).upper()}.cif"):
        if c.exists():
            cifs.append(c)
    for f in cifs:
        got = _from_cif(f)
        if got:
            return got
    for name in ("holo.pdb", "stripped.pdb"):
        f = folder / name
        if f.exists():
            got = _from_pdb(f)
            if got:
                return got
    return {}


def _from_cif(path):
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return {}
    cols, rows, in_loop, header = {}, [], False, True
    for line in lines:
        t = line.strip()
        if t.startswith("_atom_site."):
            if not in_loop:
                in_loop, header, cols = True, True, {}
            cols[t.split(".", 1)[1]] = len(cols)
            continue
        if in_loop and header:
            if t.startswith("_") or t.startswith("loop_"):
                in_loop = False
                continue
            if not t or t.startswith("#"):
                continue
            header = False
        if in_loop and not header:
            if not t or t.startswith("#") or t.startswith("loop_") or t.startswith("_"):
                break
            rows.append(t.split())
    need = ("group_PDB", "label_comp_id", "Cartn_x", "Cartn_y", "Cartn_z")
    if not rows or any(c not in cols for c in need):
        return {}
    gi, ci = cols["group_PDB"], cols["label_comp_id"]
    xi, yi, zi = cols["Cartn_x"], cols["Cartn_y"], cols["Cartn_z"]
    ty = cols.get("type_symbol")
    out = {}
    for r in rows:
        if len(r) <= max(gi, ci, xi, yi, zi) or r[gi] != "HETATM":
            continue
        if ty is not None and len(r) > ty and r[ty].strip().upper() == "H":
            continue
        code = r[ci].strip().strip('"\'').upper()
        try:
            out.setdefault(code, []).append((float(r[xi]), float(r[yi]), float(r[zi])))
        except ValueError:
            continue
    return {k: np.asarray(v, float) for k, v in out.items()}


def _from_pdb(path):
    out = {}
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        if not line.startswith("HETATM"):
            continue
        if line[76:78].strip().upper() == "H":
            continue
        code = line[17:20].strip().upper()
        try:
            out.setdefault(code, []).append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        except ValueError:
            continue
    return {k: np.asarray(v, float) for k, v in out.items()}


def min_dist(a, b):
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return float(d.min())


def main():
    if not SHEET.exists():
        raise SystemExit(f"{SHEET} not found - run step15d_curate.py sheet first")
    T = pd.read_csv(SHEET, keep_default_na=False)

    ref_lig, ref_d, rel, n_other = [], [], [], []
    met_lig, met_d, met_rel, pep = [], [], [], []
    for r in T.itertuples():
        mod = str(r.modulator).strip().upper()
        atoms = ligand_atoms(r.pdb_id)
        mine = None
        for code, xyz in atoms.items():
            if code == mod or (len(mod) > 3 and code == mod[:3]):
                mine = xyz if mine is None else np.vstack([mine, xyz])

        others = {c: v for c, v in atoms.items()
                  if c != mod and c[:3] != mod[:3] and c not in s15b.ADDITIVE}
        metals = {c: v for c, v in others.items() if c in s15b.METAL}
        organic = {c: v for c, v in others.items() if c not in s15b.METAL}
        n_other.append(len(organic))

        if mine is None:
            for lst in (ref_lig, ref_d, met_lig, met_d):
                lst.append("")
            rel.append("modulator-not-found")
            met_rel.append("")
            pep.append("")
            continue

        # nearest metal, reported separately: a 2 A contact is coordination, not overlap
        if metals:
            bc, bd = min(((c, min_dist(mine, v)) for c, v in metals.items()), key=lambda t: t[1])
            met_lig.append(bc)
            met_d.append(round(bd, 2))
            met_rel.append("coordinated" if bd < COORD else "near" if bd <= NEAR else "far")
        else:
            met_lig.append("")
            met_d.append("")
            met_rel.append("no-metal")

        # a standard residue bonded to another standard residue is a peptide fragment, not a ligand
        if mod in AA3:
            near_aa = [c for c, v in atoms.items()
                       if c in AA3 and c != mod and min_dist(mine, v) < BOND]
            pep.append("yes" if near_aa else "")
        else:
            pep.append("")

        if not organic:
            ref_lig.append("")
            ref_d.append("")
            rel.append("no-reference-ligand")
            continue
        best_c, best_d = min(((c, min_dist(mine, v)) for c, v in organic.items()), key=lambda t: t[1])
        ref_lig.append(best_c)
        ref_d.append(round(best_d, 2))
        rel.append("overlapping" if best_d < OVERLAP else
                   "adjacent" if best_d <= ADJACENT else "distinct")

    T["ref_ligand"] = ref_lig
    T["ref_distance"] = ref_d
    T["site_relation"] = rel
    T["metal_ligand"] = met_lig
    T["metal_distance"] = met_d
    T["metal_relation"] = met_rel
    T["likely_peptide"] = pep
    T["n_other_ligands"] = n_other

    added = ["ref_ligand", "ref_distance", "site_relation", "metal_ligand", "metal_distance",
             "metal_relation", "likely_peptide", "n_other_ligands"]
    cols = [c for c in T.columns if c not in added]
    i = cols.index("verdict") if "verdict" in cols else len(cols)
    T = T[cols[:i] + added + cols[i:]]
    T.to_csv(SHEET, index=False)

    print(f"{len(T)} rows measured\n")
    for k, v in T.site_relation.value_counts().items():
        print(f"  {k:<22} {v:>4}")

    print()
    for k, v in T.metal_relation.value_counts().items():
        print(f"  metal {k:<16} {v:>4}")

    pepr = T[T.likely_peptide == "yes"]
    if len(pepr):
        print()
        print(f"MODULATOR IS A PEPTIDE FRAGMENT: {len(pepr)} rows. The recorded modulator is a standard")
        print("residue bonded to another, so it is part of a modelled peptide rather than a small molecule.")
        print("These are upstream assignment errors, not borderline calls.")
        for q in pepr.itertuples():
            print(f"  {q.pdb_id}  {q.modulator:<6} bonded to a residue  {str(q.title)[:50]}")

    bad = T[T.site_relation == "overlapping"]
    if len(bad):
        print()
        print(f"OVERLAPPING AN ORGANIC COFACTOR OR SUBSTRATE: {len(bad)} rows. Metals are excluded here,")
        print("so this is genuine overlap and points away from allostery whatever the title says.")
        for q in bad.itertuples():
            print(f"  {q.pdb_id}  {q.modulator:<6} {q.ref_distance:>5} A from {q.ref_ligand:<5} "
                  f"proposed {str(q.proposed):<8} {str(q.title)[:44]}")

    coord = T[T.metal_relation == "coordinated"]
    if len(coord):
        print()
        print(f"COORDINATING A METAL: {len(coord)} rows. A catalytic metal usually marks the active site, so")
        print("a ligand in its coordination shell is likely orthosteric - but a metal can also be")
        print("structural, so this is a prompt to check rather than a verdict.")
        for q in coord.itertuples():
            print(f"  {q.pdb_id}  {q.modulator:<6} {q.metal_distance:>5} A from {q.metal_ligand:<4} "
                  f"site_relation {str(q.site_relation):<20} {str(q.title)[:34]}")

    dist = T[(T.site_relation == "distinct") & (T.proposed == "unclear")]
    print()
    print(f"UNCLEAR TITLE BUT A DISTINCT SITE: {len(dist)} rows. Geometry is consistent with allostery")
    print("here, which should make these quick to confirm from the paper rather than puzzle over.")
    print()
    print(f"wrote {SHEET}")
    print("A distinct site is consistent with allostery, not proof of it: a separate pocket can still be")
    print("a second substrate's orthosteric site. Overlapping an organic cofactor is the reliable")
    print("direction. Metal coordination is reported separately because a 2 A contact with an ion is a")
    print("bond rather than an overlap, and the organic thresholds say nothing about it.")


if __name__ == "__main__":
    main()

