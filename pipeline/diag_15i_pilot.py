#!/usr/bin/env python
"""Can the pilot-tuning question be answered by restriction, or only by re-tuning?

The comment. Hyperparameters were chosen on an earlier ASD-only build. If a family in that pilot later
appears in a test fold of the final build, the reported performance is optimistic by an unknown amount.
step14a already showed that family clustering itself is sound, but it does not address tuning.

The clean answer is to re-evaluate on families that could not have been in the pilot. No record of the
pilot's family list survives and the project is not under git, but ASD_Release_202309_AS.txt does survive,
and the pilot was built from it. So the families touched by any PDB entry in that release are a superset of
the families that could have influenced tuning. Over-excluding is the right direction here: if performance
holds on what remains, the answer is conservative and sound.

Whether that remainder exists is the open question, because the benchmark is itself largely ASD-derived. If
nearly every family contains an ASD entry, restriction yields nothing and the question can only be answered by
re-tuning inside the inner folds - a week of compute - or in text, resting on the step14a null.

This prints the ASD file's shape, how its PDB entries map onto benchmark families, and how many structures
and families would survive the restriction. It computes nothing for the paper.

Run from ~/allosite:   python scripts/diag_15i_pilot.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6x_train_models as s6  # noqa: E402

BASE, B = s6.BASE, s6.B
PDB_RE = re.compile(r"\b([0-9][A-Za-z0-9]{3})\b")


def find_asd():
    names = ("ASD_Release_202309_AS.txt", "ASD_Release_202309_PP.txt")
    hits = []
    for folder in (BASE / "data", BASE / "processed" / "master", BASE):
        for n in names:
            f = folder / n
            if f.exists():
                hits.append(f)
    return hits


def main():
    files = find_asd()
    if not files:
        raise SystemExit("no ASD_Release_202309_*.txt found under data/, processed/master/ or the project root")

    asd_pdbs, skipped = set(), []
    for f in files:
        text = f.read_text(errors="replace")
        lines = text.splitlines()
        print(f"{f.relative_to(BASE)}: {len(lines)} lines, {len(text) / 1e6:.2f} MB")
        for i, line in enumerate(lines[:3]):
            print(f"    line {i}: {line[:150]}")
        found, how = set(), "none"
        # Score EVERY column whose name mentions pdb and keep the best, rather than the first: these
        # files carry both `pdb_uniprot` (UniProt accessions) and `allosteric_pdb` (the actual entries),
        # and taking the first gives accessions, which fail the length test and silently fall through
        # to the regex. The regex then collects residue numbers and serials as if they were PDB ids.
        best = 0
        for sep in ("\t", ",", ";"):
            head = lines[0].lstrip("\ufeff").split(sep) if lines else []
            if len(head) < 2:
                continue
            cols = [h.strip().strip('"').lower() for h in head]
            for idx, name in enumerate(cols):
                if "pdb" not in name:
                    continue
                vals = set()
                for line in lines[1:]:
                    parts = line.split(sep)
                    if len(parts) <= idx:
                        continue
                    v = parts[idx].strip().strip('"').upper()
                    # a PDB entry id: 4 characters, first a digit, alphanumeric, not all digits
                    if len(v) == 4 and v[0].isdigit() and v.isalnum() and not v.isdigit():
                        vals.add(v)
                if len(vals) > best:
                    best, found, how = len(vals), vals, f"column {name!r} (sep {sep!r})"
        if not found:
            # Do not regex-fall-back. The PP file identifies targets by UniProt and carries no PDB
            # column at all, so a pattern scan over it collects PubMed ids and serials. Contributing
            # nothing from such a file under-collects, which makes MORE families look safe - the
            # non-conservative direction - so the verdict below says when that happened.
            how = "SKIPPED: no column yields PDB entry ids"
        print(f"    PDB ids: {len(found)} distinct, read by {how}")
        if found:
            print(f"    examples: {', '.join(sorted(found)[:8])}")
        if not found:
            skipped.append(f.name)
        asd_pdbs |= found
    print(f"\nunion over all files: {len(asd_pdbs)} distinct PDB entry ids")
    if skipped:
        print(f"  {len(skipped)} file(s) contributed nothing because they carry no PDB column: "
              f"{', '.join(skipped)}.")
        print("  Those files key their targets by UniProt, so entries reachable only through them are")
        print("  not counted here. That under-collects, which makes more families look safe than may be,")
        print("  so read a non-zero safe count with that in mind.")

    rows = []
    for mf in sorted(B.glob("meta_*.csv")):
        m = pd.read_csv(mf, keep_default_na=False)
        if "pdb_id" not in m.columns or "family" not in m.columns:
            continue
        rows.append(m[["pdb_id", "family"]].assign(set=mf.stem.replace("meta_", "")))
    if not rows:
        raise SystemExit(f"no meta_*.csv with pdb_id and family under {B}")
    M = pd.concat(rows, ignore_index=True)
    M["pdb_id"] = M.pdb_id.astype(str).str.upper().str.strip()
    M["family"] = M.family.astype(str)

    struct = M.drop_duplicates(["set", "pdb_id"])
    in_asd = struct.pdb_id.isin(asd_pdbs)
    fam_any = set(struct.family[in_asd])
    fam_all = set(struct.family)
    clean = fam_all - fam_any

    print()
    print(f"benchmark: {len(struct)} structures in {len(fam_all)} families")
    print(f"  structures whose PDB id appears in the ASD release: {int(in_asd.sum())} "
          f"({in_asd.mean() * 100:.1f}%)")
    print(f"  families containing at least one such structure:    {len(fam_any)} "
          f"({len(fam_any) / max(1, len(fam_all)) * 100:.1f}%)")
    print(f"  families containing none, so safe from pilot tuning: {len(clean)}")

    if clean:
        keep = struct[struct.family.isin(clean)]
        print(f"  structures in those families: {len(keep)}")
        print(f"    by set: " + ", ".join(f"{k} {v}" for k, v in
                                          sorted(keep.set.value_counts().to_dict().items())))
    print()
    if len(clean) >= 40:
        print(f"ANSWERABLE BY RESTRICTION. {len(clean)} families is enough for a family bootstrap, so")
        print("re-evaluate on those families alone and report it beside the full figure. Intervals will be")
        print("wider; what matters is whether the point estimate moves.")
    elif len(clean) >= 10:
        print(f"MARGINAL. {len(clean)} families will give very wide intervals. Worth reporting as")
        print("indicative, but say so, and do not rest the answer on it alone.")
    else:
        print(f"NOT ANSWERABLE BY RESTRICTION: only {len(clean)} families are free of the ASD release.")
        print("The benchmark is essentially all ASD-derived, so there is no held-out remainder to evaluate.")
        print("Two honest options remain: re-tune inside the inner folds, which is about a week of compute")
        print("and gives a clean answer; or answer in text, stating that the pilot used the same source as")
        print("the benchmark, that hyperparameters were not re-selected afterwards, and that step14a's")
        print("family-merging null bounds how much family-level leakage could be contributing. The text")
        print("answer is weaker and open to challenge.")


if __name__ == "__main__":
    main()
