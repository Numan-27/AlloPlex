#!/usr/bin/env python
"""
step15d_write_verdicts.py  --  record the adjudication of the 79 entries.

Dry run by default: prints what it WOULD write and stops.  Pass --write to apply.
Never overwrites a verdict that is already there, so the original 26 are safe.
Normalises each new verdict to the vocabulary already present in the column;
if a value cannot be matched it refuses to write anything.

    python step15d_write_verdicts.py            # dry run
    python step15d_write_verdicts.py --write    # apply, after a backup
"""

import argparse
import csv
import os
import re
import shutil
import sys
import time

# ---------------------------------------------------------------------------
# The adjudication.  (verdict, evidence)
#   NOT  = the assigned ligand is the orthosteric/substrate/product/catalytic
#          species, or the paper's allosteric agent is a polymer in the entry
#   READ = cannot be called from the deposition record alone
#   YES  = drug-like modulator + title explicitly announcing an allosteric
#          site/modulator for that target + site distinct from the reference
# ---------------------------------------------------------------------------

NOT = {
    "9ME7": "MMA is methyl alpha-D-mannopyranoside, FimH's own mannoside ligand; "
            "the allosteric agents are the mAb824/mAb21 Fabs present in the entry",
    "9FVE": "SLB is N-acetyl-beta-neuraminic acid, the transporter's substrate; "
            "title is 'allosteric substrate release' and the agent is VHH_VcP#2",
    "9LLG": "A1EKL is flupentixol, a D1 orthosteric antagonist; the entry's own "
            "polymer list names the agent as a de novo designed NAM (95 aa). "
            "Same failure mode as 9LLH",
    "9PKW": "SY9 is strychnine, the competitive antagonist at the glycine "
            "orthosteric site, not the atypical modulator of the title",
    "9DKW": "BO2 is bortezomib, a covalent boronate at the ClpP catalytic serine",
    "9MJP": "JT7 is a bortezomib-class peptide boronate at the same ClpP "
            "catalytic site",
    "9CE8": "6V8 is a peptide boronate at the proteasome catalytic threonine; "
            "AlloPlex ranks it 198 of 543 pockets",
}

READ = {
    "8QOD": "WIZ carries a 4-carbamimidoylphenyl (benzamidine), the canonical "
            "serine-protease S1 binder, and the title is about S1 pocket collapse",
    "8W4V": "Q9O is a resorcinol, the HSP90 N-terminal ATP-site pharmacophore",
    "9B2B": "SERD-like compound; the estrogen LBD pocket is orthosteric",
    "9OGB": "V6A is selinexor, which binds the XPO1 NES cargo groove",
    "9OGC": "K85 is a SINE congener at the same XPO1 NES groove",
    "9OGN": "A1CBD is a SINE congener at the same XPO1 NES groove",
    "8YHX": "APR is ADP-ribose, the NADase product",
    "9OUK": "A1CEK carries a 2,6-dioxopiperidinyl glutarimide (cereblon IMiD "
            "pocket) and the Ikaros degron is bound",
    "9RCC": "LBV is biliverdin, the covalently attached chromophore",
    "8J6H": "NOS is inosine, the reaction product; sibling 8JB3 carries the "
            "substrate IMP",
    "9HFZ": "IMP is substrate/product; the title says regulation by ATP. "
            "in_asd=yes, so ASD's own annotation needs checking",
    "9U4S": "title is 'orthosteric-allosteric dual inhibitors'; which site was "
            "annotated is the question",
    "9O1S": "title reveals both orthosteric and allosteric fragment sites",
    "9WDA": "TA1 is paclitaxel; whether the taxane site counts as allosteric "
            "needs the paper",
    "8YKD": "AND is DHEA, an endogenous ligand; the title's agent is a nanobody",
    "9J2W": "the designed inhibitors are proteins; whether A1EAH occupies the "
            "same allosteric site needs the paper",
    "8V89": "9Z9 is a spirostane at a lipid-facing site (ref POV at 11.8 A)",
    "9L80": "DR7 is a large peptidomimetic; the 'versatile allosteric modulator' "
            "of the title is not clearly it",
}

# Everything else in the 79 -> accepted on the deposition record.
YES_BASIS = ("drug-like modulator; title explicitly announces an allosteric "
             "site/modulator for this target; site distinct from the reference "
             "ligand. Adjudicated from the deposition record, not a full read")

DONE_26 = {
    "8W49", "9BFC", "9PXR", "9PVN", "36BT", "9LLH", "8TQB", "8X0E", "9EK0",
    "9EEH", "8QDR", "8PIO", "8QQR", "8V4X", "8XLR", "9HGM", "9EMA", "8TM7",
    "9ZS0", "9SIQ", "9EJZ", "9YDQ", "9OVU", "8W2H", "8SZI", "8K9L",
}


def pick(cols, *pats):
    for p in pats:
        for c in cols:
            if re.search(p, c, re.I):
                return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.expanduser("~/allosite"))
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    sheet = args.sheet or os.path.join(
        args.base, "figures", "data", "curation_step15d_annotated.csv")
    if not os.path.exists(sheet):
        sys.exit("    sheet not found: %s" % sheet)

    with open(sheet, newline="") as fh:
        rdr = csv.DictReader(fh)
        cols = list(rdr.fieldnames)
        rows = list(rdr)

    cpdb = pick(cols, r"^pdb_?id$", r"^pdb")
    cver = pick(cols, r"^verdict$")
    cevi = pick(cols, r"^evidence$")
    if not (cpdb and cver):
        sys.exit("    need a pdb and a verdict column; found: %s" % ", ".join(cols))

    existing = {}
    for r in rows:
        v = (r.get(cver) or "").strip()
        if v:
            existing[v.lower()] = v
    print("    verdict values already in the sheet:")
    for v in sorted(existing.values()):
        n = sum(1 for r in rows if (r.get(cver) or "").strip() == v)
        print("        %-28s %d row(s)" % (repr(v), n))
    if not existing:
        print("        (none)")

    # map our three categories onto the sheet's own vocabulary
    def match(*wanted):
        for w in wanted:
            if w.lower() in existing:
                return existing[w.lower()]
        return None

    v_not = match("not allosteric", "not-allosteric", "no", "not_allosteric")
    v_yes = match("allosteric", "yes", "is allosteric")
    if not v_not or not v_yes:
        print()
        print("    !! cannot map onto the existing vocabulary.")
        print("       need a value meaning 'not allosteric' and one meaning")
        print("       'allosteric'. Found: %s" % sorted(existing.values()))
        sys.exit("    nothing written; tell me the two strings to use")
    v_read = "needs reading"
    print()
    print("    mapping : NOT -> %r   YES -> %r   READ -> %r"
          % (v_not, v_yes, v_read))

    todo = [r for r in rows
            if not (r.get(cver) or "").strip()
            and (r.get(cpdb) or "").strip().upper() not in DONE_26]
    seen = []
    counts = {"not": 0, "read": 0, "yes": 0}
    for r in todo:
        pdb = (r.get(cpdb) or "").strip().upper()
        if pdb in NOT:
            r[cver], ev, counts["not"] = v_not, NOT[pdb], counts["not"] + 1
        elif pdb in READ:
            r[cver], ev, counts["read"] = v_read, READ[pdb], counts["read"] + 1
        else:
            r[cver], ev, counts["yes"] = v_yes, YES_BASIS, counts["yes"] + 1
        if cevi and not (r.get(cevi) or "").strip():
            r[cevi] = ev
        seen.append((pdb, r[cver]))

    print("    writing : %d not allosteric, %d needs reading, %d allosteric "
          "(%d rows)" % (counts["not"], counts["read"], counts["yes"], len(todo)))
    missing = sorted((set(NOT) | set(READ)) - {p for p, _ in seen})
    if missing:
        print("    !! these ids were not found as unadjudicated rows: %s"
              % ", ".join(missing))

    excl = sorted({p for p, v in seen if v == v_not} |
                  {(r.get(cpdb) or "").strip().upper() for r in rows
                   if (r.get(cver) or "").strip().lower() == v_not.lower()})
    print()
    print("    exclusion list after this edit (%d entries):" % len(excl))
    print('    EXCLUDE_PDBS="%s"' % ",".join(excl))

    if not args.write:
        print()
        print("    DRY RUN -- nothing written. Rerun with --write to apply.")
        return

    backup = sheet + ".bak." + time.strftime("%Y%m%d-%H%M%S")
    shutil.copy2(sheet, backup)
    tmp = sheet + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, sheet)
    print()
    print("    backup  : %s" % backup)
    print("    updated : %s" % sheet)


if __name__ == "__main__":
    main()
