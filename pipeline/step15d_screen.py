#!/usr/bin/env python
"""Pre-screens the curation sheet from deposition titles, so the manual pass is confirmation, not search.

Many of the 105 time-split depositions state the answer in their own title: "in complex with an allosteric
inhibitor", "negative allosteric modulator", "allosteric site". Where a depositor says so, checking the
verdict is a glance rather than an investigation. This classifies every title and writes its reading into
two new columns, leaving your `verdict` column untouched:

  proposed         yes | no | unclear - what the title alone supports
  proposed_basis   the phrase it matched, or why it could not decide

It deliberately does NOT fill `verdict`. Confirmation is required against the primary citation
and ASD, and a title is neither: a title asserting "allosteric" is the depositor's claim, not evidence that
the ligand sits at an allosteric site rather than at the active site of a protein whose regulation is
allosteric. Copy across what you agree with after reading, and the column names will show which rows you
confirmed and which you decided for yourself.

What still needs real work after this: every row proposed `unclear`, every row in the small-ligand tier
whatever its title, and any row where the title claims allosteric but the ligand is a metabolite that could
equally be a substrate. Those are the ones worth opening the paper for.

Run from ~/allosite:   python scripts/step15d_screen.py
Writes back to figures/data/curation_step15d.csv, preserving anything already in the verdict columns.
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6x_train_models as s6  # noqa: E402

SHEET = s6.BASE / "figures" / "data" / "curation_step15d.csv"

# phrases that assert an allosteric relationship between this ligand and this protein
YES = [
    (r"\ballosteric (?:inhibitor|activator|modulator|agonist|antagonist|ligand|effector)", "allosteric <role>"),
    (r"\b(?:negative|positive) allosteric modulator\b", "NAM/PAM spelled out"),
    (r"\ballosteric (?:site|pocket|binding site)\b", "allosteric site/pocket"),
    (r"\ballosteric(?:ally)?\b", "the word allosteric"),
    (r"\bcryptic (?:site|pocket)\b", "cryptic site"),
]
# abbreviations are matched case-sensitively against the ORIGINAL title: lowercasing first would make
# "PAM" collide with the given name Pam, and these only carry their meaning in capitals
# NOT a yes rule. NAM is "negative allosteric modulator" in receptor papers and "nicotinamide" in
# metabolic ones - 8TM7 is titled "in complex with substrate NAM", where it is the substrate. PAM is
# safer but shares the ambiguity class, and two abbreviation heuristics have now misfired here (SAM
# as S-adenosylmethionine, NAM as nicotinamide). Abbreviations get flagged for reading, not decided.
AMBIGUOUS_CASED = [
    (r"\b(?:NAM|PAM)s?\b", "NAM/PAM abbreviation: ambiguous, NAM is also nicotinamide - read it"),
]

YES_CASED = [
    # Deliberately NOT here: SAM. In a structure title SAM is S-adenosylmethionine, the methyl donor,
    # so treating it as an allosteric abbreviation would mislabel every methyltransferase cofactor
    # complex in the set as allosteric.
]

# phrases that point the other way: the ligand is at the active site, or is a cofactor/substrate
NO = [
    (r"\b(?:active|catalytic|orthosteric) site\b", "names the active or orthosteric site"),
    (r"\bsubstrate(?:-| )(?:bound|complex|analog)", "described as substrate"),
    (r"\b(?:apo|unliganded|ligand-free)\b", "described as apo"),
    (r"\bcompetitive inhibitor\b", "competitive inhibitor"),
    (r"\bcofactor(?:-| )bound\b", "cofactor-bound"),
]


def classify(title):
    t = str(title or "")
    low = t.lower()
    for pat, why in NO:
        if re.search(pat, low):
            return "no", why
    for pat, why in YES:
        if re.search(pat, low):
            return "yes", why
    for pat, why in YES_CASED:
        if re.search(pat, t):
            return "yes", why
    for pat, why in AMBIGUOUS_CASED:
        if re.search(pat, t):
            return "unclear", why
    return "unclear", "title says neither"


def main():
    if not SHEET.exists():
        raise SystemExit(f"{SHEET} not found - run step15d_curate.py sheet first")
    T = pd.read_csv(SHEET, keep_default_na=False)
    if "title" not in T.columns:
        raise SystemExit("the sheet has no title column")

    out = [classify(t) for t in T.title]
    T["proposed"] = [o[0] for o in out]
    T["proposed_basis"] = [o[1] for o in out]

    cols = list(T.columns)
    for c in ("proposed", "proposed_basis"):
        cols.remove(c)
    i = cols.index("verdict") if "verdict" in cols else len(cols)
    T = T[cols[:i] + ["proposed", "proposed_basis"] + cols[i:]]
    T.to_csv(SHEET, index=False)

    print(f"{len(T)} rows screened from their deposition titles\n")
    for v in ("yes", "no", "unclear"):
        sub = T[T.proposed == v]
        print(f"  proposed {v:<8} {len(sub):>4}")
    print()
    print("by basis:")
    for why, n in T.proposed_basis.value_counts().items():
        print(f"  {why:<34} {n:>4}")

    hard = T[(T.proposed == "unclear") | (T.priority == "small-ligand")]
    print()
    print(f"ROWS THAT NEED THE PAPER OPENED: {len(hard)} of {len(T)}")
    for q in hard.itertuples():
        print(f"  {q.pdb_id}  {q.modulator:<6} {str(q.priority):<14} {str(q.proposed):<8} "
              f"{str(q.title)[:56]}")

    filled = int((T.verdict.astype(str).str.strip() != "").sum()) if "verdict" in T.columns else 0
    print()
    print(f"wrote {SHEET}")
    print(f"verdict column: {filled} of {len(T)} already filled in; this script left it alone.")
    print("A title is the depositor's claim, not the confirmation required here. In particular a")
    print("title may call a protein allosterically regulated while the ligand in the structure sits at the")
    print("active site, so read before copying `proposed` across into `verdict`.")


if __name__ == "__main__":
    main()
