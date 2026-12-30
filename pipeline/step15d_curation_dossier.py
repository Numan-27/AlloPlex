#!/usr/bin/env python
"""
step15d_curation_dossier.py  --  evidence pack for the literature curation.
REPLACES the earlier copy: that one failed to find the sheet's ligand column
('modulator'), so every entry came back NO-LIGAND-ASSIGNED.

Combines, for every time-split entry not yet adjudicated:

  * what the curation sheet already knows -- modulator code and name, heavy-atom
    count, how the modulator was picked (atom_source), whether the real modulator
    is likely a peptide, the site relation, whether the site contacts catalytic
    residues, ASD confirmation, and any proposed verdict with its basis;
  * what RCSB knows -- struct_keywords, primary citation, polymer entities with
    their lengths, and the ligand's chemistry;
  * sibling depositions -- other PDB entries citing the SAME paper and which
    ligands they carry.  This is the 9PXR -> 9ZS0 / 8W49 -> 8KIB pattern, where
    the real allosteric ligand sits in a companion entry.

Read-only with respect to the pipeline.  Writes only under processed/curation/
and figures/data/.  All requests are cached, so a rerun costs nothing.

Usage
-----
    python step15d_curation_dossier.py
    python step15d_curation_dossier.py --ligand-col modulator   # force the column
    python step15d_curation_dossier.py --chunk 2                # entries 21-40
    python step15d_curation_dossier.py --all                    # include the done 26
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

DATA_API = "https://data.rcsb.org/rest/v1/core"
SEARCH_API = "https://search.rcsb.org/rcsbsearch/v2/query"
UA = {"User-Agent": "alloplex-curation/1.0", "Accept": "application/json"}

DONE_FALLBACK = {
    "8W49", "9BFC", "9PXR", "9PVN", "36BT", "9LLH", "8TQB", "8X0E", "9EK0",
    "9EEH", "8QDR", "8PIO", "8QQR", "8V4X", "8XLR", "9HGM", "9EMA", "8TM7",
    "9ZS0", "9SIQ", "9EJZ", "9YDQ", "9OVU", "8W2H", "8SZI", "8K9L",
}

# Metabolites, cofactors and substrate analogues.  NOT an exclusion rule:
# Trp (8SZI) and FBP (8W2H) are genuine allosteric effectors.  "Read this one".
METABOLITE = re.compile(
    r"adenosine|guanosine|cytidine|uridine|inosine|thymidine|"
    r"triphosphate|diphosphate|monophosphate|\bnad\b|\bnadp|\bfad\b|\bfmn\b|"
    r"coenzyme\s*a|acetyl-?coa|glucose|fructose|mannose|galactose|ribose|"
    r"pyruvate|citrate|isocitrate|oxaloacet|succinat|malate|fumarat|"
    r"2-?oxoglutarat|alpha-?ketoglutarat|glutamat|aspartat|glutamine|asparagine|"
    r"glycine|alanine|serine|threonine|tryptophan|tyrosine|phenylalanine|"
    r"histidine|arginine|lysine|cysteine|methionine|proline|valine|leucine|"
    r"isoleucine|s-?adenosyl|pyridoxal|\bheme\b|protoporphyrin|folate|folic|"
    r"orotate|carbamoyl|dump|dtmp|dctp|datp|dgtp|dttp|\bgdp\b|\bgtp\b|"
    r"\batp\b|\badp\b|\bamp\b|pyrophosphate|thiamine|pyrophosphat|analog",
    re.I,
)
ADDITIVE = re.compile(
    r"glycerol|polyethylene\s*glycol|peg\b|ethylene\s*glycol|di\(hydroxyethyl\)ether|"
    r"\btris\b|\bmes\b|\bhepes\b|\bbicine\b|\btricine\b|dimethyl\s*sulfoxide|"
    r"imidazole|acetate\s*ion|sulfate\s*ion|phosphate\s*ion|chloride\s*ion|"
    r"sodium\s*ion|potassium\s*ion|formate|\bmpd\b|cacodylate|benzamidine|"
    r"beta-?mercapto|dithiothreitol|azide\s*ion|nitrate\s*ion|thiocyanate|"
    r"zinc\s*ion|magnesium\s*ion|calcium\s*ion|manganese|nickel|cadmium|"
    r"n-?acetyl-?d-?glucosamine|palmitic",
    re.I,
)
ORTHO_WORD = re.compile(
    r"substrate|active[- ]site|catalytic\s*site|orthosteric|competitive|"
    r"\bagonist\b|transition[- ]state|product\s*complex|co-?factor|ligand\s*mimicry",
    re.I)
ALLO_WORD = re.compile(
    r"allosteric|allostery|cryptic|\bPAM\b|\bNAM\b|positive\s*modulator|"
    r"negative\s*modulator|exosite|non-?competitive|uncompetitive", re.I)

ADDITIVE_CODE = re.compile(
    r"^(HOH|GOL|EDO|PEG|PG4|PGE|P6G|1PE|2PE|SO4|PO4|CL|NA|K|MG|CA|ZN|MN|FE|FE2|"
    r"NI|CU|CD|HG|IOD|BR|ACT|ACY|FMT|TRS|MES|EPE|DMS|IMD|CIT|FLC|MPD|AZI|NO3|"
    r"SCN|BME|DTT|BEN|NH4|OXL|TLA|MLI|UNX|UNL|NAG|BMA|MAN|FUC|GLC|PLM|OLA|OLC|"
    r"CLR|POV|PEE|PC1|Y01|HEM)$")

# Columns of the curation sheet worth showing, in display order.
SHEET_FIELDS = [
    ("in_asd", "in_asd"), ("priority", "priority"), ("flag", "flag"),
    ("atom_source", "atom_source"), ("site_relation", "site_relation"),
    ("likely_peptide", "likely_peptide"),
    ("contacts_catalytic", "contacts_catalytic"),
    ("ref_ligand", "ref_ligand"), ("ref_distance", "ref_dist"),
    ("metal_ligand", "metal_ligand"), ("metal_distance", "metal_dist"),
    ("identity_to_training", "ident_to_train"),
    ("family_status", "family_status"),
    ("rank_alloplex", "rank"), ("n_pockets", "pockets"),
    ("n_copies", "copies"), ("release", "release"),
]


class Cache:
    def __init__(self, path):
        self.path, self.d = path, {}
        self.hits = self.misses = 0
        self.errors = []
        if os.path.exists(path):
            try:
                with open(path) as fh:
                    self.d = json.load(fh)
            except Exception as exc:
                print("    cache unreadable, starting fresh: %s" % exc)

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.d, fh)
        os.replace(tmp, self.path)


def fetch(cache, key, url, payload=None, tries=3, pause=0.15):
    if key in cache.d:
        cache.hits += 1
        return cache.d[key]
    cache.misses += 1
    body, headers = None, dict(UA)
    if payload is not None:
        body = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=40) as resp:
                out = json.load(resp)
            cache.d[key] = out
            time.sleep(pause)
            return out
        except urllib.error.HTTPError as exc:
            if exc.code in (204, 404):
                cache.d[key] = None
                return None
            last = "HTTP %s" % exc.code
        except Exception as exc:
            last = "%s: %s" % (type(exc).__name__, exc)
        time.sleep(1.5 * (attempt + 1))
    cache.errors.append("%s -> %s" % (key, last))
    return None


def pick(cols, *patterns):
    for pat in patterns:
        for c in cols:
            if re.search(pat, c, re.I):
                return c
    return None


def first_nonempty(rows, col):
    if not col:
        return ""
    for r in rows:
        v = (r.get(col) or "").strip()
        if v:
            return v
    return ""


def entry_record(cache, pdb):
    return fetch(cache, "entry:" + pdb, "%s/entry/%s" % (DATA_API, pdb))


def chemcomp(cache, code):
    if not code:
        return None
    return fetch(cache, "cc:" + code.upper(), "%s/chemcomp/%s" % (DATA_API, code.upper()))


def polymer_entity(cache, pdb, eid):
    return fetch(cache, "pe:%s_%s" % (pdb, eid),
                 "%s/polymer_entity/%s/%s" % (DATA_API, pdb, eid))


def siblings_by_doi(cache, doi, limit=25):
    if not doi:
        return []
    payload = {
        "query": {"type": "terminal", "service": "text",
                  "parameters": {
                      "attribute": "rcsb_primary_citation.pdbx_database_id_DOI",
                      "operator": "exact_match", "value": doi}},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": limit}},
    }
    out = fetch(cache, "sib:" + doi, SEARCH_API, payload=payload, pause=0.25)
    if not out:
        return []
    return [h.get("identifier", "") for h in out.get("result_set", [])
            if h.get("identifier")]


def nonpolymer_codes(rec):
    if not rec:
        return []
    return [c for c in ((rec.get("rcsb_entry_info") or {})
                        .get("nonpolymer_bound_components") or []) if c]


def polymers_of(rec, cache, pdb):
    out = []
    if not rec:
        return out
    ids = ((rec.get("rcsb_entry_container_identifiers") or {})
           .get("polymer_entity_ids") or [])
    for eid in ids[:8]:
        pe = polymer_entity(cache, pdb, eid)
        if not pe:
            continue
        name = ((pe.get("rcsb_polymer_entity") or {}).get("pdbx_description")) or "?"
        try:
            length = int((pe.get("entity_poly") or {})
                         .get("rcsb_sample_sequence_length"))
        except (TypeError, ValueError):
            length = None
        out.append((name, length))
    return out


def trunc(s, n):
    s = re.sub(r"\s+", " ", (s or "")).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.expanduser("~/allosite"))
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--ligand-col", default=None,
                    help="name of the modulator column (default: auto)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--no-siblings", action="store_true")
    args = ap.parse_args()

    base = args.base
    sheet = args.sheet or os.path.join(
        base, "figures", "data", "curation_step15d_annotated.csv")
    if not os.path.exists(sheet):
        sys.exit("    sheet not found: %s" % sheet)

    with open(sheet, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit("    %s has no rows" % sheet)
    cols = list(rows[0].keys())

    cpdb = pick(cols, r"^pdb_?id$", r"^pdb", r"^entry", r"^id$")
    clig = args.ligand_col or pick(
        cols, r"^modulator$", r"^ligand$", r"ligand.*(code|id)", r"\bccd\b",
        r"het.*id", r"lig_?code", r"comp_?id")
    cname = pick(cols, r"^modulator_name$", r"ligand_?name", r"chem.*name")
    cheavy = pick(cols, r"^n_heavy$", r"heavy")
    cver = pick(cols, r"^verdict$", r"adjudicat", r"decision", r"^call$")
    cprop = pick(cols, r"^proposed$")
    cpropb = pick(cols, r"^proposed_basis$")
    cother = pick(cols, r"^other_ligands$")
    cnotes = pick(cols, r"^notes$")
    cevid = pick(cols, r"^evidence$")
    if not cpdb:
        sys.exit("    no PDB column; columns are: %s" % ", ".join(cols))
    if not clig:
        print("    !! no modulator column auto-detected. Columns are:")
        print("       %s" % ", ".join(cols))
        sys.exit("    rerun with --ligand-col <name>")

    print("    sheet   : %s" % sheet)
    print("    using   : pdb=%s  modulator=%s  name=%s  heavy=%s  verdict=%s"
          % (cpdb, clig, cname or "-", cheavy or "-", cver or "-"))

    per_pdb, order = {}, []
    for r in rows:
        pdb = (r.get(cpdb) or "").strip().upper()
        if not pdb:
            continue
        if pdb not in per_pdb:
            per_pdb[pdb] = {"rows": [], "ligs": []}
            order.append(pdb)
        per_pdb[pdb]["rows"].append(r)
        code = (r.get(clig) or "").strip().upper()
        if code and code not in per_pdb[pdb]["ligs"]:
            per_pdb[pdb]["ligs"].append(code)

    if cver:
        done = {p for p in order
                if any((r.get(cver) or "").strip() for r in per_pdb[p]["rows"])}
        src = "the sheet's %s column" % cver
    else:
        done = {p for p in order if p in DONE_FALLBACK}
        src = "the built-in list of 26"
    todo = order if args.all else [p for p in order if p not in done]
    print("    entries : %d total, %d adjudicated (per %s), %d to do"
          % (len(order), len(done), src, len(todo)))

    if args.chunk:
        lo = (args.chunk - 1) * 20
        todo = todo[lo: lo + 20]
        print("    chunk %d: entries %d-%d" % (args.chunk, lo + 1, lo + len(todo)))
    if not todo:
        sys.exit("    nothing to do")

    cache = Cache(os.path.join(base, "processed", "curation",
                               "rcsb_dossier_cache.json"))
    out_rows, blocks = [], []

    for i, pdb in enumerate(todo, 1):
        srows = per_pdb[pdb]["rows"]
        assigned = per_pdb[pdb]["ligs"]
        rec = entry_record(cache, pdb)
        if rec is None:
            blocks.append("=== %s\n  !! no RCSB record" % pdb)
            out_rows.append({"pdb": pdb, "error": "no record"})
            continue

        cit = rec.get("rcsb_primary_citation") or {}
        title = cit.get("title") or first_nonempty(srows, pick(cols, r"^title$"))
        doi = cit.get("pdbx_database_id_DOI") or ""
        journal = cit.get("rcsb_journal_abbrev") or ""
        year = cit.get("year") or ""
        kw = ((rec.get("struct_keywords") or {}).get("pdbx_keywords")
              or (rec.get("struct_keywords") or {}).get("text") or "")
        present = nonpolymer_codes(rec)
        polymers = polymers_of(rec, cache, pdb)

        # modulator chemistry: sheet first, RCSB to fill the gaps
        lig_name = first_nonempty(srows, cname)
        lig_heavy = first_nonempty(srows, cheavy)
        lig_formula = lig_type = ""
        if assigned:
            cc = chemcomp(cache, assigned[0])
            if cc:
                c = cc.get("chem_comp") or {}
                lig_name = lig_name or (c.get("name") or "")
                lig_formula = c.get("formula") or ""
                lig_type = c.get("type") or ""
                if not lig_heavy:
                    v = (cc.get("rcsb_chem_comp_info") or {}).get("atom_count_heavy")
                    lig_heavy = str(v) if v is not None else ""
        try:
            heavy_n = int(float(lig_heavy))
        except (TypeError, ValueError):
            heavy_n = None

        sibs = [] if args.no_siblings else [
            s for s in siblings_by_doi(cache, doi) if s.upper() != pdb]
        sib_txt, sib_extra = [], set()
        for s in sibs[:6]:
            scodes = [c for c in nonpolymer_codes(entry_record(cache, s))
                      if not ADDITIVE_CODE.match(c)]
            sib_txt.append("%s[%s]" % (s, ",".join(scodes[:5]) or "-"))
            for c in scodes:
                if c not in present:
                    sib_extra.add(c)
        if len(sibs) > 6:
            sib_txt.append("+%d more" % (len(sibs) - 6))

        fl = []
        if not assigned:
            fl.append("NO-MODULATOR-IN-SHEET")
        if lig_name and ADDITIVE.search(lig_name):
            fl.append("ADDITIVE/ION")
        if lig_name and METABOLITE.search(lig_name):
            fl.append("METABOLITE")
        if heavy_n is not None and heavy_n < 10:
            fl.append("TINY(%d)" % heavy_n)
        shortp = [L for n, L in polymers if L is not None and L <= 50]
        if shortp:
            fl.append("SHORT-POLYMER(%d)" % min(shortp))
        if str(first_nonempty(srows, pick(cols, r"^likely_peptide$"))).lower() \
                in ("1", "true", "yes", "y"):
            fl.append("SHEET-SAYS-PEPTIDE")
        if sib_extra:
            fl.append("SIBLING-LIGANDS")
        if title and ORTHO_WORD.search(title) and ALLO_WORD.search(title):
            fl.append("TITLE-BOTH")
        # No drug-like ligand anywhere in the entry: the pipeline had nothing
        # right to assign, so the site is apo or the modulator is a polymer.
        druglike = [c for c in present if not ADDITIVE_CODE.match(c)]
        if not druglike:
            fl.append("NO-DRUGLIKE-LIGAND-IN-ENTRY"
                      if present else "NO-LIGAND-AT-ALL-IN-ENTRY")

        sheet_bits = []
        for col, label in SHEET_FIELDS:
            c = pick(cols, r"^%s$" % col)
            v = first_nonempty(srows, c)
            if v:
                sheet_bits.append("%s=%s" % (label, trunc(v, 22)))

        b = ["=== %-5s  [%d site row%s]"
             % (pdb, len(srows), "" if len(srows) == 1 else "s")]
        b.append("  modulator: %s  %s  (%s, %s heavy, %s)"
                 % (",".join(assigned) or "-", trunc(lig_name, 48),
                    lig_formula or "?", lig_heavy or "?",
                    trunc(lig_type, 18) or "?"))
        for j in range(0, len(sheet_bits), 4):
            b.append("  sheet    : %s" % "  ".join(sheet_bits[j:j + 4]))
        prop = first_nonempty(srows, cprop)
        if prop:
            b.append("  proposed : %s -- %s"
                     % (prop, trunc(first_nonempty(srows, cpropb), 90)))
        for c, lbl in ((cother, "others   "), (cevid, "evidence "),
                       (cnotes, "notes    ")):
            v = first_nonempty(srows, c)
            if v:
                b.append("  %s: %s" % (lbl, trunc(v, 96)))
        b.append("  present  : %s" % (", ".join(present[:10]) or "-"))
        b.append("  polymers : %s" % (" | ".join(
            "%s (%s aa)" % (trunc(n, 34), L if L is not None else "?")
            for n, L in polymers[:4]) or "-"))
        b.append("  keywords : %s" % (trunc(kw, 48) or "-"))
        b.append("  title    : %s" % (trunc(title, 104) or "-"))
        b.append("  cite     : %s %s  %s" % (trunc(journal, 20), year, doi or "-"))
        b.append("  siblings : %s" % (" ".join(sib_txt) or "-"))
        if sib_extra:
            b.append("  sib-only : %s" % ", ".join(sorted(sib_extra)[:10]))
        b.append("  flags    : %s" % (", ".join(fl) or "-"))
        blocks.append("\n".join(b))

        row = {"pdb": pdb, "n_site_rows": len(srows),
               "modulator": ";".join(assigned), "modulator_name": lig_name,
               "ligand_formula": lig_formula, "n_heavy": lig_heavy,
               "ligand_type": lig_type, "present_components": ";".join(present),
               "polymer_entities": " | ".join("%s (%s)" % (n, L) for n, L in polymers),
               "keywords": kw, "title": title, "journal": journal, "year": year,
               "doi": doi, "siblings": ";".join(sibs),
               "sibling_only_components": ";".join(sorted(sib_extra)),
               "flags": ";".join(fl), "proposed": prop,
               "proposed_basis": first_nonempty(srows, cpropb),
               "verdict": "", "verdict_reason": ""}
        for col, _ in SHEET_FIELDS:
            row[col] = first_nonempty(srows, pick(cols, r"^%s$" % col))
        out_rows.append(row)

        if i % 10 == 0:
            print("    ... %d/%d" % (i, len(todo)))
            cache.save()

    cache.save()
    out_path = os.path.join(base, "figures", "data", "curation_dossier.csv")
    keys = (["pdb", "n_site_rows", "modulator", "modulator_name", "ligand_formula",
             "n_heavy", "ligand_type"] + [c for c, _ in SHEET_FIELDS] +
            ["present_components", "polymer_entities", "keywords", "title",
             "journal", "year", "doi", "siblings", "sibling_only_components",
             "flags", "proposed", "proposed_basis", "verdict", "verdict_reason",
             "error"])
    seen = set()
    keys = [k for k in keys if not (k in seen or seen.add(k))]
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    print("    requests: %d cached, %d fetched, %d failed"
          % (cache.hits, cache.misses, len(cache.errors)))
    for e in cache.errors[:10]:
        print("      ! %s" % e)
    print("    wrote   : %s" % out_path)
    print()
    print("================ DOSSIER (paste everything below) ================")
    print()
    for b in blocks:
        print(b)
        print()
    print("================ END OF DOSSIER ================")


if __name__ == "__main__":
    main()
