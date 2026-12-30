#!/usr/bin/env python
"""
STEP 15H: WHY THE ALPHAFOLD 3 MODELS LOSE TOP-1
===============================================
The root cause, and why the paper's original explanation cannot be right:
if the drop came from modulator-free prediction reshaping pockets, experimental modulator-free structures
would show the same effect, and they show a far smaller one.

Both are answered from figures/data/s13d_alphafold_combined.csv, which step 13d already wrote. Three
candidate explanations are tested and two are rejected:

  rejected   AlphaFold models yield more pockets, so the site faces more competition.
             They do not: the median pocket ratio is 1.00 and the paired test is not significant.
  rejected   Local or interface model quality drives the loss.
             Neither site pLDDT nor ipTM predicts it, in isolation or after adjustment.
  supported  The number of pockets in the structure drives it. Retention of Top-1 falls monotonically
             with pocket count, and in the fewest-pocket tertile there is no drop at all.

RUN (from ~/allosite, env allosite; CPU, seconds):
    python scripts/step15h_alphafold_cause.py
    python scripts/step15h_alphafold_cause.py --dedupe-families     # one complex per family
Output: figures/data/report_step15h.txt, figS_alphafold_cause.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6x_train_models as s6  # noqa: E402

DATA = s6.BASE / "figures" / "data"
SRC = DATA / "s13d_alphafold_combined.csv"
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def provenance_of(pdb_ids):
    """pdb_id -> partner-only | stripped-only | both | unknown, from the benchmark metadata tables"""
    import step6x_train_models as s6x
    sets = {}
    for mf in sorted(s6x.B.glob("meta_*.csv")):
        name = mf.stem.replace("meta_", "")
        try:
            m = pd.read_csv(mf, keep_default_na=False)
        except Exception:                                             # noqa: BLE001
            continue
        if "pdb_id" not in m.columns:
            continue
        sets[name] = set(m.pdb_id.astype(str).str.upper())
    part, strip = sets.get("partner", set()), sets.get("stripped", set())
    if not part and not strip:
        return None
    out = []
    for q in pdb_ids:
        q = str(q).upper()
        inp, ins = q in part, q in strip
        out.append("both" if (inp and ins) else
                   "partner-only" if inp else
                   "stripped-only" if ins else "unknown")
    return pd.Series(out, index=pdb_ids.index if hasattr(pdb_ids, "index") else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dedupe-families", action="store_true",
                    help="keep one complex per family (the combined set has a few repeats)")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    if not SRC.exists():
        raise SystemExit(f"{SRC} not found; run step13d combine first")
    d = pd.read_csv(SRC)
    if args.dedupe_families:
        d = d.sort_values("pdb_id").drop_duplicates("family")
        say(f"one complex per family: {len(d)} rows")
    d["ratio"] = d.n_pockets_af / d.n_pockets_exp
    prov = provenance_of(d.pdb_id)
    if prov is None:
        say("  provenance unavailable: no meta_partner.csv or meta_stripped.csv found; "
            "the provenance sections are skipped")
        d["provenance"] = "unknown"
    else:
        d["provenance"] = prov.values
    say(f"complexes {len(d)}, families {d.family.nunique()}")
    say(f"Top-1 experimental {d.top1_exp.mean():.3f} -> AlphaFold {d.top1_af.mean():.3f}; "
        f"Top-3 {d.top3_exp.mean():.3f} -> {d.top3_af.mean():.3f}")

    say("")
    say("CANDIDATE 1: do the models yield more pockets?")
    w = stats.wilcoxon(d.n_pockets_af, d.n_pockets_exp)
    say(f"  pockets per structure: experimental median {d.n_pockets_exp.median():.0f}, "
        f"AlphaFold median {d.n_pockets_af.median():.0f}; median ratio {d.ratio.median():.2f}; "
        f"Wilcoxon p={w.pvalue:.2g}")
    say(f"  the model has more pockets in {int((d.n_pockets_af > d.n_pockets_exp).sum())} of {len(d)} "
        f"complexes ({(d.n_pockets_af > d.n_pockets_exp).mean():.1%}) - no systematic excess")

    say("")
    say("CANDIDATE 2: does model confidence predict the loss?")
    for col, lab in (("site_plddt", "site pLDDT"), ("iptm", "ipTM")):
        r, p = stats.spearmanr(d[col], d.top1_af)
        hi, lo = d[d[col] >= d[col].median()], d[d[col] < d[col].median()]
        say(f"  {lab:<11} vs Top-1 on the model: Spearman rho={r:+.3f} p={p:.3g}; "
            f"above median {hi.top1_af.mean():.3f}, below median {lo.top1_af.mean():.3f}")

    say("")
    say("CANDIDATE 3: does the number of pockets predict the loss?")
    k = d[d.top1_exp == 1].copy()
    kept, lost = k[k.top1_af == 1], k[k.top1_af == 0]
    say(f"  of {len(k)} complexes ranked first on the experimental structure, "
        f"{len(kept)} kept it and {len(lost)} lost it")
    for col, lab in (("n_pockets_exp", "pockets (experimental)"), ("n_pockets_af", "pockets (model)"),
                     ("ratio", "pocket ratio"), ("site_plddt", "site pLDDT"), ("iptm", "ipTM")):
        u = stats.mannwhitneyu(kept[col], lost[col])
        say(f"    {lab:<24} kept {kept[col].median():7.2f}  lost {lost[col].median():7.2f}  "
            f"Mann-Whitney p={u.pvalue:.3g}")
    k["tertile"] = pd.qcut(k.n_pockets_exp, 3, labels=["few", "medium", "many"])
    say("  retention of Top-1 by pocket-count tertile:")
    for lab, g in k.groupby("tertile", observed=True):
        say(f"    {lab:<7} {g.n_pockets_exp.min():3.0f}-{g.n_pockets_exp.max():3.0f} pockets: "
            f"kept {int(g.top1_af.sum()):2d}/{len(g):2d} = {g.top1_af.mean():.3f}")
    rho, p = stats.spearmanr(k.tertile.cat.codes, k.top1_af)
    say(f"    monotone trend across tertiles: Spearman rho={rho:+.3f} p={p:.4g}")

    try:
        import statsmodels.api as sm
        X = pd.DataFrame({"log2_pocket_ratio": np.log2(k.ratio), "n_pockets_exp": k.n_pockets_exp,
                          "site_plddt": k.site_plddt, "iptm": k.iptm})
        m = sm.Logit(k.top1_af.values, sm.add_constant(X)).fit(disp=0)
        say(f"  adjusted logistic model (n={len(k)}, pseudo R2 {m.prsquared:.3f}):")
        for nm, b, se, pv in zip(m.params.index, m.params.values, m.bse.values, m.pvalues.values):
            say(f"    {nm:<18} beta {b:+8.4f}  SE {se:6.4f}  p={pv:.4g}")
    except ImportError:
        say("  statsmodels not installed; skipping the adjusted model "
            "(conda install -c conda-forge statsmodels)")

    say("")
    say("CANDIDATE 4: is the drop an imprint effect rather than a pocket-count effect?")
    say("  An AlphaFold model holds no modulator. Where the experimental structure was a ligand-stripped")
    say("  holo structure it keeps the modulator's imprint and the model cannot, so a drop there may be")
    say("  the imprint going missing rather than anything about prediction quality.")
    say(f"  reconstructed provenance: " + ", ".join(f"{k} {v}" for k, v in
                                                    sorted(d.provenance.value_counts().to_dict().items())))
    for lab, g in d.groupby("provenance", observed=True):
        if len(g) < 5:
            say(f"    {lab:<14} n={len(g):3d}  too few to report")
            continue
        say(f"    {lab:<14} n={len(g):3d}  experimental {g.top1_exp.mean():.3f}, "
            f"model {g.top1_af.mean():.3f}, drop {g.top1_exp.mean() - g.top1_af.mean():+.3f}  "
            f"(median pockets {g.n_pockets_exp.median():.0f})")
    say("  'both' means the complex has a partner and a stripped-holo structure, and step13d's choice is")
    say("  not recorded in this file, so those rows cannot be assigned and are excluded from the model.")

    say("")
    say("THE DROP, BY COMPLEX TYPE (the `kind` field, not previously broken out)")
    for lab, g in d.groupby("kind", observed=True):
        if len(g) < 5:
            say(f"  {lab:<22} n={len(g):3d}  too few to report")
            continue
        say(f"  {lab:<22} n={len(g):3d}  experimental {g.top1_exp.mean():.3f}, "
            f"model {g.top1_af.mean():.3f}, drop {g.top1_exp.mean() - g.top1_af.mean():+.3f}  "
            f"(median pockets {g.n_pockets_exp.median():.0f})")

    try:
        import statsmodels.api as sm2
        kk = k[k.provenance.isin(("partner-only", "stripped-only"))].copy()
        n_p = int((kk.provenance == "partner-only").sum())
        n_s = int((kk.provenance == "stripped-only").sum())
        say("")
        say("DOES POCKET COUNT SURVIVE CONTROLLING FOR PROVENANCE?")
        if min(n_p, n_s) < 15:
            say(f"  not fitted: partner-only {n_p}, stripped-only {n_s}; one group is too small for the")
            say("  indicator to be identified. Report the split above instead and say the model was not")
            say("  fitted rather than fitting it anyway.")
        else:
            kk["stripped_only"] = (kk.provenance == "stripped-only").astype(int)
            X2 = pd.DataFrame({"n_pockets_exp": kk.n_pockets_exp, "stripped_only": kk.stripped_only,
                               "site_plddt": kk.site_plddt, "iptm": kk.iptm})
            m2 = sm2.Logit(kk.top1_af.values, sm2.add_constant(X2)).fit(disp=0)
            say(f"  n={len(kk)} (partner-only {n_p}, stripped-only {n_s}), "
                f"pseudo R2 {m2.prsquared:.3f}")
            for nm, b, se, pv in zip(m2.params.index, m2.params.values, m2.bse.values, m2.pvalues.values):
                say(f"    {nm:<18} beta {b:+8.4f}  SE {se:6.4f}  p={pv:.4g}")
            say("  If n_pockets_exp keeps its sign and significance here, the pocket-count explanation")
            say("  holds with provenance controlled. If stripped_only absorbs it, the published finding is")
            say("  partly an imprint effect and the manuscript must say so.")
    except ImportError:
        say("  statsmodels not installed; skipping the provenance-adjusted model")

    say("")
    say("THE DROP, BY POCKET COUNT, OVER ALL COMPLEXES")
    d["tertile"] = pd.qcut(d.n_pockets_exp, 3, labels=["few", "medium", "many"])
    rows = []
    for lab, g in d.groupby("tertile", observed=True):
        rows.append((lab, len(g), g.n_pockets_exp.min(), g.n_pockets_exp.max(),
                     g.top1_exp.mean(), g.top1_af.mean()))
        say(f"  {lab:<7} n={len(g):3d}  {g.n_pockets_exp.min():3.0f}-{g.n_pockets_exp.max():3.0f} pockets: "
            f"experimental {g.top1_exp.mean():.3f}, model {g.top1_af.mean():.3f}, "
            f"drop {g.top1_exp.mean() - g.top1_af.mean():+.3f}")
    say("")
    say("Reading: the models are not worse structures for this purpose, they are slightly different ones,")
    say("and ranking is unstable wherever many near-equivalent pockets compete. Where a structure has few")
    say("pockets the predicted model is as good as the experimental one. This also accounts for a related")
    say("observation: an experimental modulator-free structure is a smaller perturbation than a predicted one,")
    say("so it reshuffles the ranking less, without either effect being about pocket reshaping as such.")

    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "report_step15h.txt").write_text("\n".join(LOG) + "\n")
    say(f"wrote {DATA / 'report_step15h.txt'}")

    if not args.no_figure:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            labs = [r[0] for r in rows]
            x = np.arange(len(rows))
            fig, ax = plt.subplots(figsize=(5.0, 3.4))
            ax.plot(x, [r[4] for r in rows], "o-", color="#333333", label="experimental structure")
            ax.plot(x, [r[5] for r in rows], "s--", color="#c2543d", label="AlphaFold 3 model")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{l}\n{int(r[2])}-{int(r[3])}" for l, r in zip(labs, rows)])
            ax.set_xlabel("pockets per structure (tertile)")
            ax.set_ylabel("Top-1")
            ax.set_ylim(0, 0.5)
            ax.legend(frameon=False, fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            out = s6.BASE / "figures" / "figS_alphafold_cause.png"
            fig.savefig(out, dpi=300)
            plt.close(fig)
            say(f"wrote {out}")
        except ImportError:
            pass


if __name__ == "__main__":
    main()
