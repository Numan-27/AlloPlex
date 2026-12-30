# AlloPlex

**AlloPlex: an open-source tool for allosteric site prediction across protein–protein interaction complexes,
featuring assembly-level pocket detection and a leakage-controlled benchmark.**

AlloPlex ranks the pockets of a whole protein assembly by how likely each is to be an allosteric site.
It detects pockets with fpocket on the ligand-free assembly, describes each pocket by the mean ESM-2
embedding of its residues and 11 fpocket descriptors, and scores it with an ensemble of 15 multilayer
perceptrons.

| Benchmark | Top-1 | Top-3 |
|---|---|---|
| Protein-family-held-out cross-validation, per site (2,342 sites, 258 families) | 0.314 | 0.458 |
| The same, scored as delivered per structure (1,075 assemblies) | 0.334 | 0.529 |
| Independent complexes released from 2024 onward (105) | 0.484 | 0.622 |
| The same, after curation (87; see `CURATION.md`) | 0.523 | 0.659 |

Every figure weights protein families equally, not sites: the ten largest families hold 45% of all
sites, so site-weighted numbers mostly describe those ten. Site-weighted values are reported alongside
in the paper (Table S9).

**How AlloPlex compares.** Against DeepAllo on the same 1,075 assemblies the difference is
+0.032 [−0.030, +0.092] — it includes zero, so the two are not distinguishable on the full benchmark,
and under the most permissive matching rule DeepAllo ranks above AlloPlex (0.543 against 0.525). The
margin over P2Rank, fpocket druggability, APOP and PASSer does exclude zero. Where AlloPlex separates
clearly is on proteins earlier tools have not seen: on 81 structures from protein families absent from
ASD release 2019, AlloPlex reached 0.331 against DeepAllo's 0.140, a difference of
+0.191 [+0.066, +0.316].

**Scope.** AlloPlex is intended for **experimental structures**: on AlphaFold 3 models Top-1 falls from
0.344 to 0.190, and model confidence does not identify which predictions can be relied on. Scores rank
pockets within one structure and are not calibrated probabilities; see the score guide (Table S13).
Accuracy is lowest on small pockets and fragment-sized sites.

## Install

```bash
git clone https://github.com/Numan-27/AlloPlex.git
cd AlloPlex
conda env create -f environment.yml
conda activate alloplex
fpocket -h          # fpocket must be on PATH (conda-forge or https://github.com/Discngine/fpocket)
```

Download the trained networks: `models.zip` (15 files, 43 MB) from the
[v1.0.0 release](https://github.com/Numan-27/AlloPlex/releases/tag/v1.0.0), and unzip it in the
repository folder so that the networks are in `models/alloplex_v1/`:

```bash
unzip models.zip     # check: ls models/alloplex_v1  ->  15 files member_f*_s*.pt
```

The ESM-2 weights (esm2_t33_650M_UR50D, MIT licence, Meta) are downloaded automatically by `fair-esm`
on first use (~2.5 GB). A GPU is optional.

## Predict

```bash
python alloplex/alloplex_predict.py examples/1XJE_assembly_ligand_free.pdb --out results
python alloplex/alloplex_predict.py my_complex-assembly1.cif.gz --top 5 --cpu
```

Give the biological assembly you are interested in (for example the RCSB "assembly 1" file); ligands,
waters, ions and nucleic acids are removed automatically. Output per structure in `results/<name>/`:

- `alloplex_pockets.csv`: all pockets ranked by `alloplex_score`, with residues and fpocket descriptors
- `clean.pdb`: the ligand-free structure that was analysed
- `alloplex_view.pml`: PyMOL script colouring the top pockets

For the 1XJE example, the top-ranked pocket is the allosteric specificity site between chains A and B.

Runtime: median 2.4 s per assembly on one GPU (NVIDIA RTX A6000), 11.8 s on eight threads of an Intel
Xeon Gold 6244 CPU, plus about 13 s once per session to load the models.

## Repository contents

| Folder | Contents |
|---|---|
| `alloplex/` | the predictor |
| `models/alloplex_v1/` | the 15 trained networks (5 family folds × 3 random seeds), downloaded from the release (see Install) |
| `pipeline/` | every script used to build the dataset, train, benchmark and make the figures (`step*.py`) |
| `benchmark/` | family folds, per-site labels and results of every analysis in the paper |
| `examples/` | a ligand-free example assembly (PDB 1XJE) |
| `CURATION.md` | how the 2024-onward set was curated from 105 complexes to 87, with the reason for each exclusion |

Large files (ligand-free and modulator-free structures, pocket feature tables, AlphaFold 3 models) are
archived on Zenodo: [10.5281/zenodo.23762080](https://doi.org/10.5281/zenodo.23762080).

## Reproducing the paper

The scripts in `pipeline/` run in numerical order (`step1x` … `step15j`) from a project folder laid out
as in the paper's Supplementary Methods; each script's header gives its command line, inputs and
outputs. Benchmark evaluation uses whole protein families (MMseqs2, ≥ 30 % identity) as
cross-validation folds (`benchmark/folds.csv`); test families are never used for any choice.

Four entries whose biological assemblies could not be reconciled with the annotated site chains were
removed from the main benchmark (2UV5, 3LGI, 4CFE, 5BTR), leaving 2,342 sites over 1,075 structures in
258 families.

`benchmark/results/` holds the per-site and per-structure results of every analysis in the paper,
including the as-delivered tool comparison (`per_structure_step15a_uncapped.csv`), the chain-matched
comparison (`step15c_tools_chainmatched.csv`), the matching-convention sensitivity
(`per_structure_step15a_chainmatched_sens.csv`), the STINGAllo comparison (`stingallo_step15e.csv`) and
the AlphaFold 3 tool comparison (`step15f_af_tools*.csv`). `benchmark/reports/` holds the text report
each step wrote.

## Data sources and licences

- Code: MIT licence (`LICENSE`). Derived data in `benchmark/` and on Zenodo: CC BY 4.0
  (`LICENSE-DATA`).
- Allosteric site annotations come from the Allosteric Database (ASD, release 2023) and AlloBench; please
  cite them (below) when you use the benchmark. Structures are derived from the RCSB Protein Data Bank.
- ESM-2 code and weights: MIT licence (Meta).

## Citation

If you use AlloPlex, please cite the paper (reference will be added on publication; see `CITATION.cff`)
and the data sources:
He J. et al. (2024) ASD2023. *Nucleic Acids Res* 52:D376–D383 · Maity D., Qiao B. (2025) AlloBench.
*ACS Omega* 10:17973–17982.
