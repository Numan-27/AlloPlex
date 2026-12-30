# Curation of the 2024-onward time-split set

The time-split evaluation starts from **105 complexes** released from 2024 onward, one per protein family, each carrying a ligand that the automatic pipeline treated as an allosteric modulator. Reading each entry's primary citation and its PDB annotation shows that some of those ligands are not modulators at all: they are substrates, orthosteric agonists or antagonists, active-site inhibitors or crystallisation additives.

**18 complexes were excluded** on that evidence, leaving the **curated set of 87** that the paper reports alongside the full 105.

## How to read this

The exclusion list is a **lower bound, not a clean set**. Of the 87 complexes retained, 18 could not be settled from the available evidence and were kept rather than dropped, and one more is recorded as *probably* not allosteric and was still kept. Curating further would most likely remove more complexes, not fewer. Every result is therefore reported on both the full set and the curated subset, and no significance call in the paper differs between them.

Verdicts were assigned before any accuracy figure was recomputed on the curated subset.

| verdict | n | treatment |
|---|---|---|
| allosteric | 67 | kept |
| not-allosteric | 18 | excluded |
| needs reading | 18 | kept |
| probably-not-allosteric | 1 | kept |
| probably-allosteric | 1 | kept |

## The 18 excluded complexes

| PDB | ligand | why it is not an allosteric modulator |
|---|---|---|
| 36BT | 6FN | Islatravir triphosphate is a dNTP-competitive nucleoside analogue at the polymerase active site; the allosteric site in that paper is the NNRTI site |
| 8QDR | PQE | PQE is a polyethylene glycol, a crystallisation additive, not a modulator |
| 8TQB | W92 | W92 is LY379268, the agonist named in the title; the PAM is VU6023326 |
| 8W49 | ICT | Isocitrate is the substrate; entry keywords say enzyme-substrate complex; the allosteric ligand of that paper is oxaloacetate in 8KIB |
| 8X0E | QUS | Quisqualate is the orthosteric agonist; the PAM is a separate compound |
| 9BFC | PHE | PHE and GLY 1.33 A apart are FG-repeat residues of the nucleoporin modelled as components, not a small molecule; keywords say FG nucleoporins |
| 9CE8 | 6V8 | 6V8 is a peptide boronate at the proteasome catalytic threonine; AlloPlex ranks it 198 of 543 pockets |
| 9DKW | BO2 | BO2 is bortezomib, a covalent boronate at the ClpP catalytic serine |
| 9EEH | PAL | PALA is a transition-state analogue that binds the ATCase catalytic site |
| 9EK0 | IXO | Iperoxo is the orthosteric agonist; the citation reports an extrahelical allosteric site occupied by a different ligand |
| 9FVE | SLB | SLB is N-acetyl-beta-neuraminic acid, the transporter's substrate; title is 'allosteric substrate release' and the agent is VHH_VcP#2 |
| 9LLG | A1EKL | A1EKL is flupentixol, a D1 orthosteric antagonist; the entry's own polymer list names the agent as a de novo designed NAM (95 aa). Same failure mode as 9LLH |
| 9LLH | LDP | L-dopamine is the orthosteric agonist; the allosteric GEM named in the title is a de novo designed protein with no ligand code |
| 9ME7 | MMA | MMA is methyl alpha-D-mannopyranoside, FimH's own mannoside ligand; the allosteric agents are the mAb824/mAb21 Fabs present in the entry |
| 9MJP | JT7 | JT7 is a bortezomib-class peptide boronate at the same ClpP catalytic site |
| 9PKW | SY9 | SY9 is strychnine, the competitive antagonist at the glycine orthosteric site, not the atypical modulator of the title |
| 9PVN | A1AE5 | Primary citation describes NPD-389 as an active-site inhibitor in a conserved metal-coordinating pose |
| 9PXR | A1AE5 | Primary citation describes NPD-389 as an active-site inhibitor in a conserved metal-coordinating pose |

## The 18 retained but unresolved complexes

These were kept in the curated set. The evidence available did not settle whether the bound ligand is an allosteric modulator, and they are listed here so that the ambiguity is on the record rather than hidden inside a count.

| PDB | ligand | entry title |
|---|---|---|
| 8J6H | NOS | Structure and allosteric regulation of the inosine 5'-monophosphate-specific phosphatase ISN1 from Saccharomyc |
| 8QOD | WIZ | CRYSTAL STRUCTURE OF FVIIA IN COMPLEX WITH A BENZAMIDINE-BASED INHIBITOR |
| 8V89 | 9Z9 | Alpha7-nicotinic acetylcholine receptor time resolved resting state |
| 8W4V | Q9O | Crystal structure of human HSP90 in complex with compound 4 |
| 8YHX | APR | Cryo-EM structure of the trimeric HerA |
| 8YKD | AND | Cryo-EM structure of ADGRG2-Gs complex with NTF nanobody |
| 9B2B | A1AI0 | Estrogen Receptor Alpha Ligand Binding Domain in Complex with a Complete Estrogen Receptor Antagonists that Fa |
| 9HFZ | IMP | Crystal structure of M. smegmatis GMP reductase in complex with IMP. |
| 9J2W | A1EAH | Human cGAS catalytic domain bound with XL-3156 |
| 9L80 | DR7 | Structure of GPR119-Gs complex bound to an allosteric modulator |
| 9O1S | 47B | Heparanase P6 in complex with fragment J11 |
| 9OGB | V6A | Cryo-EM structure of human exportin-1 conjugated with selinexor and bound to yeast RAN-GTP and human ASB8-ELOB |
| 9OGC | K85 | Cryo-EM structure of human exportin-1 conjugated with KPT-185 and bound to human ASB8-ELOB/C |
| 9OGN | A1CBD | Crystal Structure of KPT396 in complex with CRM1-Ran-RanBP1 |
| 9OUK | A1CEK | DDB1-CRBN with Ikaros(ZF2) and DEG-47: composite map and model submission |
| 9RCC | LBV | PrPfr hybrid state of the Pseudomonas aeruginosa bacteriophytochrome / PaBphP |
| 9U4S | A1EN5 | Crystal Structure of PI5P4K-gamma in complex with n40 |
| 9WDA | TA1 | Paclitaxel/GMPCPP-stabilized human alpha1A/beta3 microtubule |

## Files

| file | contents |
|---|---|
| `benchmark/results/curation_step15d.csv` | the curation worksheet, one row per complex |
| `benchmark/results/curation_step15d_annotated.csv` | the same with verdict, evidence and the PDB annotation each verdict rests on |
| `benchmark/results/curation_dossier.csv` | the per-entry evidence gathered for the reading |
| `benchmark/time_split_2024/complexes.csv` | the complexes themselves |

## Separately: four structures dropped from the main benchmark

Four entries whose biological assemblies could not be reconciled with the annotated site chains were removed from the main benchmark: **2UV5, 3LGI, 4CFE and 5BTR**. That leaves 2,342 sites over 1,075 structures in 258 families. This is unrelated to the time-split curation above.

