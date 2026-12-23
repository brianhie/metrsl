# A widespread methionyl-tRNA synthetase paralog as a candidate third route to glutaminyl-tRNA

This repository holds the paper and the code that regenerates its figures.

- Paper: [`paper.pdf`](paper.pdf) (preprint, with the supplementary figures and tables)
- Data: Data S1 to S7 at Zenodo, doi:10.5281/zenodo.25511764
- Licence: the code is under the MIT licence (`LICENSE`); the paper (`paper.pdf`) is under CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/), except third-party material in its figures, which keeps its original terms
  (see Data sources and credits)
- Package built: 2026-12-21

The code regenerates every main and supplementary figure of the paper (Figures 1-4 and S1-S9), the numbers in the figure legends (`LEGENDS.md`),
the per-panel source table (`SOURCES.tsv`) and the cross-checks of recomputed numbers, from a downloadable data bundle.
Every number in a legend is computed by the panel code from the source tables.

## Quick start

```bash
conda env create -f environment.yml          # once; creates the environment "glntrna-figures"
conda activate glntrna-figures
# download Data_S7_source_data_bundle.tar.gz (doi:10.5281/zenodo.25511764) and unpack it so that ./data is the bundle root (or set GLNTRNA_DATA)
tar -xzf Data_S7_source_data_bundle.tar.gz   # creates ./data
python fetch_public.py                       # GTDB r226 tree, PDB entries, Pfam 38.0 models (public; checksummed)
./make_all.sh                                # prep caches, all figures, legends, then verify against reference/
```

`./make_all.sh` ends with `verify: N of N outputs match the reference` when the regenerated numbers, cross-checks, source
tables and legends equal the reference copies shipped in `reference/`, and the regenerated outputs of the audited scan
(`cache/scan_audit/`) equal the copies in the data bundle (`data/reference/scan_audit/`).

## Contents

| path | what it is |
|---|---|
| `paper.pdf` | the paper (preprint), with the supplementary figures and tables |
| `make_all.sh` | single entry point: prep caches (only the missing ones), every figure, legends, verification |
| `reproduce_panel.sh` | one standalone panel (`./reproduce_panel.sh fig2 B`), with its own provenance file |
| `fetch_public.py` | downloads the public third-party inputs listed in `public_files.json` into the data root and checks them |
| `verify.py` | compares `figures/src/out/`, `figures/SOURCES.tsv` and `figures/LEGENDS.md` with `reference/`, and `cache/scan_audit/` with `data/reference/scan_audit/` |
| `environment.yml` | the conda environment the figures were built and verified with (pinned versions) |
| `data_manifest.tsv` | every input file: path in the data root, size, SHA-256, the steps and panels that read it, source |
| `figures/src/` | figure code: `compose.py` draws one figure from the layout in `fig1.py` ... `fig4.py`, `edfigs.py`, `ed1.py`; `figstyle.py` (style, paths, provenance registry); `data.py` (input paths); `make_legends.py` (legends, `SOURCES.tsv`, cross-checks); `prep_*.py` (prep caches); `reproduce_panel.py`, `verify_panels.py` |
| `analysis/` | upstream analyses whose outputs are in the data bundle (not run by `make_all.sh`; see below) |
| `experiments/src/` | spot-assay quantification from plate photographs (upstream; its outputs are in the data bundle) |
| `reference/` | the outputs the paper's figures were built with: `numbers_<fig>.json`, `checks_<fig>.tsv`, `sources_<fig>.tsv`, `crosschecks.tsv`, `SOURCES.tsv`, `LEGENDS.md` (figure sections) |

Outputs of a run: `figures/<fig>.pdf` and `.png` (fig1-fig4 are Figures 1-4; ed1-ed9 are Figures S1-S9, except that ed3 is Figure S4 and ed4 is Figure S3),
`figures/LEGENDS.md`, `figures/SOURCES.tsv`, `figures/src/out/` (numbers, sources and checks per figure, `crosschecks.tsv`,
`style_<fig>.tsv` text-style audit), and with `PANELS=1` every panel as a standalone PDF/PNG in `figures/panels/`.

## Which script makes which panel

Each figure is drawn by `python compose.py <fig>` (from `figures/src/`); the table gives the function that draws and registers
each panel (module:function). The output names fig1-fig4 are Figures 1-4 of the paper and ed1-ed9 are Figures S1-S9, except that ed3 is Figure S4 and ed4 is Figure S3 (file
names keep the short ids; `LEGENDS.md` uses the figure names of the paper). `SOURCES.tsv` lists, per panel, every source file and the columns or filter used.

| output | figure in the paper | panel | drawn by (module:function in figures/src/, or script) |
|---|---|---|---|
| fig1 | Figure 1 | A | `fig1.py:panel_a` |
| fig1 | Figure 1 | B | `fig1.py:panel_b`, `prep_gtdb_tree.py` |
| fig1 | Figure 1 | C | `fig1.py:panel_c_tiers` |
| fig1 | Figure 1 | D | `fig1.py:panel_j` |
| fig1 | Figure 1 | E | `fig1.py:panel_prot`, `fig1.py:panel_prot2` |
| fig2 | Figure 2 | A | `fig2.py:panel_a` |
| fig2 | Figure 2 | B | `fig2.py:panel_b`, `prep_scan_audit.py` |
| fig2 | Figure 2 | C | `fig2.py:panel_c` |
| fig2 | Figure 2 | D | `fig2.py:panel_d` |
| fig2 | Figure 2 | E | `fig2.py:panel_e` |
| fig2 | Figure 2 | F | `fig2.py:panel_conv` |
| fig2 | Figure 2 | G | `fig3.py:panel_h_expr` |
| fig2 | Figure 2 | H | `fig3.py:panel_i` |
| fig3 | Figure 3 | A | `fig3.py:panel_a` |
| fig3 | Figure 3 | B | `fig3.py:panel_b` |
| fig3 | Figure 3 | C | `fig3.py:panel_c_overlay`, `prep_d1.py` |
| fig3 | Figure 3 | D | `fig3.py:panel_pocket`, `prep_d1.py`, `prep_struct.py` |
| fig3 | Figure 3 | E | `fig3.py:panel_d`, `prep_struct.py` |
| fig4 | Figure 4 | A | `fig4.py:panel_a` |
| fig4 | Figure 4 | B | `fig4.py:panel_b`, `fig4.py:representative` |
| fig4 | Figure 4 | C | `fig4.py:panel_c` |
| fig4 | Figure 4 | D | `fig4.py:panel_d` |
| ed1 | Figure S1 | A | `fig1.py:panel_e` |
| ed1 | Figure S1 | B | `fig1.py:panel_f` |
| ed1 | Figure S1 | C | `fig1.py:panel_c` |
| ed1 | Figure S1 | D | `fig2.py:panel_e_tree` |
| ed2 | Figure S2 | A | `fig1.py:_fsblast`, `fig1.py:panel_h` |
| ed2 | Figure S2 | B | `fig1.py:panel_i` |
| ed2 | Figure S2 | C | `fig1.py:panel_g` |
| ed2 | Figure S2 | D | `fig2.py:panel_incompleteness` |
| ed2 | Figure S2 | E | `fig1.py:panel_d` |
| ed3 | Figure S4 | A | `fig1.py:panel_k` |
| ed3 | Figure S4 | B | `ed1.py:panel_c` |
| ed3 | Figure S4 | C | `ed1.py:panel_d` |
| ed3 | Figure S4 | D | `ed1.py:panel_e` |
| ed3 | Figure S4 | E | `fig1.py:panel_prot` |
| ed3 | Figure S4 | F | `fig1.py:panel_prot_variants` |
| ed4 | Figure S3 | A | `fig2.py:_g1` |
| ed4 | Figure S3 | B | `fig2.py:_g2` |
| ed4 | Figure S3 | C | `fig2.py:_g3` |
| ed4 | Figure S3 | D | `fig2.py:_g4` |
| ed4 | Figure S3 | E | `fig2.py:_g5` |
| ed4 | Figure S3 | F | `fig2.py:_g6` |
| ed4 | Figure S3 | G | `fig2.py:panel_h` |
| ed5 | Figure S5 | A | `ed1.py:panel_a` |
| ed5 | Figure S5 | B | `ed1.py:panel_b` |
| ed5 | Figure S5 | C | `ed1.py:panel_f` |
| ed5 | Figure S5 | D | `ed1.py:panel_fvag` |
| ed5 | Figure S5 | E | `ed1.py:panel_rs18740` |
| ed5 | Figure S5 | F | `fig3.py:panel_i` |
| ed5 | Figure S5 | G | `fig3.py:panel_i` |
| ed5 | Figure S5 | H | `fig3.py:panel_h_expr` |
| ed5 | Figure S5 | I | `fig3.py:panel_f` |
| ed6 | Figure S6 | A | `fig3.py:panel_ed5a` |
| ed6 | Figure S6 | B | `fig3.py:panel_ed5b` |
| ed6 | Figure S6 | C | `fig3.py:panel_g` |
| ed6 | Figure S6 | D | `fig3.py:panel_c`, `prep_d1.py` |
| ed6 | Figure S6 | E | `fig3.py:_subtype_census`, `fig3.py:panel_e` |
| ed6 | Figure S6 | F | `fig3.py:panel_d` |
| ed7 | Figure S7 | A | `experiments/src/spot_assay_quant_15cm.py`, `fig4.py:_every_plate` |
| ed7 | Figure S7 | B | `fig4.py:_every_plate` |
| ed8 | Figure S8 | A | `fig4.py:edq_panel_a` |
| ed8 | Figure S8 | B | `fig4.py:edq_panel_b` |
| ed8 | Figure S8 | C | `fig4.py:edq_panel_c` |
| ed8 | Figure S8 | D | `fig4.py:edq_panel_d` |
| ed8 | Figure S8 | E | `fig4.py:edq_panel_e` |
| ed9 | Figure S9 | A | `fig4.py:ed1_panel_a`, `fig4.py:first_affected` |
| ed9 | Figure S9 | B | `fig4.py:ed1_panel_b` |
| ed9 | Figure S9 | C | `fig4.py:ed1_panel_c` |

Prep steps (`./make_all.sh prep [step]`; run automatically when their outputs are missing; outputs in `cache/`, or `GLNTRNA_CACHE`):

| step | script(s) in `figures/src/` | what it makes |
|---|---|---|
| `tree` | `prep_gtdb_tree.py` | GTDB tree layout and loss clades (Fig 1B, 1D, 2A, 2C, S5E) |
| `struct` | `prep_domains.py`, `prep_struct.py` | domain architectures, structure superposition and renders (Fig 3B-D) |
| `d1` | `prep_d1.py` | D1 MetRS-L model with tRNA-Met and Met placed by superposition (Fig S6D) |
| `d1_overlay` | `prep_d1_overlay.py` | D1 model by domain on 1F4L (Fig 3C) |
| `pocket` | `prep_pocket.py` | Met pocket of E. coli MetRS and of the D1 model (Fig 3) |
| `cor_tree` | `prep_cor_tree.py` | Coriobacteriia family cladogram (Fig 2E) |
| `family_trees` | `prep_family_tree.py f__UBA1242` | UBA1242 species tree (Fig 2F) |
| `scan_audit` | `prep_scan_audit.py` | genome-wide scan over the audited clades (Fig 2B) |

## Installation

Requirements: Linux or macOS with conda (or mamba). The environment (`environment.yml`) pins the versions the figures were built
and verified with: python 3.11.18, numpy 2.4.6, pandas 3.1.1, scipy 1.17.1, matplotlib-base 3.11.2, pillow 13.0.0, biopython 1.88, logomaker 0.8.6, pyhmmer 0.12.3, pymol-open-source 3.1.0, tmalign 20240303, mscorefonts 0.0.1. PyMOL (open-source) renders the structure panels and TM-align superposes the structures; both
come from the environment. Text is set in Arial (`mscorefonts`).

```bash
conda env create -f environment.yml
conda activate glntrna-figures
```

If the environment is not activated, point the scripts at its Python with `PYTHON=/path/to/env/bin/python ./make_all.sh` and put
the environment's `bin/` first on `PATH` (TM-align is called as `TMalign`).

## Data

1. Download the data bundle (`Data_S7_source_data_bundle.tar.gz`) from doi:10.5281/zenodo.25511764 and unpack it; `./data` (next to `make_all.sh`) is the default data root, or set
   `GLNTRNA_DATA=/path/to/bundle`. The bundle (1980 files, 2.03 GB unpacked) keeps a few relative symbolic links (alternative names of the same
   tree files); unpack it with `tar`, which preserves them.
2. Fetch the public third-party files the bundle does not contain (internet access needed; about 4 MB after extraction):

   ```bash
   python fetch_public.py            # or: python fetch_public.py --source-dir DIR   (files already downloaded into DIR)
   ```

   | file in the data root | source | note |
   |---|---|---|
   | `genomics/census_gtdb/tree/bac120_r226.tree.gz` | https://data.gtdb.ecogenomic.org/releases/release226/226.0/bac120_r226.tree | GTDB release 226 bacterial species tree (CC BY-SA 4.0) |
   | `genomics/interact/pdb_ref/dl_1f4l/1F4L.cif` | https://files.rcsb.org/download/1F4L.cif | PDB entry 1F4L (CC0) |
   | `genomics/interact/pdb_ref/dl_1f4l/2CSX.cif` | https://files.rcsb.org/download/2CSX.cif | PDB entry 2CSX (CC0) |
   | `public/pfam/Pfam-A.hmm` | https://ftp.ebi.ac.uk/pub/databases/Pfam/releases/Pfam38.0/Pfam-A.hmm.gz | Pfam 38.0 (CC0); only the models the code reads are kept |

   Each file is checked against the SHA-256 the figures were built with (for the gzip-compressed trees: of the uncompressed tree).
   `fetch_public.py` stops if an upstream file has changed; `--allow-changed` keeps it with a warning (results may then differ).
3. `data_manifest.tsv` lists every input with its size and SHA-256, the steps (figure output ids and prep caches) that read it and
   the panels that register it as a source, named as in the paper (for example Figure S4A).

## Running

```bash
./make_all.sh                   # everything: prep (missing caches only), figures, legends, verify
./make_all.sh prep              # prep caches only (FORCE_PREP=1 rebuilds them)
./make_all.sh figures fig2 ed4  # some figures (legends need every figure drawn)
./make_all.sh legends           # LEGENDS.md, SOURCES.tsv, figures/src/out/crosschecks.tsv
./make_all.sh verify            # compare with reference/
./reproduce_panel.sh fig3 C     # one standalone panel; OUT=DIR writes it elsewhere
```

Environment variables: `GLNTRNA_DATA` (data root, default `./data`), `GLNTRNA_CACHE` (prep outputs, default `./cache`),
`PYTHON`, `FORCE_PREP=1`, `PANELS=1`, `STYLE_AUDIT=report` (report text-style violations instead of stopping).
The scripts run as plain commands. On a cluster, run the same commands inside a job (for example a single job running
`./make_all.sh`); the largest step (the `scan_audit` prep) needs about 5 GB of memory.

Measured on a Linux x86_64 server (4 CPU cores and 16 GB allocated; each step runs in one process; a file-access tracer was attached, which adds some overhead) with the pinned environment (verification run of this package):

| step | wall time | peak memory |
|---|---|---|
| prep `tree` (prep_gtdb_tree.py) | 57 s | 0.6 GB |
| prep `struct` (prep_domains.py) | 1 s | 0.2 GB |
| prep `struct` (prep_struct.py) | 44 s | 0.7 GB |
| prep `d1` (prep_d1.py) | 19 s | 1.0 GB |
| prep `d1_overlay` (prep_d1_overlay.py) | 1.2 min | 1.3 GB |
| prep `pocket` (prep_pocket.py) | 43 s | 0.8 GB |
| prep `cor_tree` (prep_cor_tree.py) | 19 s | 0.5 GB |
| prep `family_trees` (prep_family_tree.py f__UBA1242) | 5 s | 0.4 GB |
| prep `scan_audit` (prep_scan_audit.py) | 5.6 min | 4.2 GB |
| figure `fig1` | 11 s | 0.5 GB |
| figure `fig2` | 9 s | 0.4 GB |
| figure `fig3` | 11 s | 0.4 GB |
| figure `fig4` | 3 s | 0.2 GB |
| figure `ed1` | 5 s | 0.5 GB |
| figure `ed2` | 8 s | 0.4 GB |
| figure `ed3` | 5 s | 0.3 GB |
| figure `ed4` | 3 s | 0.3 GB |
| figure `ed5` | 6 s | 0.5 GB |
| figure `ed6` | 8 s | 0.5 GB |
| figure `ed7` | 10 s | 0.2 GB |
| figure `ed8` | 3 s | 0.2 GB |
| figure `ed9` | 5 s | 0.2 GB |
| legends (`make_legends.py`) | 1 s | 0.2 GB |
| total | 11 min | 4.2 GB (largest step) |

Prep caches are built once; later runs of `./make_all.sh` only draw the figures and legends.

## Verifying a run

`./make_all.sh verify` (or `python verify.py --report verify_report.tsv`) compares, file by file, every regenerated
`numbers_<fig>.json` (parsed; exact equality of every number), `checks_<fig>.tsv`, `sources_<fig>.tsv`, `crosschecks.tsv`,
`SOURCES.tsv` (cell by cell; the rows of the source tables in any order) and each figure section of `LEGENDS.md` with
`reference/`, and each output of the audited scan (`cache/scan_audit/`, see below) with its copy in the data bundle
(`data/reference/scan_audit/`; JSON parsed, tables cell by cell, gzipped tables line by line). It prints the differences
and exits with status 1 if any output differs. Paths in these outputs are written relative to the data root (`data/...`), the cache
(`cache/...`) and the package, so they do not depend on where the package is installed. `verify.py --rtol 1e-9` accepts
last-digit floating-point differences (for example from other BLAS builds). `figures/src/verify_panels.py DIR` compares
standalone panels reproduced into `DIR` with `figures/panels/`.

## Upstream analyses (not run by `make_all.sh`)

The figures read the outputs of these steps from the data bundle; the scripts are included so that each step can be inspected.
The bundle holds the outputs the figures read, not every input of these upstream steps.

| script | output read by the figures (in the bundle) | needs beyond `environment.yml` |
|---|---|---|
| `analysis/convergence_paths.py` | `analysis/convergence_paths_clades.tsv`, `analysis/convergence_paths_summary.json` | - |
| `analysis/metrsl_gene_tree.sh`, then `analysis/convergence_metrsl_hosts.py` | `analysis/convergence_metrsl_hosts_summary.json` | MAFFT, trimAl, FastTree |
| `analysis/metrsl_route_exclusivity.py` | `analysis/metrsl_route_exclusivity_summary.json` | - |
| `analysis/route_mixing.py` | `analysis/route_mixing_summary.json` | - |
| `analysis/routeless_vs_incompleteness.py` | `analysis/routeless_vs_incompleteness.tsv`, `..._summary.json` (cross-checked by `figures/src/incompleteness.py`, which recomputes them) | statsmodels |
| `analysis/metrsl_glurs_operon.py`, `analysis/metrsl_seq_similarity.py` | none (supporting numbers for the text) | GTDB r226 protein sequences, full Pfam-A, BLAST+ |
| `analysis/trna_a73_clade_test.py`, `analysis/trna_a73_paired_test.py` | none (tRNA-Gln discriminator tests reported in the text) | genome FASTA files, ARAGORN, tRNAscan-SE |
| `experiments/src/spot_assay_quant_15cm.py`, `spot_assay_quant.py`, `spot_size_by_half.py` | `experiments/spot_assays/*/` and the spot tiles under `experiments/spot_images/` | the plate photographs (not in the bundle) |

The loss-clade tiers and the genome-wide scan statistics reported in the paper (Figures 2B and S2E, Data S2 and S3) use the
audited isolate definition, under which one of the 20 clades with an isolate under the raw flag (C001, *Candidatus*
Enterovibrio escicola, an uncultured symbiont) counts as a single-MAG clade: 19 clades with a cultured isolate, 40 with
several route-less genomes and 265 single-MAG clades, so 59 reliable clades. The clade and scan tables under `genomics/census_gtdb/`
and `genomics/scan/` in the bundle carry the raw flag (20, 40 and 264; the 60-clade scan); `analysis/convergence_paths_clades.tsv`
carries the audited tiers. `figures/src/prep_scan_audit.py` applies the audit (`genomics_results/isolate_audit.tsv`),
first reproducing the 60-clade scan tables exactly, and re-runs the scan over the 59 reliable clades. Its outputs, as computed for
the paper, are in the bundle under `reference/scan_audit/`: `test_rel30_audited.tsv.gz` (the primary scan, 30% identity
families; 66,942 tested families), `test_rel50_audited.tsv.gz` and `test_all30_single_audited.tsv.gz` (the 50% identity
clustering and the single-MAG clades), `metrsl_union_audited.tsv` and `controls_audited.tsv` (the MetRS-L and control
unions), `clades_audited.tsv` (raw and audited tier of every clade) and `summary.json`. The figures do not read these
copies; `make_all.sh` regenerates the same files in `cache/scan_audit/` and `verify.py` compares the two.

The inputs under `recomputed/` in the data bundle (the *L. parvula* RefSeq proteome structure search and fold-library
calibration of Figure S2B, the codon panel of Figure S4A, the six-frame ORF screens of Figure S3E,F and the tables relabelled
with public protein identifiers) were computed from public sources; the scripts that made them are not part of this package.
The AlphaFold3 model of the *B. fibrisolvens* MetRS-L under `structures/af3_metrsl_d1/` (Figures 3C,D and S6D) and its
cross-checks under `analysis/structure_checks/` (model confidence summary, pocket distances) are included as computed; the
structure renders are fitted onto the display frames of the earlier renders in `structures/esmfold2_render_frames/`, so that
they keep the same view.

Three steps were run as one-off commands and are included as the command used (they are not part of the verified figure
pipeline):

| script | what it did | needs |
|---|---|---|
| `analysis/mash_strain_collapse.sh` | near-identical genomes among the audited isolates (sketch size 5,000, k = 21; strains collapsed below distance 0.0005) | Mash 2.3 |
| `analysis/pae_domain_segments.py` | domains of the MetRS-L models from the AlphaFold2 PAE (average linkage, k = 6, or 5 for the Erysipelotrichaceae protein; segments under 25 residues merged) | SciPy |
| `analysis/pocket_alignment.py` | alignment behind the Met-pocket table (14 sequences) | MAFFT 7.526 |

## Data sources and credits

- Genomes, taxonomy and species trees: GTDB release 226 (species trees CC BY-SA 4.0, fetched from gtdb.ecogenomic.org).
- Gene and protein predictions: NCBI RefSeq annotations (for example the *L. parvula* proteome of Figure S2B) and the GTDB
  release 226 Prodigal protein predictions (codon panel of Figure S4A).
- T-boxes: Rfam RF00230 (Infernal `cmsearch`).
- Proteomics: public data of Morais et al. 2026, *Nat Microbiol* (PRIDE PXD072222).
- RNA-seq: public data from the NCBI Sequence Read Archive, including the VMRC vaginal metatranscriptomes (BioProject PRJNA797778).
- Protein structures: PDB entries 1F4L and 2CSX (RCSB PDB); predicted models as credited in the figure legends. The
  AlphaFold3 model is an AlphaFold 3 output and is subject to the AlphaFold 3 output terms of use.
- Protein families: Pfam 38.0 (CC0) and NCBIfam/TIGRFAMs models as named in `SOURCES.tsv`.
- Genome annotations and assemblies: NCBI RefSeq/GenBank assemblies named in the code and in `SOURCES.tsv`.

## Citation

Please cite the paper and the data:

- Hie, B. L. A widespread methionyl-tRNA synthetase paralog as a candidate third route to glutaminyl-tRNA. Preprint (2026). https://github.com/brianhie/metrsl
- Hie, B. L. Data for "A widespread methionyl-tRNA synthetase paralog as a candidate third route to glutaminyl-tRNA". Zenodo (2026). doi:10.5281/zenodo.25511764
