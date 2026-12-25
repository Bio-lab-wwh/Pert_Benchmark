# Pert_Benchmark

Pert_Benchmark is a benchmark for evaluating models that predict single-cell responses to genetic perturbations. It provides the data loaders, shared preprocessing and split definitions, model adapters, and evaluation code for three prediction tasks and a supplementary Adamson library-transfer analysis.

## Data sources

The benchmark registers 11 dataset subsets from seven studies. The same Adamson data supply both the within-cell-line single-gene task and the supplementary library-transfer analysis. Each input directory below is relative to `data/dataset/`.

| Dataset key | Cell line | Perturbation | Public data source | Input directory |
| --- | --- | --- | --- | --- |
| `adamson` | K562 | CRISPRi | [GEO GSE90546](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE90546) | `unseen_pert/Adamson` |
| `nan_gwas` | EndoC-βH1 | CRISPRi | [GEO GSE273677, GWAS samples](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE273677) | `unseen_pert/Nan(GWAS)` |
| `nan_rqc` | EndoC-βH1 | CRISPRi | [GEO GSE273677, RQC samples](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE273677) | `unseen_pert/Nan(RQC)` |
| `xu` | HEK293-idCas9 | CRISPRi | [GEO GSE218566](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE218566), whole-transcriptome counts | `unseen_pert/Xu` |
| `yao_kd` | THP-1 | CRISPRi | [GEO GSE221321, KD arm](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE221321) | `unseen_pert/Yao(KD)` |
| `yao_ko` | THP-1 | CRISPR knockout | [GEO GSE221321, KO arm](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE221321) | `unseen_pert/Yao(KO)` |
| `norman` | K562 | CRISPRa, single and paired targets | [GEO GSE133344](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344) | `double_pert/Norman` |
| `replogle_k562` | K562 | CRISPRi | [SRA BioProject PRJNA831566](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA831566), [count-matrix download page](https://gwps.wi.mit.edu/) | `unseen_cell/Replogle(K562)` |
| `replogle_rpe1` | hTERT-RPE1 | CRISPRi | [SRA BioProject PRJNA831566](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA831566), [count-matrix download page](https://gwps.wi.mit.edu/) | `unseen_cell/Replogle(RPE1)` |
| `nadig_hepg2` | HepG2 | CRISPRi | [GEO GSE264667, HepG2](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667) | `unseen_cell/Nadig(HepG2)` |
| `nadig_jurkat` | Jurkat | CRISPRi | [GEO GSE264667, Jurkat](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667) | `unseen_cell/Nadig(Jurkat)` |

[The dataset registry](data/registry.py) maps keys to adapters. [The loaders](data/_loaders.py) define the required input formats and annotation fields. Adamson and Norman use count matrices, gene and barcode tables, and guide identities. Xu uses the whole-transcriptome matrix and cell annotations. Nan uses count matrices with gene-expression and guide-capture features. Each Yao arm expects one compressed H5AD with counts in `raw/X` and its corresponding perturbation table. Each Replogle or Nadig subset expects one count-level H5AD with counts in `X` and `gene` and `gem_group` annotations in `obs`. The Replogle BioProject identifies the sequencing data, and the study download page provides count-level AnnData files. The table identifies study records and data subsets at the level recorded by the adapters. File-level versions are unavailable in this source package.

## Model sources

`baseline_model/` contains the source snapshots. Each directory under `run_baseline/` contains the benchmark adapter, configuration, and task entry points. The task columns show which entry points are present. The [shared evaluation roster](evaluate/common.py) includes the ten methods with public sources below. A local [PDAttn implementation](baseline_model/PDAttn-main/README.md) has single-gene and combination runners for development.

| Model | Upstream source | Local source snapshot | Single gene | Combination | Cell-line transfer | Adamson libraries |
| --- | --- | --- | --- | --- | --- | --- | --- |
| biolord | [nitzanlab/biolord](https://github.com/nitzanlab/biolord) | `biolord-main` | ✓ | ✓ |  | ✓ |
| GEARS | [snap-stanford/GEARS](https://github.com/snap-stanford/GEARS) | `GEARS-master` | ✓ | ✓ |  | ✓ |
| LPM | [perturblib/perturblib](https://github.com/perturblib/perturblib) | `perturblib-main` | ✓ | ✓ |  | ✓ |
| PerturbNet | [welch-lab/PerturbNet](https://github.com/welch-lab/PerturbNet) | `PerturbNet-main` | ✓ | ✓ |  | ✓ |
| PIE | [ArcInstitute/pie](https://github.com/ArcInstitute/pie) | `pie-main` | ✓ | ✓ | ✓ |  |
| PRIM | [fxh1001/GPR](https://github.com/fxh1001/GPR) | `PRIM-main` | ✓ | ✓ |  | ✓ |
| scGPT | [bowang-lab/scGPT](https://github.com/bowang-lab/scGPT) | `scGPT-main` | ✓ | ✓ |  | ✓ |
| Scouter | [PancakeZoy/scouter](https://github.com/PancakeZoy/scouter) | `scouter-master` | ✓ | ✓ |  | ✓ |
| State | [ArcInstitute/state](https://github.com/ArcInstitute/state) | `state-main` |  |  | ✓ |  |
| TxPert | [valence-labs/TxPert](https://github.com/valence-labs/TxPert) | `TxPert-main` | ✓ | ✓ | ✓ | ✓ |

The adapters use the benchmark partitions and ordered gene panels. Model-specific inputs, training hyperparameters, and checkpoint selection are defined in each runner and its `config.json`. In particular, scGPT initializes encoder components from the checkpoint under `baseline_priori/scgpt/`. PerturbNet uses the upstream pretrained GenotypeVAE and a vendored scVI 0.7.1 implementation. Scouter and the LPM adapter use GenePT perturbation embeddings. State uses the ST-HVG configuration with `cell-load`. PIE uses precomputed ESM-2, NCBI gene text, STRING, DepMap gene-effect, context-text, and perturbation-text resources. TxPert uses the public graph resources, with graph selection recorded by its runner. [GenePT resources](https://github.com/yiqunchen/GenePT) · [PerturbNet resources](https://huggingface.co/cyclopeta/PerturbNet_reproduce/tree/main) · [PIE resources](https://huggingface.co/collections/arcinstitute/pie)

## Shared preprocessing

- Standardize cell, gene, perturbation, and experimental-library annotations. Harmonize gene symbols using the HGNC table, and sum count columns that resolve to the same symbol. The dataset adapters apply source-specific rules for assigning perturbations and identifying negative controls.
- Remove zero-count cells and, by default, cells in pools lacking a negative control. Define each pool by dataset, cell line, and experimental batch. Retain perturbation conditions with at least 50 cells and require each target to be measured in the expression matrix and covered by all three shared resources: GO, GenePT, and the PerturbNet GenotypeVAE gene list.
- Select 2,000 highly variable genes (HVGs) by Seurat-style binned dispersion using the designated controls and append any retained perturbation targets absent from the HVGs. Scale each cell to 10,000 counts using its library size over the full harmonized expression matrix before panel selection, then apply `log1p`. Store normalized expression in `X` and raw panel counts in `layers['counts']`. The pipeline applies no batch correction.
- Models that use random control pairing can reuse the [shared matching procedure](run_baseline/match.py). It samples with replacement within the matching pool using a fixed seed of `0`. Models with a mean-control input use the corresponding control-pool mean according to their adapter.

## Shared train, validation, and test partitions

The split scripts use seed `0`. Every adapter for a given task and dataset reads the same prepared partitions. The split seed is separate from each model's training seed.

### Unseen single-gene perturbations

Split each of the six datasets independently at the perturbation-condition level. For `N` eligible conditions, allocate `ceil(0.30 × N)` to test and `ceil(0.10 × (N − n_test))` to validation. Assign the remaining conditions and all eligible negative controls to training. All cells belonging to a perturbation condition share its partition. Control cells are excluded from the ratio denominators. [Split script](divide/Unseen_pert.py)

### Unseen perturbation combinations

Apply the same condition-count budgets to Norman's eligible single-gene and two-gene conditions. Put every condition involving a held-out target gene in test. Group the test conditions as `unseen_single`, `combo_seen0`, `combo_seen1`, and `combo_seen2`. The number on a combination group counts the target genes observed in the final training perturbations. All four groups must be represented, and `combo_seen2` accounts for at least 30% of test conditions by default. Validation selection keeps each target gene from the training and validation pool represented in the final training conditions. All eligible negative controls are assigned to training. [Split script](divide/Double_pert.py)

### Cell-line transfer

Use four leave-one-cell-line-out folds across Replogle K562, Replogle RPE1, Nadig HepG2, and Nadig Jurkat. Use eligible perturbations and measured genes shared by all four datasets. For each fold, select HVGs from the target cell line's negative controls within the shared measured genes and add any remaining shared perturbation targets. Use that same ordered panel in all four datasets for the fold.

Assign all perturbed cells from the target cell line to test and its negative controls to training. Within each source dataset, allocate approximately 10% of perturbed cells in each batch-by-condition stratum to validation, rounding to the nearest cell and keeping at least one cell per stratum in training. All source controls remain in training. This setup measures transfer of perturbation responses to a target cell line with an observed unperturbed reference. [Split script](divide/Unssen_cell.py)

### Supplementary Adamson library transfer

Use Adamson's K562 libraries 5 and 10, denoted A and B, to construct folds `A_to_A`, `B_to_B`, `A_to_B`, and `B_to_A`. Keep conditions with at least 50 eligible cells in each of A and B, then apply the single-gene condition split to their intersection. Train and validate on perturbed cells from the source library and test on perturbed cells from the target library. Match source-side train and validation cell counts across A and B for each condition. For a given target library, its within-library and cross-library folds share the exact test cells.

Select HVGs using controls from Adamson libraries outside A and B. Training uses the source library's controls. In cross-library folds, target-library controls are reserved as test-time references. [Split script](divide/Adamson_batch_divide.py)

## Reproducing the benchmark

Place the input files in the dataset directories above. Use `--data-root` to supply an alternate root with the same layout. The shared priors and HGNC annotation are read from `baseline_priori/` by default. From the project root, install the preprocessing dependencies and generate the partitions required for the task of interest.

```bash
python -m pip install -r data/requirements.txt
python -m divide.Unseen_pert
python -m divide.Double_pert
python -m divide.Unssen_cell
python -m divide.Adamson_batch_divide
```

The scripts write H5AD files to `divide/result/<task>/` with per-cell tables (`*.cells.tsv.gz`), split summaries (`*.split.json`), and ordered gene lists and panel metadata (`*.genes.txt`, `*.genes.tsv`, `*.gene_panel.json`). For cell-line transfer, `fold_<target>.json` and the corresponding `obs['split_fold_<target>']` columns specify each target fold. Apply the fold's ordered gene list when combining datasets, since each of the four H5AD files stores the union of the fold panels.

Run the model-specific entry point after preparing its runtime environment. For example, the following command uses the GEARS single-gene adapter on the Adamson partition.

```bash
python -m run_baseline.GEARS.Unseen_pert --datasets adamson
```

Model adapters export prediction archives under `run_baseline/<model>/result/<task>/` by default. The [evaluation script](evaluate/evaluation.py) computes MAE, MSE, Pearson correlation, Spearman correlation, and R² on condition-level expression effects. It first centers predictions and observations using the corresponding batch control mean, then averages batch effects weighted by observed test-cell counts. The per-gene Wasserstein-1 distance uses cell-level expression distributions on the shared log-normalized scale and is defined for cell-level prediction archives. Metrics are summarized across test conditions, including the separate Norman test groups. The [shared aggregation code](evaluate/common.py) discovers prediction archives and reports the comparable results for the three main tasks.

## Citation

The formal citation for the review and its accompanying benchmark will be added after manuscript acceptance. The data accessions and upstream source links above identify the third-party resources used by the benchmark.
