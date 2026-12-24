# Rebuilding predictors and training windows

These scripts expose the catalog, predictor construction and temporal modeling methods from analysis v2.6. Start with the [repository instructions](../README.md) for public examples and the **matched 241-predictor comparison**. This directory is for researchers who have their own authorized inputs. No credentials, source records, private adjudications or trained model weights are supplied here.

The historical preprocessing scripts precede the final nuclear restriction. Script 10 selects nuclear protein-coding genes for modeling. An early catalog count or a contemporaneous membership label is a different quantity from a new gene discovery in a future interval. The manuscript and supplement define the final endpoints, eligibility, review decisions, predictor timing and limitations.

## Assemble the 276-predictor matrices

Run commands from the repository root in a Python 3.12 environment with NumPy and pandas. Keep sensitive downloads, local logs, intermediate files and outputs **outside the checkout**. Use a new, nonexistent output directory for each run. Substitute your own private paths for the examples.

If you have the authorized study archive, the following reads only two catalog files and 27 feature tables. It executes the local Python scripts. It does not execute code from the ZIP.

```bash
python original/prepare.py matrices --inputs /private/Mendelian_gene_discovery_analysis_v2.6_2026-12-19.zip --work /private/run1
```

You can also supply a directory using `--inputs /private/prepared`. Place `cutoffs.tsv` and `pairs_final.tsv` at its top level. The `feat/` subdirectory must contain `genes.tsv`, `static.tsv`, `static2.tsv` and the files `time_LABEL.tsv`, `time2_LABEL.tsv`, `time4_LABEL.tsv` for each label below. Supply consistent NCBI Gene IDs, one row per gene in each feature table, and aligned source versions. Add `--check-only` to check filenames before processing.

| Label | P30 | P40 | P50 | P60 | P70 | P80 | P90 | NOW |
|---|---|---|---|---|---|---|---|---|
| Study cutoff (decimal year) | 2004.9383 | 2008.8909 | 2011.858 | 2013.8607 | 2015.8635 | 2018.0082 | 2020.6118 | 2026.95 |

The two-column `cutoffs.tsv` uses headers `label` and `cutoff`. Use the fixed study cutoffs to reproduce the reported windows. Recalculating percentiles after later curation will move the boundaries. The `pairs_final.tsv` input requires `geneid`, `pheno_mim` (phenotype identifier) and `disc_date` (first qualifying publication date in decimal years) with one row per reviewed gene–phenotype pair.

Script 20 writes `cache/columns.txt` and 16 NPZ files. Each contains a float32 matrix `X`, integer labels `y` and NCBI Gene IDs `g` in row order. Windows include the starting cutoff and exclude the ending cutoff. For `new`, eligibility ends with the first report for a gene. For `pair`, any newly reported gene–phenotype pair counts, with at most one positive observation per gene per window. The two `NOWpred` files use zero placeholders for unknown future labels.

The archived feature-table route was tested with NumPy 2.3.5 and pandas 2.2.3. The ordered column names and all three arrays in each of the 16 files matched the archived model inputs, including missing values. This check starts after source processing and adjudication.

## Construct features from local source downloads

Use this step in place of the assembled-table command if you have the raw predictor resources. Install `xlrd` for the legacy MitoCarta workbook. The [launcher](prepare.py) lists every required filename in `RAW`, `EXTRA`, `SHARED` and `DERIVED`. Consult Data S5 for predictor definitions and Data S15 for versions and dates. Keep the original reference releases where possible. New releases, gene sets and file schemas may change or invalidate results.

```bash
python -m pip install xlrd
python original/prepare.py features --inputs /private/reviewed --data /private/data --depmap /private/CRISPRGeneEffect.csv --work /private/run2 --check-only
python original/prepare.py features --inputs /private/reviewed --data /private/data --depmap /private/CRISPRGeneEffect.csv --work /private/run2
```

The reviewed directory needs the cutoff and pair files above, plus the following tab-delimited files.

| Input | Required content |
|---|---|
| `genes_first.tsv` | Summary used for coverage checks, including `geneid`, `symbol`, `gene_type` |
| `pmid_date_curve.tsv` | Monotone calibration with columns `pmid` and `date`, produced by script 06 |
| `gene2pubmed_human.tsv` and `biogrid_human_physical.tsv` | Headerless human subsets produced by script 00 |
| `cohort/cohort_genes_all.tsv` | At least `geneid`, `label`, `cohort_date`, `cohort_class`, `evidence`, `novelty`. Script 51 creates this table from investigator-reviewed cohort lists. |

Put the `RAW` files under `--data` and the `EXTRA` files in its `extra_sources/` subdirectory. All TSVs have headers unless the corresponding parser specifies otherwise. In particular, Ensembl exports are positional. The gene table expects Ensembl gene ID, name, biotype, chromosome, start, end, GC percentage and transcript count. The paralog table expects the two Ensembl gene IDs, paralogy type and both percentage identities. The Swiss-Prot export needs GeneID, Length, Transmembrane, Signal peptide, Domain [FT], Repeat, Coiled coil, Zinc finger and Protein families. Use the uncompressed DepMap 24Q4 Chronos CSV with a cell line ID followed by gene columns labeled with parenthesized integer identifiers.

The launcher builds the gene universe (10), static features (11 and 18), preprocessed source tables (12 and 14), similarity neighborhoods (15 and 18b), cutoff-specific features (13, 16 and 19) and matrices (20). Some networks and other static features use a single release at every cutoff. See Data S17 for availability checks. The raw-download route requires external data and has not been tested end to end in this distribution.

## Fit historical models

These examples use the output from the first command. The default four-fit ensemble uses two seeds per depth. The `pair` target includes additional allelic conditions. Script 24 runs the smaller permutation ensemble. Script 27 uses three recent intervals to rank candidates as of the study snapshot and needs the held-out results from the first command for historical calibration.

```bash
python original/code/22_run.py /private/run1 new P90 P60,P70,P80 ens
python original/code/22_run.py /private/run1 pair P90 P60,P70,P80 ens
python original/code/22_run.py /private/run1 new P90 P60,P70,P80 abl - baseline
python original/code/22_run.py /private/run1 new P90 P60,P70,P80 abl constraint drop_constraint
python original/code/22_run.py /private/run1 new P90 P60,P70,P80 abl only:constraint only_constraint
python original/code/24_importance.py /private/run1 all
python original/code/27_prospective.py /private/run1 /private/data
```

Read output under `preds/`, `analysis/` and `results.jsonl`. The legacy `static_ens` option in script 22 is an in-sample exploratory comparator. **Do not use it for the manuscript's matched static result.** Its training and feature selection differ from fourfold cross-fitting. Historical scripts also retain the original ranking conventions for ties. Rankings and fitted calibration values are research results without prospective clinical validation.

## Catalog source and human review

For readers reconstructing a catalog, the steps below describe the input contract and invocation order. Use `python original/code/SCRIPT.py` followed by the arguments shown. Place all path arguments outside the repository. `D` is a local data directory, `W` is a private working directory, `A` is the investigator's private review directory and `R` is the parent of `D` with subdirectories `data/` and `cohort_genes/`. These steps require the original source schemas, authorized OMIM access and independent curation. They cannot recreate manual judgments from public summaries.

1. Run `bash original/code/00_extract_large_files.sh D W` with GNU utilities, gzip and unzip. The inputs are `gene2pubmed.gz`, `BIOGRID-ORGANISM-LATEST.tab3.zip`, `clinvar_variant_summary.txt.gz` and `clinvar_var_citations.txt`. Use Linux or WSL for this stage.
2. Run 01, 02, 04, 05 and 06 with `D W` in order. They use NCBI E-utilities JSON under `D/eutils/` (OMIM summaries and citation links, PubMed summaries), `Homo_sapiens.gene_info.gz`, `mim2gene.txt`, `mim2gene_medgen` and `gencc-submissions.tsv`. Filename patterns appear in script 01. Preserve the **preliminary** `W/pairs_final.tsv` as `W/v1_backup/pairs_final.tsv` for the schema in step 6.
3. Run 40, 43, 43b and 41 with `D W`, then 44 with `W`, then 46 with `D W`. Supply locally obtained authorized entry JSON under `D/omim_api/`, `D/eutils/pubmedsum3_*.json` for additional references and `D/Gene-RD-Provenance_V2.1.txt`. Run 45 with `W /private/dossiers.jsonl` to prepare evidence for review. Treat this output as restricted. Never upload evidence dossiers or API responses. Only load pickles generated locally in a trusted, isolated working directory.
4. Independently adjudicate flagged cases and quality-control cases under the supplementary methods. Script 47 takes `W A` and merges JSONL review files under `A`. Each record has `id` (phenotype identifier, vertical bar, Gene ID), `decision`, `pmid`, `date`, `author_year`, `basis`, `confidence`, `concern` and `note`. Script 48 takes `W A`. It also requires `W/manual_exclusions.tsv` (pheno_mim, symbol, reason) and `A/manual_corrections.tsv` (pheno_mim, geneid, status, pmid, confidence, note). Additional investigator corrections, simultaneous reports and prior manual comparisons are read when present. These files are private inputs.
5. Run 51 with `W R` for reviewed cohort reports (Data S3) and 52 with `W R /private/cohort_review.jsonl` for review dossiers. The source cohort tables under `R/cohort_genes/` use columns `label`, `pmid`, `gene`, `gene_as_written`, `evidence`, `novelty`, `n_cases`, `variants`, `inheritance`, `patient_phenotype`, `source` and `note`. Script 71 takes `W` and identifies potential simultaneous publications. Review the results and rerun 48 with the final decisions, including any cohort decisions under `A/cohort/`.
6. Supply `W/Homo_sapiens.gene_info.gz` or `W/gene_info_types.tsv` for links added during review. Supply `W/cutoffs.tsv` with the fixed boundaries above. Run 55 with `W keepcut` to convert the reviewed table to pair dates. Reconcile manual corrections and the nuclear eligibility rules in the supplement before using these records for final descriptive counts.

The numbered scripts preserve the original analysis logic where used. Changes for distribution include local input paths, removal of embedded validation examples, an optional private `A/label_overrides.tsv` (pheno_mim, symbol) for unnamed loci, stricter checks for malformed review records, and removal of obsolete report steps. Numbering gaps are intentional.
