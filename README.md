# Prediction of Mendelian disease gene discovery with temporal machine learning

Can a model trained on previous discovery intervals predict which genes will first be implicated in Mendelian conditions in a later interval? This repository contains the scoring, training, statistical and predictor construction code for the December 2026 study snapshot.

## Reproduce the main comparisons

Download and extract this repository. Open a terminal in the folder containing this README. With Python 3.10 or later, run

```sh
python reproduce.py
```

On Windows with the Python launcher, use `py -3.12 reproduce.py`. The calculation runs offline with Python's standard library and the included scores. It requires no OMIM access, study archives or package installations. A successful run ends with **PASS  362 fields across 36 supplementary summary rows.** The field count includes labels, counts, estimates and test results.

Prefer a notebook? Open [Quickstart.ipynb](Quickstart.ipynb) in the extracted folder with Jupyter. In Colab, upload the notebook and put the **public repository ZIP only** in the Files pane before selecting **Run all**. The notebook reads tables directly from the ZIP.

### August 2020 to December 2026

There were 471 first reports among 15,068 eligible genes. The primary comparison uses 241 predictors in each model. The four-fit temporal model uses all 276 predictors.

| Model | AUROC | Average precision | First reports in top 500 |
|---|---:|---:|---:|
| Full temporal | 0.772 | 0.107 | 83 |
| Matched temporal | 0.764 | 0.106 | 82 |
| Matched static, ranked within folds | 0.731 | 0.072 | 46 |
| Matched static, pooled sensitivity analysis | 0.731 | 0.072 | 49 |

![Across four intervals the matched temporal model captured 67, 75, 90 and 82 first reports among the top 500. The static model captured 52, 51, 58 and 46.](docs/matched_performance.png)

The endpoint is the first qualifying published report. The model ranks research candidates. It does not establish gene–disease validity, predict an individual's diagnosis or estimate the pathogenicity of a variant.

## Choose an analysis

| Goal | Entry point | Inputs |
|---|---|---|
| Recalculate discrimination, retrieval, paired tests, enrichment and Holm corrections | [Score checks](docs/score_checks.md) | Included score and outcome tables |
| Run all model types on a small simulated example | [Model training](docs/training.md) | Synthetic data created locally |
| Plot held-out performance and ablation results | [Charts](docs/plots.md) | Included scores, optionally Data S7 |
| Recalculate counts and check all 18 journal workbooks | [Supplement checks](docs/supplement.md) | Journal supplementary data ZIP |
| Refit the first-report models at four cutoffs and assess predictor importance | [Model training](docs/training.md) | Separately authorized training bins or original matrices |
| Rebuild the catalog, features and model matrices, or run the secondary and prospective models | [Original methods](original/README.md) | Local source files and investigator-reviewed decisions |
| Investigate predictor availability, annotation timing, horizon and control sampling | [Sensitivity analyses](sensitivity/README.md) | Authorized study inputs |
| Audit the catalog, results, bootstrap intervals and optional refits | [Archive audit](docs/archived_inputs.md) | Trusted local study archives |

## Install for training, plotting or workbook checks

The reference environment is CPython 3.12 on Linux x86-64. From the repository root, create an isolated environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python refit.py --demo
```

On Windows, PowerShell can call the environment's Python directly.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe refit.py --demo
```

The demonstration trains small ensembles from simulated observations. Its numbers have no study interpretation. For real matched-model refits, see [numerical reproducibility](docs/training.md#numerical-reproducibility), especially on Windows and macOS.

## Data access and scope

- [Included data](public/score_data/) consist of numeric ranks, scores, binary study outcomes and aggregate comparison targets from Data S6 and S10. There are no gene or phenotype identifiers in these score tables. The [predictor dictionary](data/predictors.tsv), [cutoffs](data/cutoffs.tsv) and [source inventory](data/sources.tsv) document the inputs.
- The journal workbooks are a separate input. Obtain the study supplement to run workbook checks. Keep the ZIP outside this repository. The checked-in projections can be regenerated from the workbooks.
- Model fitting on the study cohort requires additional inputs. The training-bin package is separate and subject to data-provider conditions. Availability depends on authorization. The code also accepts locally assembled matrices with the documented schema. Access to the public scores alone does not supply predictor values.
- OMIM API downloads, entry text, private adjudications, credentials and source archives are excluded. Obtain restricted resources independently under their applicable terms. Later releases and independent curation can change results. See [data handling](docs/archived_inputs.md).
- Published evidence is assessed retrospectively. Some predictor resources reflect current annotations, and historical information availability cannot be reconstructed completely. The prospective ranking has no prospective validation in this analysis.

## Citation and reuse

For scientific use, cite the study and identify the exact software tag or commit, input versions and analysis mode. The [citation metadata](CITATION.cff) identify this software. Third-party data and dependencies retain their own terms. See [third-party notices](THIRD_PARTY_NOTICES.txt). Check the license supplied with the release or obtain permission from the rights holders before reusing the code.

See [release validation](docs/validation.md) for the checks performed and remaining limitations.
