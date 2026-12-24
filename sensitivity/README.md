# Predictor timing and study design

These optional analyses reproduce the methods behind Data S17 and S18 using the **authorized, unpacked v2.6 study directory**. They do not require the private verification ZIP. Use the [repository environment](../requirements.txt). The scripts run locally with Python's normal consistency checks enabled. Run the commands from the repository root.

Replace `/private/study` with the folder containing `catalog/`, `features/`, `predictions/`, `intermediate/` and `curation/`. Each `--out` must point to a new directory outside both the repository and the archive. Keep outputs private, including per-gene scores. This workflow depends on the original source schemas, labels, predictor order and study cutoffs. Input paths refer to data only. The scripts use the local code in this repository.

## Data S17

```bash
python sensitivity/timestamps.py /private/study --out /private/timing
python sensitivity/availability.py /private/study --out /private/availability
python sensitivity/go_dates.py /private/study --out /private/go
```

- **S17b and S17c.** The first command checks dated publications from NCBI gene2pubmed, BioGRID, GO, MGI and the sequencing cohorts. Use `time_pmid_coverage.tsv` and `time_go_stamps.tsv` for the seven historical cutoffs. The extra NOW row has no follow-up. A GO row may have an early publication and a later annotation stamp. The stamp alone cannot establish when a particular assertion first became available.
- **S17d.** The GO script reconstructs the cached GO predictors, checks every value for eligible genes, then refits under the archived rules, an additional prior-month annotation filter and removal of all GO predictors. Compare `time_go_sensitivity.tsv` across those rules.
- **S17e and S17f.** Compare `availability.tsv` and `feature_tiers.tsv` for the four nested predictor sets. Both sensitivity experiments use the same single sklearn histogram classifier, trained on three preceding intervals. Compare these single fits to each other. The primary four-fit ensemble is evaluated separately. For both tables, multiply p100 by 100 and p500 by 500 to obtain hits. The r1000 and r2000 columns are recall.
- **S17g and S17h.** See the repository's [archive audit](../audit_archive.py) for distinct gene–PMID pairs and the expanded annotation-date denominators. Zero direct matches address only reuse of an indexed paper for the same gene.

## Data S18

For the reference model and the 1,000 control-sampling draws, use the archived predictions.

```bash
python sensitivity/horizons.py /private/study --out /private/reference
```

For all five rows at each horizon, first generate the two additional sets of scores. The nested two-pass adaptation uses 241 predictors, ten outer folds, two inner folds and 1,000 boosting iterations per fit. This is computationally intensive. It uses one worker by default. Set the environment variable `JOBS` to a positive integer for additional workers if memory allows.

```bash
python refit.py --source /private/study --origin all --model matched --out /private/matched
python sensitivity/two_pass.py /private/study --out /private/adapted
python sensitivity/horizons.py /private/study --matched /private/matched --two-pass /private/adapted --out /private/all_designs
```

Use the original order of rows in the matched files, which lack gene identifiers. The script checks their original event vectors, then changes the evaluation horizon at P70. It joins the two-pass outputs by NCBI Gene ID.

- `horizon_comparison.tsv` reports November 2015 to November 2025 and August 2020 through the December 2026 snapshot. Average precision groups identical score thresholds. Top-k counts use stable input order for ties.
- `ten_year_control_draws.tsv` retains all events and resamples controls without replacement within each draw. The quantiles in `control_sampling.tsv` describe sensitivity to the choice of controls. They do not estimate confidence limits for model performance.
- The two-pass model adapts a label update from Zhou et al. (PMID 41701800). Both passes are fitted internally. Historical MENDELSEEK predictions were unavailable, so these rows cannot establish relative performance against that external model.
