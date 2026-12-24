# Train and compare models

Run the commands below from the repository root in the environment described in the [README](../README.md). No fitted weights are loaded. Scores are compared with archival fingerprints after training. The supplied results are never used as predictions by the training code.

## Modes and inputs

The short example fits the same model classes to generated data with four trees per fit and the local exponential implementation.

```sh
python refit.py --demo
```

For the real first-report models, obtain authorized training bins or derive them from a local copy of the study inputs. Extract an approved training package outside the repository so that `../training_bins/P90.npz` exists. The commands below fit the last interval, all four intervals and the matched temporal model only, respectively. Each output directory must be new. Omit `--out` to print metrics without writing predictions.

```sh
python refit.py --bins ../training_bins
python refit.py --bins ../training_bins --origin all --out ../study-results
python refit.py --bins ../training_bins --origin P90 --model temporal
```

The first command runs 14 fits. The four-interval command runs 56. CPU time depends on the machine. Options for `--model` are `full`, `temporal`, `static`, `matched` and `all`. Static scoring also produces the pooled sensitivity analysis.

| Origin | Three training windows, identified by their start | Held-out interval | Eligible | Events | Top 500, full / matched temporal / matched static |
|---|---|---|---:|---:|---:|
| P60 | P30, P40, P50 | Nov 2013–Nov 2015 | 16,522 | 476 | 78 / 67 / 52 |
| P70 | P40, P50, P60 | Nov 2015–Jan 2018 | 16,046 | 477 | 82 / 75 / 51 |
| P80 | P50, P60, P70 | Jan 2018–Aug 2020 | 15,569 | 501 | 95 / 90 / 58 |
| P90 | P60, P70, P80 | Aug 2020–Dec 2026 | 15,068 | 471 | 83 / 82 / 46 |

The 276-predictor model averages margins within depth. Depth 4 uses seeds 0 and 1, depth 5 uses 2 and 3. The matched models retain 241 predictors and use seeds 0 and 1 at depths 4 and 5, respectively. The score sums the two depth-specific percentile ranks. A higher score gives a higher priority.

Matched static models learn prior implication at the cutoff. All prior positives and three candidate folds train each fit. The remaining fold receives predictions. The primary analysis ranks within each held-out fold before combining the two depths. The sensitivity analysis ranks the pooled held-out margins. The fold generator permutes the eligible indices with seed 20261219 and cycles through folds 0–3.

With `--out`, each TSV contains the event, score and stable rank in original candidate order. Keep these outputs private. Match rows by position only if the model inputs and their ordering have been independently verified. The public score tables have a different order.

## Prepare local inputs

The `--source` option accepts a trusted study ZIP, its unpacked root, or the directory containing the original NPZ files and `columns.txt`. See [rebuilding the matrices](../original/README.md). These are two ways to fit from those matrices.

```sh
python refit.py --source /private/run1/cache --origin P90
python prepare_bins.py /private/run1/cache --origin all --out /private/training_bins
python refit.py --bins /private/training_bins --origin all
```

For each evaluation cutoff, the code reads three previous `new_LABEL.npz` blocks, the current `new_LABEL.npz` and the current `pair_LABEL.npz`. Each contains aligned numeric arrays `X`, `y` and `g` for predictors, outcomes and gene IDs. The 276 unique columns in `columns.txt` must follow [Data S5 order](../data/predictors.tsv). Keep the gene order consistent across windows. The current all-gene matrix provides prior implication and the static inputs. The static model never uses the future outcome for training.

For an independently reconstructed cohort, add `--new-cohort` to disable comparisons with the study fingerprints. Retain the same column order, eligibility rules and window layout. Each endpoint must contain both classes, and the reference top-500 measure requires at least 500 candidates. Review each new analysis on its own terms.

### Training bin schema

All stored arrays are unsigned bytes. The numerical input pack contains no thresholds, gene IDs, phenotype IDs, dates or source records. It contains study-derived predictor bin codes and binary status or outcome vectors. It preserves the row order required by the seeded sampling. It should not be treated as anonymous or unrestricted.

| Array | Dimensions | Meaning |
|---|---|---|
| train, test | Temporal training or candidate rows × 276 | Bins derived exclusively from the three training intervals |
| outcome, event | One byte per temporal training or test row | First qualifying report in the relevant interval |
| prior | One byte per modeled gene | Previously implicated at the evaluation cutoff |
| fold0 to fold3 | All 19,283 rows × 241 each | Static input bins from thresholds fitted separately on the training portion of that fold |

Codes 0–62 are the possible nonmissing bins. Code 63 denotes a missing measurement. Each predictor is binned independently. The matched temporal model selects the 241 columns after binning, which gives identical bins to selecting them beforehand. The eight own-history fields are constant for eligible first-report candidates. The 27 other omitted variables summarize disease history among related genes. See Data S5 for definitions.

## Numerical reproducibility

Subtle differences in evaluation of the logistic loss can change tree splits and rankings. Reference runs use scalar `math.exp` for the full model and a tested vector exponential calculation for the matched models. These reproduce the two historical numerical environments. The matched calculation uses extended precision or fused multiply-add and checks a fixed numerical probe before training. Linux x86-64 with the supplied Python environment is the tested path. For machines with limited extended precision and no `math.fma`, use Linux or run a clearly marked `--native` sensitivity analysis. Even identical seeds and package versions cannot guarantee identical scores on every machine.

The [targets](../data/targets.json) record input checksums and, for each set of predictions, the expected metrics and SHA-256 digests of little-endian float64 scores and stable zero-based int64 sort indices. A reference run checks the complete score and rank vectors, both metrics within 1e-12 and the top-500 count. The full-model average precision uses the original order within tied scores. The matched-model average precision uses tied thresholds. A difference returns a nonzero exit status, including in native mode. Rerunning with `--native` is never required for primary replication.

## Importance and ablation

These analyses use P90 only. The model variants are smaller than the reference ensemble. The commands require a new output file in an existing directory outside this repository.

```sh
python importance.py --bins ../training_bins --task permute --out ../permutation.tsv
python importance.py --bins ../training_bins --task ablate --rows 0 1 2 20 --out ../selected_ablations.tsv
python importance.py --bins ../training_bins --task ablate --out ../all_ablations.tsv
```

Permutation uses one depth-4 fit with seed 0 and one depth-5 fit with seed 2. It shuffles each predictor group together three times and each of the 40 selected predictors twice. The script uses the published set for ties in split frequency. It checks AUROC decreases for groups and individual predictors, and average precision decreases for groups. Unbinned predictor–score correlations require original inputs.

Ablation averages two depth-4 margins with seeds 0 and 1. Indices 0, 1, 2 and 20 denote the baseline, removal of research attention, removal of gnomAD constraint and use of constraint alone. Indices 0–37 follow [the first 38 S7c designs](../data/importance.json) in order. The separate mapped-locus model uses other inputs. The script prints and saves discrepancies against the study tables.
