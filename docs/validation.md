# Release validation

The reference run used Linux x86-64 with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and scikit-learn 1.8.0. Versioned dependencies are listed in [requirements.txt](../requirements.txt).

| Check | Observed result |
|---|---|
| Standalone Python calculation and quick-start notebook | All 362 selected fields across 36 summary rows matched. |
| Score table derivation | All seven tables and expected values matched the versions rebuilt from Data S6 and S10. |
| Supplement | Selected checks across 18 workbooks passed. |
| Matrix construction | Starting from the archived feature tables and reviewed catalog, all X, y and g arrays in all 16 matrices and the predictor order matched. |
| Four historical first-report evaluations | All 56 fits ran from derived training bins. All 16 score and rank vectors matched the archived fingerprints, including both static aggregation methods. |
| Permutations | All 19 groups and 40 individual predictors matched the tested importance estimates. |
| Selected ablations | The baseline and three variants matched for AUROC and average precision. The variants removed research attention, removed gnomAD constraint or used only gnomAD constraint. |
| Local archive audit | With all three archive inputs, 1,013 checks passed and two sections were skipped by configuration. This run used saved scores with bootstrap and training disabled. Training was tested separately. |
| Timing and design | Twelve GO refits and 16 availability refits matched Data S17d–e at reported precision. Horizon calculations used archived predictions, and all 1,000 control samples were drawn. |

The checks above do not cover a fresh reconstruction from licensed raw downloads, independent re-adjudication of publications, all ablation options, full retraining of the exploratory two-pass model or every combination of optional audit settings. The administration of external services and performance on other computing platforms were not tested. This is a retrospective computational reproduction.
