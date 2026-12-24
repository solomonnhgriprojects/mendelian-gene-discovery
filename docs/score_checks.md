# Recalculate results from fixed predictions

Run these commands from the repository root with Python 3.10 or later. Both work offline using only the standard library.

```sh
python reproduce.py
python -m unittest discover -s tests -p "test_reproduce.py"
```

A successful run prints `PASS  362 fields across 36 supplementary summary rows.` A failed comparison reports the row and field and exits with nonzero status. The 362 fields include row labels, counts, estimates and P values. The script requires exact agreement for text and integer counts. For floating-point values it permits relative error up to 1e-8, with no absolute tolerance.

## Coverage

| Input sheets | Results checked | Calculation |
|---|---|---|
| S6i–S6l | S6d, S6e, 241-predictor rows of S6f | Four historical intervals. Compare matched temporal and static models and check the pooled static sensitivity analysis. |
| S10d–S10f | Final interval of S6b | First report, any new pair and additional phenotype among previously implicated genes. Calculate AUROC, AP and discoveries at ranks 100, 500, 1,000 and 2,000. |
| S10d and S10f | S6g | Five two-sided Fisher exact tests and a separate Holm adjustment. |

AUROC gives half credit for tied event and non-event scores. The reference models use the saved rank order for average precision (AP). Matched models combine equal scores at one threshold for AP. All top-k calculations use the stored ranks. The script calculates paired DeLong tests for AUROC, two-sided Wald tests with paired delete-one jackknife standard errors for AP, and two-sided exact McNemar tests on discordant discoveries in the top 500. The 12 matched comparisons form one Holm family.

In the final interval, the full model captured 83 first reports in the top 500. The matched temporal and static models captured 82 and 46, respectively. Pooling static margins before ranking yielded 49.

The checks use fixed scores and outcomes. They do not train trees, rebuild the discovery catalog, reproduce bootstrap intervals or check the original feature measurements.

## Verify the data against the supplement

The seven compressed TSVs in `public/score_data/` contain only ranks, scores and binary outcomes. A row pairs the predictions for a single gene within an interval. Rows follow the temporal or reference rank order. No gene identifiers, family identifiers, OMIM records or publication details are included. The files cannot link genes across intervals. The accompanying `expected.json` contains selected summary fields from the workbooks.

With a local copy of the supplementary ZIP, the optional workflow reads `Data_S6_Models.xlsx` and `Data_S10_Test_rankings.xlsx` directly in memory. Replace the sample ZIP path with the path to the local file. The script compares all seven uncompressed tables and the reference JSON byte for byte with the repository copies before rerunning the calculations.

```sh
python -m pip install openpyxl
python reproduce.py --supplement ../AJHG_Supplementary_Data.zip
```

To write a fresh copy of the verified tables, append `--write-dir ../rebuilt_scores` to the second command. The output directory must be new or empty. Gzip metadata may vary across systems. No study archive, API key or internet connection is needed to run the check after installing the optional package.
