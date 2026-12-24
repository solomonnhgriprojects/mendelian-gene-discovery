# Check the journal supplement locally

Use the supplementary ZIP with the 18 Data S workbooks. Keep it outside the repository. Run these commands from the project root, substituting the location of your local copy.

```sh
python -m pip install openpyxl
python supplement.py ../AJHG_Supplementary_Data.zip
```

The program reads selected worksheets in memory and prints aggregate results. It returns a nonzero exit status on a failed check. A successful run ends with `PASS  Selected checks across all 18 supplementary workbooks.`

The script uses S1 publication dates, the S10e gene universe and S4a decimal-year limits. Each interval includes its start and excludes its end. A gene contributes one event per interval per endpoint even if it has several new pairs. The first-report endpoint excludes previously implicated genes. The any-pair endpoint includes them. The final interval has 471 first reports and 140 previously implicated genes with 148 added pairs, yielding 611 genes with at least one new pair.

Additional checks cover the annual history, publication routes, exclusion totals, cohort credits by index publication, historical eligibility at seven cutoffs, the two evaluation horizons, prospective lists, literature categories, predictor sets and the five-event threshold for phenotype groups. Some worksheets only provide summaries. The program checks the provisional exclusion arithmetic, manual comparison counts, mapping totals, and consistency of timing summaries. It cannot independently recover missing phenotype identities, relabel provisional reports, adjudicate publications or repeat the underlying source-level leakage audit.

The timing checks distinguish direct first-report matches from later-dated citations and later Gene Ontology annotation dates. Zero direct matches in the supplied summaries cannot exclude other leakage.
