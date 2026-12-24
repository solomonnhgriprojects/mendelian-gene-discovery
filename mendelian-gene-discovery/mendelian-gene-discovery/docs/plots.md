# Plot the study results

From the repository root, use a Python 3.12 environment. The plotting
commands work offline once the dependencies are installed.

```sh
python -m pip install matplotlib==3.10.8
python plot_results.py --out ../plots
```

Choose a new or empty output directory outside the repository. Each
chart is written as a vector PDF and a 300 dpi PNG. These are alternative
views of the study results. The script checks the fixed predictions with
[`reproduce.py`](../reproduce.py) before drawing the charts and does not
retrain the models. See [Score checks](score_checks.md) for the metrics
and treatment of ties.

## Charts from the included scores

- **reference_discoveries** counts genes with each outcome as the rank
  cutoff increases from 1 to 2,000. For a cutoff of *k* genes, the expected
  count under random ranking is *k* times that panel's event rate.
  The three panels use different eligible sets, so their counts cannot be
  added. Data S10d–S10f supply the final interval scores. The full temporal
  model identified 83 genes with a first report in the top 500.
- **matched_performance** compares the temporal and static models with
  241 predictors at each of the four cutoffs in Data S6i–S6l. The figure
  shows the area under the receiver operating characteristic curve (AUROC),
  average precision and discoveries in the top 500. Static ranks use
  within-fold percentiles. The final interval yielded 82 discoveries for
  the matched temporal model and 46 for the matched static model.

## Optional chart from Data S7

Use the local path to the published supplementary ZIP. The command below
creates both charts above and adds a third. It reads only the Data S7
workbook from the archive.

```sh
python -m pip install openpyxl==3.1.5
python plot_results.py --out ../plots_with_ablation --supplement ../AJHG_Supplementary_Data.zip
```

**predictor_ablation** compares the 18 groups in Data S7c with both
a group-only fit and an omission fit. The right panel subtracts each
omission AUROC from the smaller ablation ensemble's baseline AUROC
(0.769). A negative value means performance improved after omission.
The research-attention omission and the separate mapped-loci model lack
paired estimates. The disease-history group has no paired fits in S7c.
Only summary values are plotted. Use the original workbook for all rows.
