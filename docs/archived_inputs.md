# Data access and archive audit

The [public score calculation](score_checks.md) and the [synthetic refit](training.md) need no private files. The [supplement checker](supplement.md) uses the 18 workbooks only. The audit described here has a different purpose. It tests a local copy of the study's intermediate data against the paper and supplementary calculations.

## Inputs for authorized investigators

| Option | Input | What it adds |
|---|---|---|
| `--study` | Original v2.6 ZIP, December 19, 2026 snapshot | Required here. Catalog, source tables, historical matrices, labels, archived predictions and original analyses |
| `--supplement` | ZIP containing Data S1–S18 as Excel workbooks | Checks file versions and values and provides the matched score tables |
| `--verification` | Historical verification ZIP or its private supplement wrapper | Additional model variants, availability and timing analyses and review materials |
| `--out` | Private parent folder outside the repository | Timestamped subfolder with checks.csv and report.html |

The study and verification archives contain material subject to access restrictions. Their names identify input formats. They are not public release assets. Access to an API alone cannot recover a specific historical snapshot or investigator decisions.

Substitute real local paths in these examples. Only use trusted inputs. Keep the ZIPs compressed.

```sh
python audit_archive.py --study /private/study.zip --supplement /private/AJHG_Supplementary_Data.zip --out /private/audits
python audit_archive.py --study /private/study.zip --supplement /private/AJHG_Supplementary_Data.zip --verification /private/AJHG_Verification.zip --bootstrap --extended --out /private/audits
```

The default audit checks available stored data. It includes catalog flow, time intervals, training eligibility, event counts, rankings, aggregate results and multiple-testing corrections. Missing inputs generate explicit skips. A field check, a workbook check and a numerical recalculation can refer to the same result. Check counts do not measure independent findings. A resaved workbook can fail its original checksum check even if its scientific content is unchanged.

- `--bootstrap` adds seeded uncertainty analyses, including gene and family resampling where supported by the available files.
- `--refit` retrains the full and matched first-report models at P90.
- `--extended` includes those refits, shuffles, the any-pair model and prospective refits. It can take substantially longer. See the [numerical notes](training.md#numerical-reproducibility).
- An explicit failure or error gives a nonzero exit status. Always review the skipped sections and use only results from completed checks.

## Handling research data

The [source inventory](../data/sources.tsv) records the releases, uses and sources in Data S15. The [original methods](../original/README.md) describe local data construction, including human review. Follow each provider's access and attribution terms, including those for OMIM. Do not commit downloads, source keys, private reviews, trained artifacts or local reports. A Git ignore file adds protection but cannot remove prior commits. The archive audit reads arrays with pickle disabled. Some historical preprocessing steps use local intermediate pickle files and must only be run on trusted data that you created or verified.

The compact training inputs contain derived bins, outcome indicators and prior-status masks. These inputs preserve row order and may be linkable to other study outputs. They have separate access requirements. The catalog of specific gene–phenotype links and the unabridged review log cannot be reconstructed from the included numerical score tables.
