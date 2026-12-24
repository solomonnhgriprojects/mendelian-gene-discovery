"""Build private model inputs from a reviewed catalog and raw or assembled features."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

CODE = Path(__file__).resolve().parent / "code"
LABELS = ("P30", "P40", "P50", "P60", "P70", "P80", "P90", "NOW")
TABLES = ["genes.tsv", "static.tsv", "static2.tsv"] + [
    f"{stem}_{label}.tsv" for label in LABELS for stem in ("time", "time2", "time4")
]
SHARED = ["cutoffs.tsv", "pairs_final.tsv"]
DERIVED = [
    "genes_first.tsv", "pmid_date_curve.tsv", "gene2pubmed_human.tsv",
    "biogrid_human_physical.tsv", "cohort/cohort_genes_all.tsv",
]
RAW = """
hgnc_complete_set.txt Homo_sapiens.gene_info.gz gnomad.v2.1.1.lof_metrics.by_gene.txt.bgz
GTEx_v8_gene_median_tpm.gct.gz proteinatlas.tsv.zip uniprot_human_swissprot.tsv.gz
Human.MitoCarta3.0.xls CEGv2.txt NEGv1.txt ensembl_genes.tsv ensembl_paralogs.tsv
ORTHOLOGY-ALLIANCE_COMBINED.tsv.gz goa_human.gaf.gz go-basic.obo HMD_HumanPhenotype.rpt
MGI_GenePheno.rpt mp.obo hp.obo phenotype.hpoa
""".split()
EXTRA = """
s_het_estimates.genebayes.tsv IMPC_viability.csv.gz IMPC_phenotypeHitsPerGene.csv.gz
brainspan_genes_matrix_csv.zip HuRI.tsv BioPlex_293T_Network_10K_Dec_2019.tsv
BioPlex_HCT116_Network_5.5K_Dec_2019.tsv
""".split()


def check_files(paths):
    missing = [str(p) for p in paths if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise SystemExit("Missing or empty input files:\n" + "\n".join(missing))


def run(script, *args):
    print(f"Running {script}", flush=True)
    subprocess.run([sys.executable, "-I", str(CODE / script), *map(str, args)], check=True)


def read_cutoffs(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if [r["label"] for r in rows] != list(LABELS):
        raise SystemExit(f"Expected labels in order: {', '.join(LABELS)}")
    dates = [float(r["cutoff"]) for r in rows]
    if not all(map(math.isfinite, dates)) or any(a >= b for a, b in zip(dates, dates[1:])):
        raise SystemExit("Cutoff years must be finite and strictly increasing.")
    return rows


def archive_files(source, work, check):
    # Only data from the fixed list are copied. No archive code or pickles are run.
    expected = {f"catalog/{n}": n for n in SHARED}
    expected.update({f"features/source_tables/{n}": f"feat/{n}" for n in TABLES})
    with ZipFile(source) as archive:
        members = {}
        for name in expected:
            matches = [i for i in archive.infolist() if i.filename.endswith("/" + name) or i.filename == name]
            if len(matches) != 1 or matches[0].file_size == 0:
                raise SystemExit(f"Expected one nonempty archive member ending in {name}.")
            members[name] = matches[0]
        if check:
            return
        if sum(i.file_size for i in members.values()) > 2_000_000_000:
            raise SystemExit("Input tables exceed the supported study archive size.")
        work.mkdir(parents=True, exist_ok=False)
        for name, dest in expected.items():
            p = work / dest
            p.parent.mkdir(exist_ok=True)
            with archive.open(members[name]) as src, p.open("xb") as dst:
                shutil.copyfileobj(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["matrices", "features"])
    parser.add_argument("--inputs", type=Path, required=True,
                        help="Private input directory, or the original v2.6 ZIP for matrices.")
    parser.add_argument("--work", type=Path, required=True, help="New, private output directory outside the repository.")
    parser.add_argument("--data", type=Path, help="Raw data directory, required for features.")
    parser.add_argument("--depmap", type=Path, help="Chronos gene effect CSV, required for features.")
    parser.add_argument("--check-only", action="store_true", help="Check paths and filenames without processing data.")
    args = parser.parse_args()
    work = args.work.expanduser().resolve()
    source = args.inputs.expanduser().resolve()
    if work.exists():
        parser.error("Choose a fresh, nonexistent work directory to prevent mixing runs.")
    if work.is_relative_to(CODE.parents[1]):
        parser.error("Use a private work directory outside the repository.")
    if args.stage == "matrices" and (args.data or args.depmap):
        parser.error("Only features uses --data or --depmap.")
    if args.stage == "features" and not (args.data and args.depmap):
        parser.error("features requires --data and --depmap.")
    if args.stage == "matrices" and source.is_file():
        archive_files(source, work, args.check_only)
    else:
        private = list(SHARED)
        raw = []
        if args.stage == "features":
            private.extend(DERIVED)
            data = args.data.expanduser().resolve()
            depmap = args.depmap.expanduser().resolve()
            extra = data / "extra_sources"
            raw = [data / n for n in RAW] + [extra / n for n in EXTRA] + [depmap]
        else:
            private.extend("feat/" + n for n in TABLES)
        check_files([source / n for n in private] + raw)
        if not args.check_only:
            work.mkdir(parents=True, exist_ok=False)
            for name in private:
                dst = work / name
                dst.parent.mkdir(exist_ok=True)
                shutil.copyfile(source / name, dst)
    if args.check_only:
        print("All required input filenames found. Contents and schemas were not checked.")
        return
    cutoffs = read_cutoffs(work / "cutoffs.tsv")
    if args.stage == "features":
        for script in ("10_gene_universe.py", "11_static_features.py", "12_preprocess_timeaware.py",
                       "14_disease_annotations.py", "15_similarity.py"):
            run(script, data, work)
        for row in cutoffs:
            run("13_build_timefeatures.py", data, work, row["cutoff"], row["label"])
        run("16_extra_timefeatures.py", work)
        run("18_new_static.py", data, work, extra, depmap)
        run("18b_coessential.py", work, depmap)
        run("19_new_timefeatures.py", work, extra)
    check_files([work / "feat" / n for n in TABLES])
    run("20_cache_windows.py", work, "cache")
    cache = work / "cache"
    check_files([cache / f"{target}_{window}.npz" for target in ("new", "pair")
                 for window in (*LABELS[:-1], "NOWpred")])
    columns = (cache / "columns.txt").read_text(encoding="utf-8").splitlines()
    if len(set(columns)) != len(columns) or len(columns) != 276:
        raise SystemExit(f"Expected 276 distinct predictors. Found {len(columns)} columns. Check source versions.")
    (work / "preds").mkdir()
    (work / "analysis").mkdir()
    print(f"Completed 16 matrices with {len(columns)} predictors in {cache}")


if __name__ == "__main__":
    main()
