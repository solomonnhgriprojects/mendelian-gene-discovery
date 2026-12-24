#!/usr/bin/env bash
# 00_extract_large_files.sh - extract the human / OMIM-relevant subsets of the large downloads.
# Usage: bash 00_extract_large_files.sh <data_dir> <work_dir>
# Run before catalog construction.
set -euo pipefail
DATA="$1"; WORK="$2"
mkdir -p "$WORK"

# NCBI gene2pubmed -> human gene-publication links (GeneID, PMID)
zcat "$DATA/gene2pubmed.gz" | awk -F'\t' '$1=="9606"{print $2"\t"$3}' > "$WORK/gene2pubmed_human.tsv"

# BioGRID -> human-human physical interactions (EntrezA, EntrezB, PMID, source, system, throughput, author)
unzip -p "$DATA/BIOGRID-ORGANISM-LATEST.tab3.zip" 'BIOGRID-ORGANISM-Homo_sapiens-*.tab3.txt' | \
  awk -F'\t' 'NR>1 && $13=="physical" && $16=="9606" && $17=="9606" {split($15,a,":"); print $2"\t"$3"\t"a[2]"\t"a[1]"\t"$12"\t"$18"\t"$14}' \
  > "$WORK/biogrid_human_physical.tsv"

# ClinVar -> variants that carry an OMIM allelic-variant ID (VariationID, GeneID, symbol, PhenotypeIDS, origin, assembly, OtherIDs)
zcat "$DATA/clinvar_variant_summary.txt.gz" | grep -E 'OMIM:[0-9]{6}\.[0-9]{4}' | \
  awk -F'\t' 'BEGIN{OFS="\t"}{print $31,$4,$5,$13,$16,$17,$29}' > "$WORK/cv_omim_rows.tsv"

# ClinVar citations for those variants (VariationID, PMID, submitting organisation IDs; org 3 = OMIM)
cut -f1 "$WORK/cv_omim_rows.tsv" | sort -u > "$WORK/cv_omim_vids.txt"
awk -F'\t' 'NR==FNR{v[$1]=1;next} ($2 in v) && $5=="PubMed"{print $2"\t"$6"\t"$7}' \
  "$WORK/cv_omim_vids.txt" "$DATA/clinvar_var_citations.txt" > "$WORK/cv_omim_cit.tsv"
wc -l "$WORK"/gene2pubmed_human.tsv "$WORK"/biogrid_human_physical.tsv "$WORK"/cv_omim_rows.tsv "$WORK"/cv_omim_cit.tsv
