"""04_date_pairs.py - assign a discovery paper/date to every OMIM # gene-phenotype pair.

Candidate papers C = PubMed articles cited in BOTH the # phenotype entry and the * gene entry
(NCBI E-utilities link omim_pubmed_cited). Each paper is dated by its FIRST PUBLIC AVAILABILITY:
the earliest of the PubMed entry date, the electronic (online-ahead-of-print) date and the print date.
(This matches the clock used for feature cut-offs, which are PMID thresholds calibrated on PubMed
entry dates.) PMIDs are only chronological from ~1998 onward, so dates (not PMIDs) are used for ordering.

Evidence used to recognise the molecular discovery report among candidates:
  AVP : cited by OMIM (ClinVar organisation 3) for an OMIM allelic variant of the gene that lists this phenotype
  AV  : cited by OMIM for any OMIM allelic variant of the gene
  T   : title names the gene (official symbol / alias, case-sensitive; or official full name)
  MOL : title uses molecular-genetic wording (mutation, variant, deletion, exome, repeat expansion, ...),
        or uses the word 'gene' while naming the gene; mapping-only titles are excluded
  DEF : title names the gene together with 'deficiency' (e.g. 'TRAF3 deficiency in ...')
  OTHER: papers OMIM attaches only to allelic variants of OTHER phenotypes of the same gene
  ANI : title is about an animal / cell model without human context (excluded)
Tiers (first non-empty tier wins; earliest date within tier; tiers 1-5 require date >= 1978):
  1 [MOL & (AVP or ((T or AV) & not OTHER))]  or  [T & AVP]  or  [DEF & not OTHER]
  2 AVP   3 MOL & not OTHER   4 T & not OTHER   5 any non-animal & not OTHER   6 any
  7 (no shared candidates) earliest dated AVP citation
Output: pairs_dated.tsv
"""
import os, sys, re
import numpy as np
import pandas as pd

DATA, WORK = sys.argv[1], sys.argv[2]
MIN_YEAR = 1978

pairs = pd.read_csv(os.path.join(WORK, 'pairs_raw.tsv'), sep='\t', dtype={'pheno_mim': str, 'gene_mims': str})
pairs = pairs.drop_duplicates(['pheno_mim', 'geneid'])
pairs = pairs[pairs.prefix == '#'].copy()
print('pairs in # entries:', len(pairs))

# ---- gene names (symbols/aliases matched case-sensitively; full names case-insensitively) ----
gi = pd.read_csv(os.path.join(DATA, 'Homo_sapiens.gene_info.gz'), sep='\t', dtype=str)
gi['GeneID'] = gi['GeneID'].astype(int)
ent = pd.read_csv(os.path.join(WORK, 'omim_entries.tsv'), sep='\t', dtype=str).fillna('')
# disease abbreviations used in OMIM phenotype titles (e.g. 'ACH', 'ALS1') must not count as gene names
dis_abbr = set()
for t, p in zip(ent.title, ent.prefix):
    if p in ('#', '%') and ';' in t:
        for a in t.split(';')[1:]:
            dis_abbr.add(a.strip())
GREEK = {'α': 'alpha', 'β': 'beta', 'γ': 'gamma', 'δ': 'delta', 'ε': 'epsilon', 'κ': 'kappa', 'λ': 'lambda'}


def norm_name(s):
    """lower-case, Greek letters spelled out, hyphens/commas -> spaces, trailing roman numerals -> digits."""
    s = s.lower()
    for k, v in GREEK.items():
        s = s.replace(k, v)
    s = re.sub(r'[-,/()]', ' ', s)
    s = re.sub(r'\biii\b', '3', s); s = re.sub(r'\bii\b', '2', s); s = re.sub(r'\biv\b', '4', s)
    return ' ' + re.sub(r'\s+', ' ', s).strip() + ' '


alias, fullname = {}, {}
for g, s, sy, fn in zip(gi.GeneID, gi.Symbol, gi.Synonyms, gi.Full_name_from_nomenclature_authority):
    a = {s}
    if isinstance(sy, str) and sy != '-':
        a |= {x for x in sy.split('|') if x not in dis_abbr}
    alias[g] = {x for x in a if len(x) >= 3}
    names = set()
    if isinstance(fn, str) and fn != '-' and len(fn) >= 8:
        n = norm_name(fn)
        names.add(n)
        if re.search(r' 1 $', n) and len(n.split()) >= 3:
            names.add(n[:-3] + ' ')          # 'beta ureidopropionase 1' -> 'beta ureidopropionase'
    fullname[g] = names

# ---- citations and PubMed metadata ----
cited = pd.read_csv(os.path.join(WORK, 'omim_cited.tsv'), sep='\t', dtype={'mim': str})
cit = cited.groupby('mim')['pmid'].apply(lambda s: set(s.astype(int))).to_dict()
pm = pd.read_csv(os.path.join(WORK, 'pubmed_meta.tsv'), sep='\t')


def to_decimal(s):
    try:
        y, m, d = s[:10].split('/')
        return int(y) + (int(m) - 1) / 12 + (int(d) - 1) / 365
    except Exception:
        return np.nan


MONTHS = {m: i for i, m in enumerate(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])}


def epub_decimal(s):
    """PubMed epubdate strings look like '2005 Nov 27', '2019 Dec', '2020'."""
    if not isinstance(s, str) or not s.strip():
        return np.nan
    p = s.strip().split()
    try:
        y = int(p[0])
    except Exception:
        return np.nan
    m = MONTHS.get(p[1][:3].lower(), 0) if len(p) > 1 else 0
    d = int(p[2]) if len(p) > 2 and p[2].isdigit() else 1
    return y + m / 12 + (d - 1) / 365


pm['date_print'] = pm.sortpubdate.astype(str).map(to_decimal)
pm['date_entrez'] = pm.entrezdate.astype(str).map(to_decimal)
pm['date_epub'] = pm.epubdate.map(epub_decimal) if 'epubdate' in pm.columns else np.nan
pm['date'] = pm[['date_print', 'date_entrez', 'date_epub']].min(axis=1)
print('papers whose first public date precedes the print date by >30 days:',
      int((pm.date_print - pm.date > 30 / 365).sum()), 'of', len(pm))
pm_date = dict(zip(pm.pmid, pm.date))
pm_print = dict(zip(pm.pmid, pm.date_print))
pm_title = dict(zip(pm.pmid, pm.title.fillna('')))

# ---- OMIM allelic variants (ClinVar mirror), OMIM's own citations (org 3) ----
cv = pd.read_csv(os.path.join(WORK, 'cv_omim_rows.tsv'), sep='\t', header=None, dtype=str,
                 names=['vid', 'geneid', 'symbol', 'phenoids', 'origin', 'assembly', 'otherids']).drop_duplicates('vid')
cc = pd.read_csv(os.path.join(WORK, 'cv_omim_cit.tsv'), sep='\t', header=None, dtype=str, names=['vid', 'pmid', 'orgs'])
cc = cc[cc.orgs.fillna('').str.split(',').apply(lambda l: '3' in l)]
vcit = cc.groupby('vid')['pmid'].apply(lambda s: set(int(x) for x in s if x.isdigit())).to_dict()
rx_av = re.compile(r'OMIM:(\d{6})\.\d{4}')
rx_ph = re.compile(r'OMIM:(\d{6})(?![\.\d])')
av_by_gene, av_by_pair, av_origin = {}, {}, {}
for r in cv.itertuples(index=False):
    gms = set(rx_av.findall(r.otherids))
    phs = set(rx_ph.findall(r.phenoids if isinstance(r.phenoids, str) else ''))
    p = vcit.get(r.vid, set())
    for gm in gms:
        av_by_gene.setdefault(gm, set()).update(p)
        for ph in phs:
            av_by_pair.setdefault((gm, ph), set()).update(p)
            av_origin.setdefault((gm, ph), []).append(str(r.origin))

MOL = re.compile(r'mutat|variant|deletion|duplication|sequenc|exome|truncat|missense|nonsense|frameshift|splic|'
                 r'loss[- ]of[- ]function|gain[- ]of[- ]function|de novo|germline|biallelic|bi-allelic|homozygous|'
                 r'heterozygous|repeat|expansion|insertion|microdeletion|rearrangement|haploinsufficien|'
                 r'\bmutant\b|substitution', re.I)
GENEWORD = re.compile(r'\bgene\b', re.I)
DEF = re.compile(r'deficien', re.I)
MAP = re.compile(r'linkage|linked to|locali[sz]|maps? to|mapping|mapped|assign|chromosom|\blocus\b|\bloci\b|'
                 r'\b\d{1,2}[pq]\d', re.I)
ANI = re.compile(r'\bmice\b|\bmouse\b|murine|\brats?\b|zebrafish|drosophila|yeast|knockout|knock-in|transgenic|'
                 r'xenopus|elegans|\bdogs?\b|canine|bovine|cattle|\bpigs?\b|porcine|chicken|\bfly\b|\bflies\b|'
                 r'\bin vitro\b|cell line|targeted (disruption|inactivation|deletion|mutagenesis)', re.I)
HUMAN = re.compile(r'\bhuman\b|patient|syndrome|disease|disorder|famil|individual|child|infant|\bboys?\b|'
                   r'\bgirls?\b|\bwomen\b|\bmen\b|\bsibs?\b|siblings|kindred|pedigree|\bcases?\b', re.I)
TOK = re.compile(r'[A-Za-z0-9][A-Za-z0-9\-]*')

# OMIM AV citations attributable to each (gene MIM) -> {pheno: set(pmid)} for "other phenotype" detection
av_pairs_by_gene = {}
for (gm, ph), s in av_by_pair.items():
    av_pairs_by_gene.setdefault(gm, {})[ph] = s


def names_gene(t, g):
    if not t:
        return False
    toks = set(TOK.findall(t))
    toks |= {x.split('-')[0] for x in toks if '-' in x}
    if alias.get(g, set()) & toks:
        return True
    tl = norm_name(t)
    return any(n in tl for n in fullname.get(g, ()))


out = []
for r in pairs.itertuples(index=False):
    g = int(r.geneid)
    gms = str(r.gene_mims).split(';') if isinstance(r.gene_mims, str) and r.gene_mims not in ('', 'nan') else []
    pc = cit.get(r.pheno_mim, set())
    gc = set()
    for m in gms:
        gc |= cit.get(m, set())
    C = [p for p in (pc & gc) if not np.isnan(pm_date.get(p, np.nan))]
    C.sort(key=lambda p: (pm_date[p], p))
    AVP, AV, OTHER, origins = set(), set(), set(), []
    for m in gms:
        AVP |= av_by_pair.get((m, r.pheno_mim), set())
        AV |= av_by_gene.get(m, set())
        origins += av_origin.get((m, r.pheno_mim), [])
        for ph, s in av_pairs_by_gene.get(m, {}).items():
            if ph != r.pheno_mim:
                OTHER |= s
    OTHER -= AVP          # papers that OMIM attaches only to OTHER phenotypes of this gene
    info = {p: (pm_title.get(p, '') or '') for p in C}
    is_ani = {p: bool(ANI.search(info[p])) and not HUMAN.search(info[p]) for p in C}
    is_t = {p: names_gene(info[p], g) and not is_ani[p] for p in C}
    is_mol = {}
    is_def = {}
    for p in C:
        t = info[p]
        strong = bool(MOL.search(t))
        geneword = bool(GENEWORD.search(t)) and is_t[p]
        mapping_only = bool(MAP.search(t)) and not strong
        is_mol[p] = (strong or geneword) and not mapping_only and not is_ani[p]
        is_def[p] = is_t[p] and bool(DEF.search(t))
    modern = [p for p in C if pm_date[p] >= MIN_YEAR]
    tier1 = [p for p in modern if (is_mol[p] and ((p in AVP) or ((is_t[p] or p in AV) and p not in OTHER)))
             or (is_t[p] and p in AVP) or (is_def[p] and p not in OTHER)]
    tiers = [
        ('1_molecular', tier1),
        ('2_AVP', [p for p in modern if p in AVP and not is_ani[p]]),
        ('3_MOL', [p for p in modern if is_mol[p] and p not in OTHER]),
        ('4_named', [p for p in modern if is_t[p] and p not in OTHER]),
        ('5_any_modern', [p for p in modern if not is_ani[p] and p not in OTHER]),
        ('6_any', C),
    ]
    choice, rule = None, ''
    for name, lst in tiers:
        if lst:
            choice, rule = lst[0], name
            break
    if choice is None:
        dated = sorted([p for p in AVP if not np.isnan(pm_date.get(p, np.nan))], key=lambda p: (pm_date[p], p))
        if dated:
            choice, rule = dated[0], '7_AVP_only'
    out.append(dict(pheno_mim=r.pheno_mim, geneid=g, n_candidates=len(C), n_avp=len(AVP), disc_pmid=choice,
                    disc_rule=rule, disc_date=pm_date.get(choice, np.nan) if choice else np.nan,
                    disc_date_print=pm_print.get(choice, np.nan) if choice else np.nan,
                    disc_title=pm_title.get(choice, '') if choice else '',
                    naive_pmid=C[0] if C else None, naive_date=pm_date.get(C[0], np.nan) if C else np.nan,
                    av_origins=';'.join(sorted(set(origins)))))
res = pd.DataFrame(out)
keep = ['pheno_mim', 'geneid', 'symbol', 'gene_type', 'gene_mims', 'pheno_title', 'comment', 'source',
        'susceptibility', 'nondisease', 'provisional', 'modifier', 'qtl', 'somatic_flag']
dated = pairs[keep].merge(res, on=['pheno_mim', 'geneid'], how='left')
dated['disc_year'] = np.floor(dated.disc_date)
dated.to_csv(os.path.join(WORK, 'pairs_dated.tsv'), sep='\t', index=False)
print(dated.disc_rule.value_counts(dropna=False).to_string())
print('dated pairs:', dated.disc_date.notna().sum(), 'of', len(dated))
