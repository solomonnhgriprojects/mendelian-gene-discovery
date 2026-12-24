"""52_cohort_dossiers.py - readable dossiers for the cohort-first review.

For each table pair with at least one cohort paper that reported the gene earlier than the current pick
(WORK/cohort/cohort_matches.tsv from 51_cohort_first.py), write a dossier with: the OMIM phenotype (name, inheritance
from HPO annotations, opening of OMIM's description / clinical features), the current pick with the OMIM sentences that
cite it, OMIM sentences that cite any of the cohort papers, and the cohort papers' own report of the gene.

usage: python3 52_cohort_dossiers.py WORK OUTDIR OUTFILE.jsonl
"""
import sys, os, re, json, pickle
import numpy as np
import pandas as pd

WORK, OUT, OUTFILE = sys.argv[1], sys.argv[2], sys.argv[3]
E = pickle.load(open(os.path.join(WORK, 'omim_api.pkl'), 'rb'))
M = pd.read_csv(os.path.join(WORK, 'cohort', 'cohort_matches.tsv'), sep='\t', dtype={'omim': str})
T = pd.read_csv(os.path.join(WORK, 'final_pmid_table.tsv'), sep='\t', dtype={'omim': str, 'gene_mim': str})
T = T[T.geneid.notna()].copy(); T['geneid'] = T.geneid.astype(int)
TT = T.set_index(['omim', 'geneid'])
COHORT_DESC = {
    'Vissers2010_NatGenet': 'exome sequencing of 10 trios with unexplained intellectual disability',
    'Najmabadi2011_Nature': 'consanguineous Iranian families with autosomal recessive intellectual disability (one candidate gene per family)',
    'deLigt2012_NEJM': 'exome sequencing of 100 patients with severe intellectual disability (trios)',
    'Rauch2012_Lancet': 'exome sequencing of 51 trios with sporadic non-syndromic intellectual disability',
    'ORoak2012_Nature': 'exome sequencing of autism simplex families (de novo mutations)',
    'Sanders2012_Nature': 'exome sequencing of autism quartets (de novo mutations)',
    'Neale2012_Nature': 'exome sequencing of autism trios and case-control samples',
    'Epi4K2013_Nature': 'exome sequencing of 264 trios with epileptic encephalopathies (infantile spasms, Lennox-Gastaut)',
    'Gilissen2014_Nature': 'genome sequencing of 50 trios with severe intellectual disability',
    'Iossifov2014_Nature': 'exome sequencing of ~2,500 autism simplex families (de novo mutations)',
    'DeRubeis2014_Nature': 'exome sequencing of autism trios and case-control samples (TADA statistics)',
    'DDD2015_Nature': 'Deciphering Developmental Disorders: exome sequencing of 1,133 trios with severe undiagnosed developmental disorders',
    'Alazami2015_CellRep': 'Saudi consanguineous families with neurogenetic (mostly neurodevelopmental) disorders',
    'Hu2016_MolPsychiatry': 'families with X-linked intellectual disability (X-exome sequencing)',
    'Lelieveld2016_NatNeurosci': 'exome sequencing of 820 trios with intellectual disability plus meta-analysis',
    'DDD2017_Nature': 'Deciphering Developmental Disorders: 4,293 trios with severe developmental disorders',
    'Anazi2017_MolPsychiatry': 'Saudi patients/families with intellectual disability (exome sequencing)',
    'Monies2017_HumGenet': 'Saudi clinical exome sequencing of ~1,000 families with many different suspected Mendelian disorders',
    'Reuter2017_JAMAPsychiatry': 'consanguineous families with neurodevelopmental disorders / intellectual disability (Iran, Pakistan)',
    'Riazuddin2017_MolPsychiatry': 'consanguineous Pakistani families with autosomal recessive intellectual disability',
    'Harripaul2018_MolPsychiatry': 'consanguineous families with autosomal recessive intellectual disability (Pakistan, Iran)',
    'Heyne2018_NatGenet': 'meta-analysis of de novo variants in epilepsy and neurodevelopmental disorders',
    'Hu2019_MolPsychiatry': 'consanguineous Iranian families with autosomal recessive intellectual disability',
    'Coe2019_NatGenet': 'meta-analysis of de novo variants in 10,927 individuals with developmental delay and autism',
    'Satterstrom2020_Cell': 'exome sequencing of autism (35,584 samples; TADA statistics)',
    'Turro2020_Nature': 'NIHR BioResource genome sequencing of ~13,000 patients with many rare diseases',
    'Kaplanis2020_Nature': 'de novo variants in 31,058 trios with developmental disorders (DDD + GeneDx + Radboud)',
    'Wang2020_NatCommun': 'targeted sequencing of candidate genes in ~16,000 neurodevelopmental-disorder cases',
    'GE100K2021_NEJM': '100,000 Genomes Project pilot: genome sequencing in rare diseases',
    'Singh2022_Nature_SCHEMA': 'schizophrenia exome meta-analysis (24,248 cases)',
    'Fu2022_NatGenet': 'autism exome/genome analysis of 63,237 individuals (TADA statistics)',
    'Zhou2022_NatGenet': 'autism: de novo and inherited variants in 42,607 cases (SPARK and others)',
    'Martin2018_Science': 'recessive coding variation in DDD developmental-disorder patients',
    'Thaventhiran2020_Nature': 'genome sequencing of sporadic primary immunodeficiency patients',
    'Carss2017_AJHG': 'genome sequencing of patients with inherited retinal disease',
}
# inheritance per OMIM disease from HPO annotations
INH = {'HP:0000006': 'autosomal dominant', 'HP:0000007': 'autosomal recessive', 'HP:0001417': 'X-linked',
       'HP:0001419': 'X-linked recessive', 'HP:0001423': 'X-linked dominant', 'HP:0001427': 'mitochondrial',
       'HP:0003745': 'sporadic', 'HP:0001442': 'somatic mosaicism', 'HP:0001466': 'contiguous gene syndrome',
       'HP:0010982': 'polygenic', 'HP:0001426': 'multifactorial', 'HP:0003829': 'typified by incomplete penetrance'}
hp = pd.read_csv(os.path.join(OUT, 'data', 'phenotype.hpoa'), sep='\t', comment='#', dtype=str)
hp = hp[hp.database_id.str.startswith('OMIM:') & (hp.aspect == 'I')]
inh = hp.groupby('database_id').hpo_id.apply(lambda s: ', '.join(sorted({INH.get(x, x) for x in s}))).to_dict()


def sentences(text):
    t = re.sub(r'\bet al\.', 'et al\u00a7', text)
    t = re.sub(r'\b(e\.g|i\.e|cf|Dr|vs|approx)\.', lambda m: m.group(1) + '\u00b6', t)
    parts = re.split(r'(?<=[.;])\s+(?=[A-Z{<])|\n+', t)
    return [p.replace('\u00a7', '.').replace('\u00b6', '.').strip() for p in parts if p.strip()]


def entry_items(mim):
    e = E.get(str(mim))
    if not e:
        return None, []
    secs = e['sections']
    items = list(secs.items()) if isinstance(secs, dict) else list(secs)
    avs = e.get('avs') or []
    for av in (avs.values() if isinstance(avs, dict) else avs):
        if isinstance(av, dict):
            items.append((f"AV.{av.get('number', '')}", f"{av.get('name', '')} ({av.get('mutations', '')}): {av.get('text', '')}"))
    return e, items


def refnums(e, pmid):
    return [k for k, r in e['refs'].items() if r.get('pmid') == pmid]


def cite_sents(mim, pmid, maxn=3, maxlen=500):
    e, items = entry_items(mim)
    if not e:
        return []
    nums = refnums(e, pmid)
    if not nums:
        return []
    out = []
    pat = re.compile(r'\{(?:[\d,]*\b(?:' + '|'.join(str(n) for n in nums) + r')\b[\d,]*):')
    for name, txt in items:
        for s in sentences(txt):
            if pat.search(s):
                s2 = re.sub(r'\{[\d,]+:([^}]*)\}', r'\1', s)
                s2 = re.sub(r'\{(\d+)\}', r'MIM\1', s2)
                out.append(f'{"#" if e["prefix"] == "#" else "*"}{mim} {name}: {s2[:maxlen]}')
                if len(out) >= maxn:
                    return out
    return out


def opening(mim, n=600):
    e = E.get(str(mim))
    if not e:
        return ''
    secs = e['sections']
    d = dict(secs) if isinstance(secs, dict) else dict(secs)
    for k in ('description', 'text', 'clinicalFeatures'):
        if k in d and d[k].strip():
            s = re.sub(r'\{[\d,]+:([^}]*)\}', r'\1', d[k])
            s = re.sub(r'\{(\d+)\}', r'MIM\1', s)
            return re.sub(r'\s+', ' ', s)[:n]
    return ''


out = open(OUTFILE, 'w')
n = 0
for (P, gid), g in M.groupby(['omim', 'geneid']):
    r = TT.loc[(P, gid)]
    gm = str(r.gene_mim) if r.gene_mim == r.gene_mim else ''
    lines = [f'PAIR {P}|{gid}',
             f'Phenotype: #{P} {r["name"]}' + (' (provisional "?" link)' if str(r.provisional) == 'Y' else ''),
             f'  Inheritance (HPO annotation): {inh.get("OMIM:" + P, "not annotated")}',
             f'  OMIM description (opening): {opening(P)}',
             f'Gene: {r.gene} (NCBI GeneID {gid}); OMIM gene entry *{gm}',
             f'CURRENT PICK: {r.author_year} | PMID {int(r.pmid) if r.pmid == r.pmid else "none"} | first-public date {r.date:.2f} | how: {r.how} | confidence: {r.confidence}'
             + (f' | note: {r.note}' if isinstance(r.note, str) and r.note else '')]
    if r.pmid == r.pmid:
        cs = cite_sents(P, int(r.pmid), 2) + (cite_sents(gm, int(r.pmid), 2) if gm else [])
        for s in cs[:3]:
            lines.append('     ' + s)
    lines.append('')
    lines.append('EARLIER COHORT PAPERS THAT REPORTED THIS GENE (earliest first):')
    for i, c in enumerate(g.sort_values('cohort_date').itertuples(index=False), 1):
        lines.append(f'[C{i}] {c.label} | PMID {c.pmid_c} | first-public date {c.cohort_date:.2f} | cohort: {COHORT_DESC.get(c.label, c.label)}')
        lines.append(f'     reported as: evidence={c.evidence}; novelty (as the paper states)={c.novelty}; cases={c.n_cases}; inheritance={c.inheritance}')
        lines.append(f'     variants: {c.variants}')
        lines.append(f'     patient phenotype: {c.patient_phenotype}')
        if isinstance(c.note_c, str) and c.note_c:
            lines.append(f'     extraction note: {c.note_c}')
        lines.append(f'     HPO check of #{P} vs cohort phenotype class ({c.cohort_class}): compatible={c.pheno_compatible}')
        cs = cite_sents(P, int(c.pmid_c), 3) + (cite_sents(gm, int(c.pmid_c), 3) if gm else [])
        if cs:
            lines.append('     OMIM cites this cohort paper:')
            for s in cs[:4]:
                lines.append('       ' + s)
        else:
            lines.append('     (OMIM does not cite this paper in the phenotype or gene entry)')
    out.write(json.dumps({'id': f'{P}|{gid}', 'text': '\n'.join(lines)}) + '\n')
    n += 1
out.close()
print('cohort dossiers written:', n)
