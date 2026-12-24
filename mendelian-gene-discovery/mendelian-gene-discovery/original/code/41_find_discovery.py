"""41_find_discovery.py - first publication of each OMIM gene-phenotype connection, from OMIM's own text.

For every OMIM # gene-phenotype pair (phenotype entry P, gene entry G) three kinds of evidence are collected:
  P_text : sentences of the phenotype entry (Molecular Genetics first; animal-model text excluded) that mention the
           gene and credit a citation with identifying a variant ('Smith et al. (2005) identified ... mutation in G')
  G_av   : allelic-variant records of G that refer to P, and the citations credited with reporting them
  G_text : sentences of the gene entry (Molecular Genetics) that refer to P and credit a citation with a variant
Each candidate citation is dated by its first public availability (PubMed entry / online / print date) when the
PubMed record is available, otherwise by the year printed in OMIM's reference (mid-year).
Output: WORK/discovery_candidates.pkl, WORK/discovery_auto.tsv
"""
import sys, os, re, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from omim_lib import tokenize, sentences, discoverer_citations, nonobject_citations, VERB, VARIANT, NEG, STRUCT, HEDGE, load_pmdates

DATA, WORK = sys.argv[1], sys.argv[2]
E = pickle.load(open(os.path.join(WORK, 'omim_api.pkl'), 'rb'))
pairs = pd.read_csv(os.path.join(WORK, 'pairs_all_flagged.tsv'), sep='\t', dtype={'pheno_mim': str, 'gene_mims': str})

# ---------------- PubMed first-public dates ----------------
pmdate = load_pmdates(WORK)
print('PubMed dates available for', len(pmdate), 'PMIDs')


def ref_date(entry, refnum):
    r = entry['refs'].get(refnum)
    if not r:
        return np.nan, None, None
    pmid = r.get('pmid')
    if pmid and int(pmid) in pmdate and not np.isnan(pmdate[int(pmid)]):
        return pmdate[int(pmid)], int(pmid), 'pubmed'
    if r.get('year'):
        return r['year'] + 0.5, (int(pmid) if pmid else None), 'omim_year'
    return np.nan, (int(pmid) if pmid else None), None


# ---------------- gene names ----------------
gi = pd.read_csv(os.path.join(DATA, 'Homo_sapiens.gene_info.gz'), sep='\t', dtype=str)
gi['GeneID'] = gi.GeneID.astype(int)
ncbi_sym = dict(zip(gi.GeneID, gi.Symbol))


def gene_symbols(gm, geneid):
    s = set()
    e = E.get(gm)
    if e:
        for part in (e['title'] + ';' + (e['alt'] or '')).replace(';;', ';').split(';'):
            part = part.strip()
            if re.fullmatch(r'[A-Z0-9][A-Za-z0-9\-]{1,14}', part):
                s.add(part)
    if geneid in ncbi_sym:
        s.add(ncbi_sym[geneid])
    return {x for x in s if len(x) >= 2}


def mentions_gene(text, gm, syms, ambiguous=frozenset()):
    """gene named by allelic-variant/MIM link or symbol; symbols that double as the phenotype's abbreviation
    (e.g. DMD, NF1) only count in the form 'DMD gene'."""
    if f'@A{gm}.' in text or f'@M{gm}@' in text:
        return True
    toks = set(re.findall(r'[A-Za-z0-9][A-Za-z0-9\-]*', text))
    if (syms - ambiguous) & toks:
        return True
    for a in ambiguous & toks:
        if re.search(r'\b' + re.escape(a) + r'\s+(gene|transcript|cDNA|exon|protein)', text):
            return True
    return False


def pheno_abbrevs(e):
    out = set()
    if e is None:
        return out
    for part in (e['title'] + ';;' + (e['alt'] or '')).split(';;'):
        for x in part.split(';')[1:]:
            x = x.strip().replace(', INCLUDED', '')
            if x:
                out.add(x)
    return out


CARRY = re.compile(r'^\s*(?:They|These authors|The authors|The same authors|Subsequently, they|'
                   r'(?:In|Among|By|Using|Through|Following|After)\b[^.;]{0,120}?,\s*(?:they|the authors|these authors))\b')

SKIP_SECTIONS = {'animalModel', 'clinicalManagement', 'geneTherapy', 'evolution'}
KEY_SECTIONS = {'molecularGenetics', 'text', 'description', 'cytogenetics', 'genotypePhenotypeCorrelations', 'heterogeneity'}
ORDER = ['molecularGenetics', 'text', 'description', 'heterogeneity', 'genotypePhenotypeCorrelations', 'cytogenetics',
         'clinicalFeatures', 'history', 'mapping', 'inheritance', 'biochemicalFeatures', 'pathogenesis', 'diagnosis',
         'populationGenetics', 'nomenclature', 'otherFeatures', 'geneFunction', 'cloning', 'geneStructure']


def scan_text(entry, text, section, source, sent_filter, para_filter=None, ctx=None):
    """Candidates from a text block. sent_filter(sentence)->bool ; para_filter(paragraph)->bool for carry-over.
    Candidates from sections other than KEY_SECTIONS / allelic variants are marked nonkey=True (e.g. 'Mapping':
    pre-cloning translocation or linkage reports that only point to a chromosome region).
    ctx (allelic-variant texts): dict(P=, phenos=set of phenotype MIMs, names=set of P names, default=bool).
    The phenotype under discussion is tracked through the text (sub-headings, sentences naming a phenotype MIM);
    a sentence that names no phenotype counts only while the current phenotype is P."""
    out = []
    tok, cits = tokenize(text)
    nonkey = (section not in KEY_SECTIONS) and not section.startswith('AV')
    cur = None if ctx is None else ('P' if ctx['default'] else None)
    for para in re.split(r'\n\s*\n|<Subhead>', tok):
        ss = [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z@(\[])', para.strip()) if s.strip()]
        if ctx is not None and len(ss) == 1 and len(para.strip()) < 150 and not re.search(r'[.!?]\s*$', para.strip()):
            # a sub-heading naming a phenotype
            head = para.strip().upper()
            cur = 'P' if any(n in head or head in n for n in ctx['names']) else 'other'
            continue
        prev_cits = None
        for s in ss:
            d = discoverer_citations(s)
            sent_hit = sent_filter(s)
            if ctx is not None:
                ms = set(re.findall(r'@M(\d{6})@', s)) & ctx['phenos']
                if ctx['P'] in ms:
                    cur = 'P'
                elif ms:
                    cur = 'other'
                    sent_hit = False
                else:
                    sent_hit = sent_hit and cur == 'P'
            relevant = sent_hit or (para_filter is not None and para_filter(para))
            if d and relevant:
                for c, strength in d.items():
                    for rn in cits[c]['refs']:
                        dt, pmid, how = ref_date(entry, rn)
                        out.append(dict(source=source, section=section, refnum=rn, pmid=pmid, date=dt, date_how=how,
                                        cite=cits[c]['text'], comma=cits[c]['comma'], sentence=s[:600],
                                        structural=bool(STRUCT.search(s)), hedged=bool(HEDGE.search(s)),
                                        nonkey=nonkey, para_only=not sent_hit, role=strength))
            # parenthetical (comma-form) citations attached to a statement about variants in the gene
            elif relevant and section in KEY_SECTIONS and VARIANT.search(s) and not NEG.search(s):
                for c in [int(x) for x in re.findall(r'@C(\d+)@', s)]:
                    if cits[c]['comma']:
                        for rn in cits[c]['refs']:
                            dt, pmid, how = ref_date(entry, rn)
                            out.append(dict(source=source, section=section, refnum=rn, pmid=pmid, date=dt, date_how=how,
                                            cite=cits[c]['text'], comma=True, sentence=s[:600], structural=bool(STRUCT.search(s)),
                                            hedged=bool(HEDGE.search(s)), weak=True, nonkey=nonkey, para_only=not sent_hit,
                                            role='parenthetical'))
            # carry-over: 'X et al. (2005) reported a family ... . They identified a mutation in G'
            if prev_cits and section in KEY_SECTIONS and CARRY.match(s) and VERB.search(s) and VARIANT.search(s) and not NEG.search(s) \
                    and not re.search(r'@C\d+@', s) and relevant:
                for c in prev_cits:
                    for rn in cits[c]['refs']:
                        dt, pmid, how = ref_date(entry, rn)
                        out.append(dict(source=source, section=section, refnum=rn, pmid=pmid, date=dt, date_how=how,
                                        cite=cits[c]['text'], comma=False, sentence=s[:600], structural=bool(STRUCT.search(s)),
                                        hedged=bool(HEDGE.search(s)), carry=True, nonkey=nonkey, para_only=not sent_hit,
                                        role='carry'))
            cs = [int(x) for x in re.findall(r'@C(\d+)@', s)]
            subj = [c for c in nonobject_citations(s) if not cits[c]['comma']]
            prev_cits = subj[:1] if (len(subj) == 1 and len([c for c in cs if not cits[c]['comma']]) <= 2) else None
    return out


def pheno_names(e):
    names = set()
    for part in (e['title'] + ';;' + (e['alt'] or '')).split(';;'):
        n = part.split(';')[0].strip().upper()
        n = re.sub(r',?\s*INCLUDED$', '', n)
        if len(n) >= 4:
            names.add(n)
            if n.endswith('S') and len(n) > 6:        # 'HEINZ BODY ANEMIAS' vs allelic-variant title 'HEINZ BODY ANEMIA'
                names.add(n[:-1])
    return names


rows, allc = [], {}
n_avail = 0
# phenotype MIM numbers (to tell phenotype links from gene links inside allelic-variant texts)
PHENO_MIMS = set(pairs.pheno_mim.astype(str)) | {m for m, e in E.items() if e.get('prefix') in ('#', '%', '')}
_m2g = os.path.join(DATA, 'mim2gene_medgen')
if os.path.exists(_m2g):
    _t = pd.read_csv(_m2g, sep='\t', dtype=str)
    PHENO_MIMS |= set(_t[_t['type'] == 'phenotype']['#MIM number'])
for r in pairs.itertuples(index=False):
    P = r.pheno_mim
    gms = str(r.gene_mims).split(';') if isinstance(r.gene_mims, str) and r.gene_mims not in ('', 'nan') else []
    eP = E.get(P)
    eGs = [E[g] for g in gms if g in E]
    key = (P, int(r.geneid))
    if eP is None and not eGs:
        continue
    n_avail += 1
    genes_in_P = pairs[pairs.pheno_mim == P].geneid.nunique()
    cands = []
    for gm in gms:
        syms = gene_symbols(gm, int(r.geneid))
        amb = frozenset(syms & pheno_abbrevs(eP))
        # (1) phenotype entry text
        if eP is not None:
            for sec in ORDER + [s for s in eP['sections'] if s not in ORDER]:
                if sec in SKIP_SECTIONS or sec not in eP['sections']:
                    continue
                sf = lambda s, gm=gm, syms=syms, amb=amb: mentions_gene(s, gm, syms, amb)
                # paragraph-level gene match only in key sections (Mapping/History paragraphs often discuss the
                # disease locus long before the gene was known)
                pf = (lambda p, gm=gm, syms=syms, amb=amb: mentions_gene(p, gm, syms, amb)) \
                    if (genes_in_P == 1 and sec in KEY_SECTIONS) else None
                cands += scan_text(eP, eP['sections'][sec], sec, 'P_text', sf, pf)
        eG = E.get(gm)
        if eG is not None:
            pn = pheno_names(eP) if eP is not None else set()
            # (2) allelic variants of G referring to P (only the parts of the text that discuss P)
            for av in eG['avs']:
                txt = av['text']
                name_hit = any(n and n in av['name'].upper() for n in pn) if pn else False
                if f'{{{P}}}' in txt or name_hit:
                    ctx = dict(P=P, phenos=PHENO_MIMS | {P}, names=pn | {P}, default=name_hit)
                    for c in scan_text(eG, txt, f"AV.{av['number']:04d}" if isinstance(av['number'], int) else 'AV', 'G_av',
                                       lambda s: True, ctx=ctx):
                        c['av_status'] = av['status']
                        cands.append(c)
            # (3) gene entry Molecular Genetics sentences that refer to P
            for sec in ['molecularGenetics', 'text', 'description', 'cytogenetics', 'genotypePhenotypeCorrelations']:
                if sec in eG['sections']:
                    cands += scan_text(eG, eG['sections'][sec], sec, 'G_text', lambda s, P=P: f'@M{P}@' in s)
    allc[key] = cands
    good = [c for c in cands if not np.isnan(c['date'])]
    def earliest(src=None, strong=True, key_only=False):
        x = [c for c in good if (src is None or c['source'] == src) and (not strong or not c.get('weak'))
             and (not key_only or not c.get('nonkey'))]
        return min(x, key=lambda c: (c['date'], c['refnum'])) if x else None
    # preference: strong evidence in key sections > strong evidence anywhere > parenthetical/weak evidence
    best = earliest(strong=True, key_only=True) or earliest(strong=True) or earliest(strong=False)
    eA, eB, eC = earliest('P_text'), earliest('G_av'), earliest('G_text')
    rows.append(dict(pheno_mim=P, geneid=int(r.geneid), symbol=r.symbol, n_cands=len(good),
                     have_P=eP is not None, have_G=bool(eGs),
                     date=best['date'] if best else np.nan, pmid=best['pmid'] if best else None,
                     cite=best['cite'] if best else '', source=best['source'] if best else '',
                     section=best['section'] if best else '', structural=best['structural'] if best else False,
                     hedged=best['hedged'] if best else False, date_how=best['date_how'] if best else '',
                     P_date=eA['date'] if eA else np.nan, AV_date=eB['date'] if eB else np.nan, G_date=eC['date'] if eC else np.nan,
                     prev_date=r.disc_date, excluded_reason=r.excluded_reason if isinstance(r.excluded_reason, str) else ''))
res = pd.DataFrame(rows)
pickle.dump(allc, open(os.path.join(WORK, 'discovery_candidates.pkl'), 'wb'))
res.to_csv(os.path.join(WORK, 'discovery_auto.tsv'), sep='\t', index=False)
print('pairs with at least one entry available:', n_avail, ' with a dated candidate:', res.date.notna().sum())
both = res[res.have_P & res.have_G]
print('pairs with both entries available:', len(both), ' dated:', both.date.notna().sum())
print(res.source.value_counts().to_dict())
