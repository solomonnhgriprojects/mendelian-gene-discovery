"""45_dossiers.py - readable evidence dossiers for gene-phenotype pairs that need careful adjudication.

usage: python3 45_dossiers.py WORK OUTFILE [pairs.tsv]
  pairs.tsv (optional): columns pheno_mim, geneid  (default: all pairs with needs_review in WORK/discovery_flags.tsv)
Writes OUTFILE as JSONL, one dossier per pair: {"id", "pheno_mim", "geneid", "symbol", "text"}.

The dossier lists, earliest first, every publication that OMIM credits with a molecular finding for this gene and
phenotype (candidate statements found by 41_find_discovery.py) plus earlier publications that might have been missed
(cited near the gene in the phenotype entry, or near the phenotype in the gene entry, with variant/deletion/
translocation/cloning wording, or with the gene symbol in the title). For each publication: first-public date,
authors, title, journal, PMID, and the OMIM sentences that cite it.
"""
import sys, os, re, json, pickle
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omim_lib import load_pmdates, VARIANT

WORK, OUT = sys.argv[1], sys.argv[2]
E = pickle.load(open(os.path.join(WORK, 'omim_api.pkl'), 'rb'))
allc = pickle.load(open(os.path.join(WORK, 'discovery_candidates.pkl'), 'rb'))
auto = pd.read_csv(os.path.join(WORK, 'discovery_auto.tsv'), sep='\t', dtype={'pheno_mim': str})
flags = pd.read_csv(os.path.join(WORK, 'discovery_flags.tsv'), sep='\t', dtype={'pheno_mim': str})
pairs = pd.read_csv(os.path.join(WORK, 'pairs_all_flagged.tsv'), sep='\t', dtype={'pheno_mim': str, 'gene_mims': str})
pairs = pairs[pairs.excluded_reason.fillna('') == '']
pmdate = load_pmdates(WORK)
# PubMed titles/journals (for publications proposed by other methods but not cited in the OMIM entries)
_pmmeta = {}
for _f in ['pubmed_meta.tsv', 'pubmed_meta3.tsv']:
    _p = os.path.join(WORK, _f)
    if os.path.exists(_p):
        _t = pd.read_csv(_p, sep='\t', usecols=lambda c: c in ('pmid', 'journal', 'title', 'year'))
        for _r in _t.itertuples(index=False):
            _pmmeta[int(_r.pmid)] = (str(getattr(_r, 'title', '') or ''), str(getattr(_r, 'journal', '') or ''), getattr(_r, 'year', None))


def pm_info(pm):
    d = pmdate.get(pm, np.nan)
    if np.isnan(d):
        return None
    t, j, y = _pmmeta.get(pm, ('', '', None))
    return dict(pmid=pm, date=d, how='PubMed first-public date', authors='(see PubMed)', title=t, source=f'{j} {y}')


# Ehrhart et al. 2021 picks (optional): WORK/ehrhart_pairs.tsv with pheno_mim, geneid, pmid
EHR = {}
_ef = os.path.join(WORK, 'ehrhart_pairs.tsv')
if os.path.exists(_ef):
    for _r in pd.read_csv(_ef, sep='\t', dtype={'pheno_mim': str}).itertuples(index=False):
        if _r.pmid == _r.pmid:
            EHR.setdefault((_r.pheno_mim, int(_r.geneid)), []).append(int(_r.pmid))
if len(sys.argv) > 3:
    sel = pd.read_csv(sys.argv[3], sep='\t', dtype={'pheno_mim': str})
else:
    sel = flags[flags.needs_review]
sel = sel[['pheno_mim', 'geneid']].drop_duplicates()

FLAGCOLS = ['no_cand', 'weak', 'structural', 'hedged', 'nonkey', 'para_only', 'nonkey_earlier', 'src_disagree',
            'prev_disagree', 'old', 'earlier_title', 'single_entry']
CLONING = re.compile(r'positional cloning|cloned|isolated|candidate gene|identified the gene|identified a gene|'
                     r'cDNA|exon|sequencing|sequenced', re.I)
STRONGVAR = re.compile(r'mutation|deletion|duplication|insertion|expansion|frameshift|nonsense|missense|splice|truncat|'
                       r'de novo|substitution|homozygous|heterozygous|hemizygous|compound|AV\d{6}\.\d{4}', re.I)
MAPPINGW = re.compile(r'linkage|RFLP|segregation|localization|localisation|polymorphism|prenatal|carrier detection|'
                      r'mapped|mapping|lod score', re.I)
SKIP = {'animalModel', 'clinicalManagement', 'geneTherapy', 'evolution', 'geneFunction', 'biochemicalFeatures',
        'geneStructure', 'nomenclature', 'seeAlso'}
ABBR = [('e.g.', 'e_g_'), ('i.e.', 'i_e_'), ('et al.', 'et_al_'), ('vs.', 'vs_'), ('approx.', 'approx_'), ('Dr.', 'Dr_'),
        ('Fig.', 'Fig_'), ('no.', 'no_'), ('No.', 'No_'), ('U.S.', 'US_'), ('St.', 'St_'), ('ca.', 'ca_')]


def readable_sentences(text):
    """OMIM markup -> list of (sentence, [refnums]) with citations rendered as 'Smith et al. (2005)[r12]'."""
    t = re.sub(r'\{(?:dbSNP|VAR|GENBANK|EC)[^{}]*\}', '', text)
    t = re.sub(r'\{(\d+(?:,\d+)*):([^{}]*)\}', lambda m: m.group(2) + '[r' + m.group(1).replace(',', ',r') + ']', t)
    t = re.sub(r'\{(\d{6})\.(\d{4})\}', r'AV\1.\2', t)
    t = re.sub(r'\{(\d{6})\}', r'MIM\1', t)
    for a, b in ABBR:
        t = t.replace(a, b)
    out = []
    for para in re.split(r'\n\s*\n|<Subhead>', t):
        for s in re.split(r'(?<=[.!?])\s+(?=[A-Z(\[])', para.strip()):
            s = s.strip()
            if not s:
                continue
            for a, b in ABBR:
                s = s.replace(b, a)
            refs = [int(x) for grp in re.findall(r'\[r([\dr,]+)\]', s) for x in grp.replace('r', '').split(',') if x]
            out.append((re.sub(r'\s+', ' ', s), refs))
    return out


_cache = {}


def entry_sentences(mim):
    """[(where, sentence, refs)] for all relevant text of an entry (sections + allelic variants), cached."""
    if mim in _cache:
        return _cache[mim]
    e = E[mim]
    res = []
    for sec, txt in e['sections'].items():
        if sec in SKIP:
            continue
        for s, refs in readable_sentences(txt):
            res.append((sec, s, refs))
    for av in e['avs']:
        num = av['number']
        where = f"AV.{num:04d}" if isinstance(num, int) else 'AV'
        nm = (av.get('name') or '') + (' (' + av['mutations'] + ')' if av.get('mutations') else '')
        for s, refs in readable_sentences(av['text']):
            res.append((where + ' ' + nm[:80], s, refs))
    _cache[mim] = res
    return res


def ref_info(e, rn):
    r = e['refs'].get(rn)
    if not r:
        return None
    pm = int(r['pmid']) if r.get('pmid') else None
    d = pmdate.get(pm, np.nan) if pm else np.nan
    how = 'PubMed first-public date'
    if np.isnan(d) and r.get('year'):
        d, how = r['year'] + 0.5, 'OMIM year (mid-year)'
    au = r.get('authors', '') or ''
    au1 = au.split(',')[0].strip() + (' et al.' if au.count(',') >= 1 else '')
    return dict(pmid=pm, date=d, how=how, authors=au1, title=(r.get('title') or '').strip(), source=(r.get('source') or '').strip())


def pheno_terms(eP):
    out = set()
    if eP is None:
        return out
    for part in (eP['title'] + ';;' + (eP['alt'] or '')).split(';;'):
        bits = [b.strip() for b in part.split(';')]
        if bits and len(bits[0]) >= 5:
            out.add(bits[0].upper())
        for b in bits[1:]:
            if re.fullmatch(r'[A-Z0-9]{2,10}', b):
                out.add(b)
    return out


def pheno_heads(eP):
    """lower-case head phrases of the phenotype's names ('XX MALE, SRY-POSITIVE' -> 'xx male';
    'NIGHT BLINDNESS, CONGENITAL STATIONARY, TYPE 1A' -> 'night blindness')"""
    out = set()
    if eP is None:
        return out
    for part in (eP['title'] + ';;' + (eP['alt'] or '')).split(';;'):
        name = part.split(';')[0].strip()
        head = re.split(r',\s', name)[0]
        head = re.sub(r'\s+(TYPE\s+\w+|\d+[A-Z]?|[IVX]+)$', '', head).strip().lower()
        if len(head) >= 7 and head not in ('intellectual developmental disorder', 'developmental and epileptic encephalopathy'):
            out.add(head)
    return out


def gene_syms(gm, sym):
    s = {sym} if isinstance(sym, str) else set()
    e = E.get(gm)
    if e:
        for part in (e['title'] + ';' + (e['alt'] or '')).replace(';;', ';').split(';'):
            part = part.strip()
            if re.fullmatch(r'[A-Z0-9][A-Za-z0-9\-]{1,14}', part) and len(part) >= 3:
                s.add(part)
    return s


def has_sym(s, syms):
    return any(re.search(r'(?<![A-Za-z0-9])' + re.escape(x) + r'(?![A-Za-z0-9])', s) for x in syms)


GENERIC = set('''SYNDROME DISEASE DISORDER DISORDERS TYPE AUTOSOMAL RECESSIVE DOMINANT X-LINKED LINKED WITH WITHOUT AND
DEFICIENCY FAMILIAL CONGENITAL HEREDITARY INHERITED INTELLECTUAL DEVELOPMENTAL EARLY ONSET EARLY-ONSET LATE JUVENILE
INFANTILE PROGRESSIVE PRIMARY SEVERE COMBINED PARTIAL COMPLETE ISOLATED NONSYNDROMIC SYNDROMIC ASSOCIATED FEATURES
ABNORMALITIES MULTIPLE SUSCEPTIBILITY INCLUDED FORMERLY GROUP COMPLEMENTATION VARIANT'''.split())
TITLE_GENE = re.compile(r'\bgene\b|mutation|deletion|defect|cDNA|locus|variant|expansion|duplication|translocation', re.I)


def pheno_words(eP):
    if eP is None:
        return set()
    first = eP['title'].split(';')[0].upper()
    return {w for w in re.findall(r'[A-Z][A-Z\-]{4,}', first) if w not in GENERIC}


def title_pheno_gene(title, pw):
    if not pw or not title:
        return False
    up = title.upper()
    hits = sum(1 for w in pw if w in up)
    return hits >= min(2, len(pw)) and bool(TITLE_GENE.search(title))


out = open(OUT, 'w')
n = 0
for k in sel.itertuples(index=False):
    P, gid = str(k.pheno_mim), int(k.geneid)
    pr = pairs[(pairs.pheno_mim == P) & (pairs.geneid == gid)]
    if pr.empty:
        continue
    pr = pr.iloc[0]
    a = auto[(auto.pheno_mim == P) & (auto.geneid == gid)]
    a = a.iloc[0] if len(a) else None
    fl = flags[(flags.pheno_mim == P) & (flags.geneid == gid)]
    fl = fl.iloc[0] if len(fl) else None
    gms = str(pr.gene_mims).split(';') if isinstance(pr.gene_mims, str) else []
    eP = E.get(P)
    eGs = [(gm, E[gm]) for gm in gms if gm in E]
    syms = set()
    for gm in gms:
        syms |= gene_syms(gm, pr.symbol)
    pterms = pheno_terms(eP)
    pheads = pheno_heads(eP)
    others = pairs[(pairs.pheno_mim == P) & (pairs.geneid != gid)].symbol.dropna().unique().tolist()
    auto_date = a.date if a is not None and not np.isnan(a.date) else np.nan
    # look at least one year beyond the latest date proposed by any evidence source or by the earlier method
    _ds = [d for d in ([a.date, a.P_date, a.AV_date, a.G_date] if a is not None else []) + [pr.disc_date] if d == d]
    horizon = (max(_ds) + 1.0) if _ds else 9999

    # publications of interest, keyed by PMID (or authors+year)
    pubs = {}

    def add(e, rn, where, sentence, why, force=False):
        info = ref_info(e, rn)
        if info is None or np.isnan(info['date']) or (info['date'] > horizon and not force):
            return
        key = info['pmid'] or (info['authors'], round(info['date'], 1))
        p = pubs.setdefault(key, dict(info=info, cites=[], why=set()))
        p['why'].add(why)
        tag = ('#' + P if e['mim'] == P else '*' + e['mim']) + ' ' + where
        if len(p['cites']) < 2 and all(sentence != c[1] for c in p['cites']):
            p['cites'].append((tag, sentence))

    # (a) candidate statements from the automatic parser
    def _pm(v):
        try:
            return int(v)
        except (TypeError, ValueError):
            return None
    cand_refs = set()
    for c in allc.get((P, gid), []):
        e = eP if c['source'] == 'P_text' else None
        if e is None:
            for gm, eG in eGs:
                if c['refnum'] in eG['refs'] and (_pm(eG['refs'][c['refnum']].get('pmid')) == _pm(c['pmid']) or c['pmid'] is None):
                    e = eG
                    break
        if e is not None:
            cand_refs.add((e['mim'], c['refnum']))
    # (b) sentences of the phenotype entry that name the gene (or of the gene entry that name the phenotype)
    #     and cite a reference: candidate refs, variant/cloning wording, or gene symbol in the title
    if eP is not None:
        for where, s, refs in entry_sentences(P):
            g_here = has_sym(s, syms) or any(f'MIM{gm}' in s or f'AV{gm}.' in s for gm in gms)
            for rn in refs:
                if (P, rn) in cand_refs:
                    add(eP, rn, where, s, 'candidate', force=True)
                elif g_here and (VARIANT.search(s) or CLONING.search(s)):
                    add(eP, rn, where, s, 'mentions gene')
        for rn, ref in eP['refs'].items():
            if has_sym(ref.get('title') or '', syms):
                hit = [(w, s) for w, s, refs in entry_sentences(P) if rn in refs][:1]
                add(eP, rn, hit[0][0] if hit else 'reference list', hit[0][1] if hit else '(cited in entry; sentence not found)', 'gene in title')
    pw = pheno_words(eP)
    for gm, eG in eGs:
        for rn, ref in eG['refs'].items():
            if title_pheno_gene(ref.get('title') or '', pw):
                hit = [(w, s) for w, s, refs in entry_sentences(gm) if rn in refs][:1]
                add(eG, rn, hit[0][0] if hit else 'reference list', hit[0][1] if hit else '(cited in entry; sentence not found)',
                    'phenotype+gene words in title')
    for gm, eG in eGs:
        for where, s, refs in entry_sentences(gm):
            p_here = (f'MIM{P}' in s) or any(t in s.upper() for t in pterms if len(t) >= 5) or \
                     any(re.search(r'(?<![A-Za-z0-9])' + re.escape(t) + r'(?![A-Za-z0-9])', s) for t in pterms if len(t) < 5) or \
                     any(h in s.lower() for h in pheads)
            av_for_p = where.startswith('AV') and any(t in where.upper() for t in pterms)
            for rn in refs:
                if (gm, rn) in cand_refs:
                    add(eG, rn, where, s, 'candidate', force=True)
                elif (p_here or av_for_p) and (VARIANT.search(s) or CLONING.search(s)):
                    add(eG, rn, where, s, 'mentions phenotype')
    # publications proposed by other methods (earlier citation-overlap method; Ehrhart et al. 2021 dataset)
    ext = []
    if pr.disc_pmid == pr.disc_pmid:
        ext.append((int(pr.disc_pmid), 'earlier method pick'))
    for pm_e in EHR.get((P, gid), []):
        ext.append((pm_e, 'Ehrhart et al. 2021 pick'))
    for pm_x, why in ext:
        done = False
        for e in ([eP] if eP is not None else []) + [eG for gm, eG in eGs]:
            for rn, ref in e['refs'].items():
                if _pm(ref.get('pmid')) == pm_x:
                    hit = [(w, s) for w, s, refs in entry_sentences(e['mim']) if rn in refs][:1]
                    add(e, rn, hit[0][0] if hit else 'reference list', hit[0][1] if hit else '(cited in entry; sentence not found)',
                        why, force=True)
                    done = True
                    break
            if done:
                break
        if not done:
            info = pm_info(pm_x)
            if info is not None:
                p = pubs.setdefault(pm_x, dict(info=info, cites=[], why=set()))
                p['why'].add(why + ' (not cited in these OMIM entries)')
    items = sorted(pubs.values(), key=lambda p: p['info']['date'])
    # later candidate statements (after every source's earliest date + 1 year) add little: keep only the first 2
    late = [p for p in items if p['info']['date'] > horizon]
    if len(late) > 2:
        drop = {id(p) for p in late[2:]}
        items = [p for p in items if id(p) not in drop]
    # keep the 28 most relevant publications up to the automatic date (+ up to 4 after it)
    omitted = 0
    if len(items) > 32:
        ad = auto_date if not np.isnan(auto_date) else 9999

        def score(p):
            s = 3 * ('candidate' in p['why']) + 2 * bool({'gene in title', 'phenotype+gene words in title'} & p['why'])
            txt = ' '.join(c[1] for c in p['cites'])
            tags = ' '.join(c[0] for c in p['cites'])
            s += 2 * bool(STRONGVAR.search(txt)) + 1 * bool(CLONING.search(txt))
            s += 1 * bool(re.search(r'molecularGenetics|cytogenetics|genotypePhenotype|description|text| AV\.', tags))
            s -= 1 * bool(MAPPINGW.search(txt + ' ' + p['info']['title']))
            return s
        before = [p for p in items if p['info']['date'] <= ad]
        after = [p for p in items if p['info']['date'] > ad][:4]
        top = sorted(before, key=lambda p: (-score(p), p['info']['date']))[:28]
        omitted = len(before) - len(top)
        items = sorted(top, key=lambda p: p['info']['date']) + after

    L = []
    L.append(f"PAIR {P}|{gid}")
    L.append(f"Phenotype: #{P} {eP['title'] if eP else pr.pheno_title}" + ('' if eP else '  [phenotype entry text not available]'))
    gtxt = '; '.join(f"*{gm} {E[gm]['title'][:90]}" for gm in gms if gm in E) or ('*' + ';'.join(gms) + ' [gene entry text not available]')
    L.append(f"Gene: {pr.symbol} (NCBI GeneID {gid}); OMIM gene entry: {gtxt}")
    if others:
        L.append(f"Other genes listed for this phenotype entry: {', '.join(others[:15])}")
    if a is not None and not np.isnan(a.date):
        L.append(f"Automatic pick: {a.cite} -> first-public date {a.date:.2f} (PMID {int(a.pmid) if a.pmid == a.pmid and a.pmid else 'n/a'}; from {a.source}/{a.section})")
    else:
        L.append("Automatic pick: none")
    if pr.disc_date == pr.disc_date:
        L.append(f"Earlier citation-overlap method: {pr.disc_date:.2f} PMID {int(pr.disc_pmid) if pr.disc_pmid == pr.disc_pmid else 'n/a'} \"{str(pr.disc_title)[:150]}\"")
    if fl is not None:
        L.append('Flags: ' + ', '.join(c for c in FLAGCOLS if c in fl and bool(fl[c])))
    L.append('')
    L.append('PUBLICATIONS (earliest first):')
    if omitted:
        L.append(f"     (note: {omitted} less relevant publications dated before the automatic pick were omitted)")
    i = 0
    for p in items:
        if p is None:
            L.append(f"     ... {omitted} further publications from the intervening period omitted ...")
            continue
        i += 1
        inf = p['info']
        L.append(f"[{i}] {inf['date']:.2f} ({inf['how']}) | {inf['authors']} | \"{inf['title'][:220]}\" | {inf['source'][:60]} | PMID {inf['pmid']} | why listed: {', '.join(sorted(p['why']))}")
        for tag, s in p['cites']:
            L.append(f"     {tag}: {s[:480]}")
    text = '\n'.join(L)
    out.write(json.dumps(dict(id=f'{P}|{gid}', pheno_mim=P, geneid=gid, symbol=pr.symbol, text=text)) + '\n')
    n += 1
out.close()
print('dossiers written:', n)
