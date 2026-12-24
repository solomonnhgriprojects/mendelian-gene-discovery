"""omim_lib.py - parse OMIM API entries and find the first publication of a gene-phenotype connection.

OMIM text markup (API): citations '{12:Smith et al. (2005)}' or '{12,13:Smith et al. (2005, 2006)}'
(subject form) and '{12:Smith et al., 2005}' (parenthetical form); MIM links '{NNNNNN}'; allelic-variant links
'{NNNNNN.0001}'; other braces ('{dbSNP ...}', '{VAR ...}', '{GENBANK ...}', '{EC ...}').
"""
import re, json, glob, os, pickle

CIT = re.compile(r'\{(\d+(?:,\d+)*):([^{}]*)\}')
AVL = re.compile(r'\{(\d{6})\.(\d{4})\}')
MIML = re.compile(r'\{(\d{6})\}')
OTHERB = re.compile(r'\{(?:dbSNP|VAR|GENBANK|EC)[^{}]*\}')
YEAR = re.compile(r'(1[89]\d\d|20[0-3]\d)')


# ---------------------------------------------------------------- PubMed first-public dates
_MON = {m: i for i, m in enumerate(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])}


def _dec(s):
    try:
        y, m, d = str(s)[:10].split('/')
        return int(y) + (int(m) - 1) / 12 + (int(d) - 1) / 365
    except Exception:
        return float('nan')


def _epub(s):
    if not isinstance(s, str) or not s.strip():
        return float('nan')
    p = s.split()
    try:
        y = int(p[0])
    except Exception:
        return float('nan')
    m = _MON.get(p[1][:3].lower(), 0) if len(p) > 1 else 0
    d = int(p[2]) if len(p) > 2 and p[2].isdigit() else 1
    return y + m / 12 + (d - 1) / 365


def load_pmdates(work):
    """PMID -> first public availability (decimal year): min of PubMed sort/print date, Entrez date, e-pub date.
    Print dates that are only a year (sortpubdate YYYY/01/01) are not used as 1 January: the Entrez/e-pub date is
    used instead when it falls within that year or the next, otherwise mid-year."""
    import numpy as np
    import pandas as pd
    out = {}
    yo_pmids = None
    pdf = os.path.join(work, 'pubmed_pubdate.tsv')
    if os.path.exists(pdf):
        t = pd.read_csv(pdf, sep='\t')
        yo_pmids = set(t.pmid[t.pubdate.astype(str).str.fullmatch(r'\d{4}(\s*-\s*\d{4})?')].astype(int))
        # issue dates given as a range (e.g. '1985 May 30-Jun 5') can come with a 1 January placeholder sort date:
        # use the first day of the issue date instead of 1 January
        _mon = {m: i for i, m in enumerate(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'], 1)}
        issue_first = {}
        for _p, _s in zip(t.pmid, t.pubdate.astype(str)):
            _m = re.match(r'(\d{4})\s+([A-Za-z]{3})[a-z]*\s*(\d{1,2})?', _s)
            if _m and _mon.get(_m.group(2).lower(), 1) > 1:
                issue_first[int(_p)] = int(_m.group(1)) + (_mon[_m.group(2).lower()] - 1) / 12 + ((int(_m.group(3)) - 1) / 365 if _m.group(3) else 0)
    for f in ['pubmed_meta.tsv', 'pubmed_meta3.tsv']:
        f = os.path.join(work, f)
        if not os.path.exists(f):
            continue
        pm = pd.read_csv(f, sep='\t')
        sp = pm.sortpubdate.map(_dec)
        ez = pm.entrezdate.map(_dec)
        ep = pm.epubdate.map(_epub) if 'epubdate' in pm else pd.Series(np.nan, index=pm.index)
        if yo_pmids is not None:
            yearonly = pm.pmid.astype(int).isin(yo_pmids)
        else:
            yearonly = pm.sortpubdate.astype(str).str.slice(4, 10).eq('/01/01')
        y = np.floor(sp)
        alt = pd.concat([ez, ep], axis=1).min(axis=1)
        # an Entrez/e-pub date is informative if it is not itself a 1 January placeholder and lies near that year
        informative = alt.notna() & (alt >= y - 1) & (alt < y + 2) & ((alt - y).abs() > 1e-6)
        if yo_pmids is not None and issue_first:
            ph = pm.sortpubdate.astype(str).str.slice(4, 10).eq('/01/01') & pm.pmid.astype(int).isin(issue_first.keys())
            sp = sp.where(~ph, pm.pmid.astype(int).map(issue_first))
        full = pd.concat([sp, ez, ep], axis=1).min(axis=1)
        dd = full.where(~yearonly, np.where(informative, alt, y + 0.5))
        out.update(dict(zip(pm.pmid.astype(int), dd)))
    return out


def load_entries(paths):
    """Return dict mim -> compact entry."""
    out = {}
    for f in paths:
        try:
            d = json.load(open(f))
        except Exception:
            continue
        for item in d.get('omim', {}).get('entryList', []):
            e = item['entry']
            mim = str(e['mimNumber'])
            refs = {}
            for r in e.get('referenceList', []) or []:
                r = r['reference']
                src = r.get('source', '') or ''
                ys = YEAR.findall(src)
                refs[int(r['referenceNumber'])] = dict(pmid=r.get('pubmedID'), year=int(ys[-1]) if ys else None,
                                                       authors=r.get('authors', ''), title=r.get('title', ''), source=src)
            avs = []
            for a in e.get('allelicVariantList', []) or []:
                a = a['allelicVariant']
                avs.append(dict(number=a.get('number'), status=a.get('status'), name=a.get('name', ''),
                                mutations=a.get('mutations', ''), text=a.get('text', '') or ''))
            secs = {}
            for ts in e.get('textSectionList', []) or []:
                ts = ts['textSection']
                secs[ts['textSectionName']] = ts.get('textSectionContent', '') or ''
            out[mim] = dict(mim=mim, prefix=e.get('prefix'), status=e.get('status'),
                            title=(e.get('titles', {}) or {}).get('preferredTitle', ''),
                            alt=(e.get('titles', {}) or {}).get('alternativeTitles', ''),
                            sections=secs, refs=refs, avs=avs,
                            created=e.get('dateCreated'), updated=e.get('dateUpdated'),
                            creation=e.get('creationDate'))
    return out


# ---------------------------------------------------------------- tokenisation
ABBR = [('e.g.', 'e_g_'), ('i.e.', 'i_e_'), ('et al.', 'et_al_'), ('vs.', 'vs_'), ('approx.', 'approx_'),
        ('Dr.', 'Dr_'), ('Fig.', 'Fig_'), ('no.', 'no_'), ('No.', 'No_'), ('U.S.', 'US_'), ('St.', 'St_'), ('ca.', 'ca_')]


def tokenize(text):
    """Replace markup with placeholders; return (tokenised_text, citations list)."""
    cits = []

    def cit_sub(m):
        nums = [int(x) for x in m.group(1).split(',')]
        cits.append(dict(refs=nums, text=m.group(2), comma=bool(re.search(r',\s*(1[89]|20)\d\d\w?\s*$', m.group(2)))
                         and not re.search(r'\(', m.group(2))))
        return f' @C{len(cits) - 1}@ '
    t = OTHERB.sub(' [x] ', text)
    t = CIT.sub(cit_sub, t)
    t = AVL.sub(lambda m: f' @A{m.group(1)}.{m.group(2)}@ ', t)
    t = MIML.sub(lambda m: f' @M{m.group(1)}@ ', t)
    for a, b in ABBR:
        t = t.replace(a, b)
    return t, cits


def sentences(tok):
    out = []
    for para in re.split(r'\n\s*\n|<Subhead>', tok):
        para = para.strip()
        if not para:
            continue
        for s in re.split(r'(?<=[.!?])\s+(?=[A-Z@(\[])', para):
            s = s.strip()
            if s:
                out.append(s)
    return out


VERB = re.compile(r'\b(identified|found|detected|demonstrated|reported|described|showed|shown|observed|discovered|noted|'
                  r'confirmed|uncovered|documented|delineated|ascertained|characterized|characterised|presented|'
                  r'determined|established|implicated|recognized|recognised|revealed|provided evidence)\b', re.I)
VARIANT = re.compile(r'(mutation|variant|delet|duplicat|insertion|expansion|repeat|transloca|breakpoint|'
                     r'rearrangement|inversion|disrupt|truncat|frameshift|frame-shift|missense|nonsense|splice|splicing|'
                     r'homozyg|heterozyg|hemizyg|compound|de novo|mosaic|substitution|amino acid|codon|allele|alteration|'
                     r'lesion|loss-of-function|gain-of-function|copy number|microdeletion|microduplication|@A\d)', re.I)
NEG = re.compile(r"\b(no|not|did not|didn't|failed to|fail to|absence of|without|excluded|exclude|excluding|negative|"
                 r"ruled out|could not|unable to|none of|neither)\b", re.I)
STRUCT = re.compile(r'translocation|breakpoint|inversion|disrupt|microdeletion|microduplication|copy number|cytogenetic|'
                    r'deletion of (?:chromosome|\d)|contiguous|interstitial', re.I)
HEDGE = re.compile(r'\b(suggest|suggested|possibl|may|might|candidate|likely|putative|probabl|association|associated with an increased)\w*',
                   re.I)
CONNECT = re.compile(r'^[\s,;&]*(?:(?:and|or|as well as|also|independently|subsequently|later|then)[\s,;&]*)*$', re.I)
COORD = re.compile(r'\b(and|or|as well as)\b|&', re.I)
PREP_END = re.compile(r'(\bby|\bof|\bin|\bfrom|\bwith|\bto|\bas|\bthan|\bsee|e_g_|\bincluding|\bfor|\bunder|\bafter|'
                      r'\bbefore|\bfollowing|\bper|\bvia|\bon|\bat|\(|\bversus|\bvs_)[\s,]*$', re.I)
AGENT_END = re.compile(r'\bby[\s,]*$', re.I)
# passive construction whose grammatical subject is the variant: '... mutations in X were identified by'
PASSIVE = re.compile(r'(mutation|variant|deletion|duplication|insertion|expansion|repeat|substitution|alteration|@A\d)'
                     r'([^.;]{0,120}?)\b(were|was|have been|has been|had been|are|is)\s+(?:\w+\s+){0,2}'
                     r'(identified|found|detected|reported|described|demonstrated|observed|discovered)\s+(?:\w+\s+){0,4}by[\s,]*$', re.I)
PERSONS = re.compile(r'\b(who|whom|whose|patient|patients|family|families|kindred|kindreds|individual|individuals|proband|'
                     r'probands|case|cases|sibs|siblings|members|child|children|boy|girl|man|woman|pedigree)\b', re.I)


def nonobject_citations(sent):
    """indices of citations in a sentence that are not objects of a preposition ('reported by X')."""
    parts = re.split(r'(@C\d+@)', sent)
    out = []
    for i, p in enumerate(parts):
        if re.fullmatch(r'@C\d+@', p):
            pre = parts[i - 1] if i > 0 else ''
            if not PREP_END.search(pre) and not (COORD.search(pre) and CONNECT.match(pre) and out == [] and i > 1):
                out.append(int(p[2:-1]))
    return out


def discoverer_citations(sent):
    """Citations credited with reporting a variant in this sentence -> {citation index: 'subject'|'agent'}.

    A citation counts as the discoverer when it is the grammatical subject of a finding verb whose object is a
    variant ('Smith et al. (2005) identified a mutation ...'), when it is coordinated with such a subject
    ('Smith et al. (2005) and Jones et al. (2005) independently found ...'), or when it is the agent of a passive
    finding clause ('... mutations were identified by Smith et al. (2005)'). Citations that are objects of a
    preposition ('in the family reported by Smith (1960), Jones et al. (1999) identified ...') are not credited.
    """
    parts = re.split(r'(@C\d+@)', sent)
    idx = [i for i, p in enumerate(parts) if re.fullmatch(r'@C\d+@', p)]
    if not idx:
        return {}
    cs = [int(parts[pi][2:-1]) for pi in idx]
    pre = [parts[pi - 1] if pi - 1 >= 0 else '' for pi in idx]
    post = [parts[pi + 1] if pi + 1 < len(parts) else '' for pi in idx]

    def seg_ok(seg):
        mv = VERB.search(seg)
        if not mv:
            return False
        after = seg[mv.start():]
        mvar = VARIANT.search(after)
        if not mvar:
            return False
        if NEG.search(seg[:mv.start() + mvar.start()]):
            return False
        return True
    n = len(cs)
    ok = [seg_ok(post[k]) for k in range(n)]
    conn = [bool(CONNECT.match(post[k])) for k in range(n)]
    # object of a preposition (directly, or continuing a list of such objects)
    obj = [False] * n
    agent = [False] * n
    for k in range(n):
        mp = PASSIVE.search(pre[k])
        if mp and not NEG.search(pre[k]) and not PERSONS.search(mp.group(2)):
            agent[k] = True
        elif PREP_END.search(pre[k]):
            obj[k] = True
        elif k > 0 and CONNECT.match(pre[k]) and (obj[k - 1] or agent[k - 1]):
            if agent[k - 1]:
                agent[k] = True
            elif COORD.search(pre[k]) or not ok[k]:
                # 'reported by A and B as having ...' : B continues the object list even if a verb follows;
                # 'reported by A, B identified ...' : a bare comma followed by a finding verb starts a new clause
                obj[k] = True
    # a subject whose predicate is interrupted by a list of prepositional objects
    # ('Ng et al. (2004) sequenced ... the family reported by A and B and identified a mutation')
    for k in range(n):
        if not ok[k] and not obj[k] and not agent[k] and PREP_END.search(post[k]) and k + 1 < n and obj[k + 1]:
            ext, j = post[k], k + 1
            while j < n and obj[j]:
                ext += ' ' + post[j]
                j += 1
            ok[k] = seg_ok(ext)
    status = {}
    subj = [False] * n
    for k in range(n - 1, -1, -1):
        if obj[k]:
            continue
        if agent[k] or ok[k]:
            subj[k] = True
        elif conn[k] and k + 1 < n and subj[k + 1] and not obj[k + 1]:
            subj[k] = True
    for k in range(n):
        if subj[k]:
            status[cs[k]] = 'agent' if agent[k] else 'subject'
    return status
