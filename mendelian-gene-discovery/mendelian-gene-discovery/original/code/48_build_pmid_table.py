"""48_build_pmid_table.py - the first-publication table (OMIM # phenotype x gene -> PMID of first report).

Inputs (WORK): pairs_all_flagged.tsv, discovery_auto.tsv, discovery_flags.tsv, omim_api.pkl, pubmed_meta*.tsv,
               ehrhart_pairs.tsv, manual_exclusions.tsv, adj/decisions.tsv
       (ADJ):  manual_corrections.tsv
Output: WORK/final_pmid_table.tsv, WORK/final_pmid_excluded.tsv
"""
import sys, os, re, pickle, json, glob
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omim_lib import load_pmdates

WORK, ADJ = sys.argv[1], sys.argv[2]
E = pickle.load(open(os.path.join(WORK, 'omim_api.pkl'), 'rb'))
pairs = pd.read_csv(os.path.join(WORK, 'pairs_all_flagged.tsv'), sep='\t', dtype={'pheno_mim': str, 'gene_mims': str})
auto = pd.read_csv(os.path.join(WORK, 'discovery_auto.tsv'), sep='\t', dtype={'pheno_mim': str})
flags = pd.read_csv(os.path.join(WORK, 'discovery_flags.tsv'), sep='\t', dtype={'pheno_mim': str})
dec = pd.read_csv(os.path.join(WORK, 'adj', 'decisions.tsv'), sep='\t', dtype={'pheno_mim': str})
corr = pd.read_csv(os.path.join(ADJ, 'manual_corrections.tsv'), sep='\t', dtype={'pheno_mim': str})
mex = pd.read_csv(os.path.join(WORK, 'manual_exclusions.tsv'), sep='\t', dtype={'pheno_mim': str})
eh = pd.read_csv(os.path.join(WORK, 'ehrhart_pairs.tsv'), sep='\t', dtype={'pheno_mim': str})
pmdate = load_pmdates(WORK)
meta = {}
for f in ['pubmed_meta.tsv', 'pubmed_meta3.tsv']:
    t = pd.read_csv(os.path.join(WORK, f), sep='\t')
    for r in t.itertuples(index=False):
        meta[int(r.pmid)] = (str(r.title) if r.title == r.title else '', str(r.journal) if r.journal == r.journal else '')

EHR = eh.groupby(['pheno_mim', 'geneid']).pmid.apply(lambda s: sorted(set(int(x) for x in s))).to_dict()
A = auto.set_index(['pheno_mim', 'geneid'])
F = flags.set_index(['pheno_mim', 'geneid'])
DEC = dec.set_index(['pheno_mim', 'geneid'])
COR = corr.set_index(['pheno_mim', 'geneid'])
# corrections entered by the investigator (highest priority)
_uf = os.path.join(ADJ, 'user_corrections.tsv')
USR = pd.read_csv(_uf, sep='\t', dtype={'pheno_mim': str, 'pmid': str}) if os.path.exists(_uf) else pd.DataFrame(columns=['pheno_mim', 'gene', 'pmid', 'status', 'note'])
USR['gene'] = USR['gene'].astype(str)
USRD = {(r.pheno_mim, r.gene): r for r in USR.itertuples(index=False)}
# simultaneous reports (same-issue rule): papers on the same discovery printed back-to-back in the same journal
# issue are simultaneous; the paper printed first is listed (adjudication/simultaneous_corrections.tsv, from 71_simultaneous.py
# + review). adjudication/simultaneous_groups.tsv lists all simultaneous qualifying reports per pair (shown in a column).
_sf = os.path.join(ADJ, 'simultaneous_corrections.tsv')
SIMC = {(r.pheno_mim, r.gene): r for r in pd.read_csv(_sf, sep='\t', dtype={'pheno_mim': str}).itertuples(index=False)} if os.path.exists(_sf) else {}
_sg = os.path.join(ADJ, 'simultaneous_groups.tsv')
SIMG = {(r.pheno_mim, r.gene): set(int(x) for x in str(r.pmids).split(';') if x.strip().isdigit())
        for r in pd.read_csv(_sg, sep='\t', dtype={'pheno_mim': str, 'pmids': str}).itertuples(index=False)} if os.path.exists(_sg) else {}
# decisions prompted by the comparison with the authors' earlier manual compilation (OMIM19.xlsx; adjudication/omim19/)
_of = os.path.join(ADJ, 'omim19', 'omim19_decisions.tsv')
O19 = {}
if os.path.exists(_of):
    for _r in pd.read_csv(_of, sep='\t', dtype={'pheno_mim': str}).itertuples(index=False):
        if _r.action == 'change':
            O19[(_r.pheno_mim, int(_r.geneid))] = _r
_af = os.path.join(ADJ, 'omim19', 'added_pairs.tsv')
ADDED = pd.read_csv(_af, sep='\t', dtype={'pheno_mim': str, 'gene_mim': str, 'simultaneous': str}) if os.path.exists(_af) else None
ENT = pd.read_csv(os.path.join(WORK, 'omim_entries.tsv'), sep='\t', dtype=str).fillna('')
ENT_TITLE = dict(zip(ENT.mim, ENT.title))
# cohort-first review decisions (adjudication/cohort/*.jsonl; reviewed with the supplementary methods)
COH = {}
for _f in sorted(glob.glob(os.path.join(ADJ, 'cohort', '*.jsonl'))):
    for _l in open(_f):
        _l = _l.strip()
        if _l:
            _d = json.loads(_l)
            _P, _g = _d['id'].split('|')
            COH[(_P, int(_g))] = _d
_cg = os.path.join(WORK, 'cohort', 'cohort_genes_all.tsv')
COH_DATE, COH_LABEL = {}, {}
if os.path.exists(_cg):
    for _r in pd.read_csv(_cg, sep='\t', usecols=['label', 'pmid', 'cohort_date']).drop_duplicates('pmid').itertuples(index=False):
        COH_DATE[int(_r.pmid)] = float(_r.cohort_date); COH_LABEL[int(_r.pmid)] = _r.label
COHORT_AU = {'Vissers2010_NatGenet': 'Vissers et al. 2010', 'Najmabadi2011_Nature': 'Najmabadi et al. 2011', 'deLigt2012_NEJM': 'de Ligt et al. 2012',
             'Rauch2012_Lancet': 'Rauch et al. 2012', 'ORoak2012_Nature': "O'Roak et al. 2012", 'Sanders2012_Nature': 'Sanders et al. 2012',
             'Neale2012_Nature': 'Neale et al. 2012', 'Epi4K2013_Nature': 'Epi4K Consortium & EPGP 2013', 'Gilissen2014_Nature': 'Gilissen et al. 2014',
             'Iossifov2014_Nature': 'Iossifov et al. 2014', 'DeRubeis2014_Nature': 'De Rubeis et al. 2014',
             'DDD2015_Nature': 'Deciphering Developmental Disorders Study 2015', 'Alazami2015_CellRep': 'Alazami et al. 2015',
             'Hu2016_MolPsychiatry': 'Hu et al. 2016', 'Lelieveld2016_NatNeurosci': 'Lelieveld et al. 2016',
             'DDD2017_Nature': 'Deciphering Developmental Disorders Study 2017', 'Anazi2017_MolPsychiatry': 'Anazi et al. 2017',
             'Monies2017_HumGenet': 'Monies et al. 2017', 'Reuter2017_JAMAPsychiatry': 'Reuter et al. 2017',
             'Riazuddin2017_MolPsychiatry': 'Riazuddin et al. 2017', 'Harripaul2018_MolPsychiatry': 'Harripaul et al. 2018',
             'Heyne2018_NatGenet': 'Heyne et al. 2018', 'Hu2019_MolPsychiatry': 'Hu et al. 2019', 'Coe2019_NatGenet': 'Coe et al. 2019',
             'Satterstrom2020_Cell': 'Satterstrom et al. 2020', 'Turro2020_Nature': 'Turro et al. 2020', 'Kaplanis2020_Nature': 'Kaplanis et al. 2020',
             'Wang2020_NatCommun': 'Wang et al. 2020', 'GE100K2021_NEJM': '100,000 Genomes Project Pilot Investigators 2021',
             'Singh2022_Nature_SCHEMA': 'Singh et al. 2022', 'Fu2022_NatGenet': 'Fu et al. 2022', 'Zhou2022_NatGenet': 'Zhou et al. 2022',
             'Martin2018_Science': 'Martin et al. 2018', 'Thaventhiran2020_Nature': 'Thaventhiran et al. 2020', 'Carss2017_AJHG': 'Carss et al. 2017'}


# titles/journals for PMIDs that are not in the local PubMed extract (verified on PubMed)
EXTRA_META = {
    24896178: ('Genome sequencing identifies major causes of severe intellectual disability.', 'Nature 511: 344-347, 2014.'),
    30559488: ('Neurodevelopmental disease genes implicated by de novo mutation and copy number variation morbidity.', 'Nat Genet 51: 106-116, 2019.'),
    31981491: ('Large-scale exome sequencing study implicates both developmental and functional changes in the neurobiology of autism.', 'Cell 180: 568-584, 2020.'),
    32581362: ('Whole-genome sequencing of patients with rare diseases in a national health system.', 'Nature 583: 96-102, 2020.'),
    33057194: ('Evidence for 28 genetic disorders discovered by combining healthcare and research data.', 'Nature 586: 757-762, 2020.'),
    33004838: ('Large-scale targeted sequencing identifies risk genes for neurodevelopmental disorders.', 'Nat Commun 11: 4932, 2020.'),
    34758253: ('100,000 Genomes Pilot on rare-disease diagnosis in health care - preliminary report.', 'N Engl J Med 385: 1868-1880, 2021.'),
    35396579: ('Rare coding variants in ten genes confer substantial risk for schizophrenia.', 'Nature 604: 509-516, 2022.'),
    35982160: ('Rare coding variation provides insight into the genetic architecture and phenotypic context of autism.', 'Nat Genet 54: 1320-1331, 2022.'),
    35982159: ('Integrating de novo and inherited variants in 42,607 autism cases identifies mutations in new moderate-risk genes.', 'Nat Genet 54: 1305-1319, 2022.'),
    9354785: ('Mutation in GLI3 in postaxial polydactyly type A.', 'Nat Genet 17: 269-271, 1997.'),
    9307272: ('Germ-line mutation of the hMSH6/GTBP gene in an atypical hereditary nonpolyposis colorectal cancer kindred.', 'Cancer Res 57: 3920-3923, 1997.'),
    2958938: ('Alpha 2-antiplasmin Enschede: alanine insertion and abolition of plasmin inhibitory activity.', 'Science 238: 209-211, 1987.'),
    1684505: ('Identification of a missense mutation in an adult-onset patient with glycogenosis type II expressing only one allele.', 'DNA Cell Biol 10: 681-687, 1991.'),
    10092831: ('Deficiency of human complement protein C4 due to identical frameshift mutations in the C4A and C4B genes.', 'J Immunol 162: 3687-3693, 1999.'),
    7974339: ('Homozygous protein S deficiency due to a one base pair deletion that leads to a stop codon in exon III of the protein S gene.', 'Thromb Haemost 71: 723-726, 1994.'),
}
# first author / first public date for investigator-supplied PMIDs that are not in the local PubMed extract or OMIM's reference lists
EXTRA_AUTHOR = {7974339: 'Gomez et al. 1994', 10092831: 'Lokki et al. 1999'}
EXTRA_DATE = {7974339: 1994 + 5 / 12,   # Thromb Haemost 71(6), June 1994 (PubMed record not downloaded)
              10092831: 1999 + 2 / 12 + 14 / 365}   # J Immunol 162(6), 15 Mar 1999


def ref_lookup(pmid, mims):
    """first author + year, title, journal for a PMID from the OMIM reference lists (else PubMed meta)."""
    for m in mims:
        e = E.get(m)
        if not e:
            continue
        for r in e['refs'].values():
            try:
                if r.get('pmid') and int(r['pmid']) == int(pmid):
                    au = (r.get('authors') or '').split(',')[0].strip()
                    n_au = (r.get('authors') or '').count(',')
                    yr = r.get('year')
                    # OMIM's 'year' can be the year of a later erratum or retraction note; take the year that ends the
                    # main citation (the text before 'Note:') instead
                    _main = re.split(r'\s+Note:', (r.get('source') or ''))[0]
                    _yrs = re.findall(r'(?<!\d)(1[89]\d\d|20\d\d)(?!\d)', _main)
                    if _yrs:
                        yr = _yrs[-1]
                    return (f"{au}{' et al.' if n_au > 1 else ''} {yr or ''}".strip(), (r.get('title') or '').strip(),
                            (r.get('source') or '').strip())
            except (TypeError, ValueError):
                continue
    t, j = meta.get(int(pmid), EXTRA_META.get(int(pmid), ('', '')))
    return ('', t, j)


def ym(d):
    if d is None or d != d:
        return ''
    # decimal dates are y + (month - 1) / 12 + (day - 1) / 365, so the month is the floor (rounding would move
    # dates from the second half of a month into the next month)
    y = int(np.floor(d)); m = int(np.floor((d - y) * 12 + 1e-9)) + 1
    m = min(max(m, 1), 12)
    return f'{y}-{m:02d}'


def is_manual_excl(P, sym):
    x = mex[mex.pheno_mim == P]
    hit = x[(x.symbol == '*') | (x.symbol == sym)]
    return hit.reason.iloc[0] if len(hit) else None


# Optional local labels for loci that lack a symbol in the supplied source.
label_file = os.path.join(ADJ, 'label_overrides.tsv')
locus_labels = {}
if os.path.isfile(label_file):
    lut = pd.read_csv(label_file, sep='\t', dtype=str)
    locus_labels = dict(zip(lut.pheno_mim, lut.symbol))
rows, excl = [], []
for p in pairs.itertuples(index=False):
    P, gid, sym = p.pheno_mim, int(p.geneid), p.symbol
    eP = E.get(P)
    title = eP['title'] if eP else str(p.pheno_title)
    name, _, abbr = title.partition(';')
    gms = str(p.gene_mims).split(';') if isinstance(p.gene_mims, str) else []
    if not isinstance(sym, str):
        sym = locus_labels.get(P, f'(NCBI Gene {gid})')
    base = dict(omim=P, name=name.strip(), abbr=abbr.strip(), gene=sym, gene_mim=';'.join(gms), geneid=gid,
                provisional='Y' if bool(p.provisional) else '')
    reason = p.excluded_reason if isinstance(p.excluded_reason, str) and p.excluded_reason else None
    mreason = is_manual_excl(P, sym)
    # an expert decision to include (user row with a PMID) overrides an automatic exclusion (e.g. OMIM brackets)
    _uk = (P, str(sym) if isinstance(sym, str) else '(15q26.1 TTTG microsatellite)')
    incl_override = None
    if reason and not mreason and _uk in USRD and USRD[_uk].status in ('user', 'user_swapped') and isinstance(USRD[_uk].pmid, str) and USRD[_uk].pmid.isdigit():
        incl_override = {'susceptibility': 'OMIM susceptibility/association entry ({braces})', 'nondisease': 'OMIM non-disease entry ([brackets])',
                         'somatic_tumour': 'somatic (tumour) entry'}.get(reason, reason)
        reason = None
    if reason or mreason:
        lab = {'susceptibility': 'OMIM susceptibility/association entry ({braces})', 'nondisease': 'OMIM non-disease entry ([brackets])',
               'somatic_tumour': 'somatic (tumour) entry'}.get(reason, reason) if reason else mreason
        excl.append({**base, 'reason': lab})
        continue
    key = (P, gid)
    a = A.loc[key] if key in A.index else None
    fl = F.loc[key] if key in F.index else None
    complete = bool(fl is not None and fl.have_P and fl.have_G)
    pmid = a.pmid if a is not None and a.pmid == a.pmid else None
    how, conf, note, check = '', '', '', ''
    eh_p = EHR.get(key, [])
    prev = p.disc_pmid if p.disc_pmid == p.disc_pmid else None
    if key in DEC.index:
        d = DEC.loc[key]
        if d.decision == 'none_found':
            pmid = None
        elif d.pmid == d.pmid:
            pmid = d.pmid
        how = 'careful review'
        conf = d.confidence
        if d.decision != 'auto_ok' or d.confidence != 'high' or (isinstance(d.concern, str) and d.concern != 'none'):
            note = str(d.note) if d.note == d.note else ''
        if d.confidence == 'low' or d.decision == 'none_found':
            check = 'Y'
    else:
        agree_eh = pmid is not None and int(pmid) in eh_p
        agree_prev = pmid is not None and prev is not None and int(pmid) == int(prev)
        if agree_eh and agree_prev:
            how = 'automatic; 3 independent methods agree'
        elif agree_eh:
            how = 'automatic; agrees with Ehrhart et al. 2021'
        elif agree_prev:
            how = 'automatic; agrees with citation-overlap method'
        else:
            how = 'automatic only'
        conf = 'high' if (complete and (agree_eh or agree_prev)) else 'preliminary'
        if not complete:
            how += ' (gene entry not yet downloaded; to be reviewed)'
    if key in COR.index:
        c = COR.loc[key]
        if c.status in ('corrected', 'corrected_check') and c.pmid == c.pmid:
            pmid = c.pmid
            how = 'careful review + PubMed search'
            conf = c.confidence
            note = c.note
            check = 'Y' if (c.confidence == 'low' or c.status == 'corrected_check') else ''
        elif c.status == 'check':
            check = 'Y'
            note = c.note
            conf = c.confidence
        elif c.status == 'keep':
            note = c.note
            if isinstance(c.confidence, str) and c.confidence in ('high', 'medium', 'low'):
                conf = c.confidence
                check = 'Y' if conf == 'low' else ''
    # cohort-first review: an earlier qualifying cohort paper replaces the pick
    cohort_set = False
    if key in COH:
        c = COH[key]
        cdate = COH_DATE.get(int(c['pmid']), np.nan) if c.get('pmid') else np.nan
        cur_date = pmdate.get(int(pmid), np.nan) if pmid is not None else np.nan
        if c['decision'] == 'cohort_first' and c.get('pmid') and (pmid is None or cur_date != cur_date or cdate < cur_date):
            prev_txt = f' (previous pick PMID {int(pmid)})' if pmid is not None else ''
            pmid = int(c['pmid'])
            how = 'careful review (cohort-first)'
            conf = c['confidence']
            note = f"Cohort-first: {c['note']}{prev_txt}"
            check = 'Y' if conf == 'low' else ''
            cohort_set = True
        elif c['decision'] == 'unclear':
            check = 'Y'
            note = (note + ' | ' if note else '') + f"Cohort-first check unclear ({c.get('cohort', '')}): {c['note']}"
    # changes prompted by the manual compilation (applied only if the pick is still the one that was reviewed)
    if key in O19 and pmid is not None and int(pmid) == int(O19[key].old_pmid):
        o = O19[key]
        pmid = int(o.new_pmid)
        how = 'careful review (manual compilation)'
        conf = o.confidence
        note = f'Changed after comparison with the manual compilation (previous pick PMID {int(o.old_pmid)}): {o.reason}'
        check = 'Y' if conf == 'low' else ''
    # simultaneous same-issue reports: list the paper printed first (only if the pick is still the one that was reviewed)
    ukey = (P, str(sym) if isinstance(sym, str) else '(15q26.1 TTTG microsatellite)')
    if ukey in SIMC and pmid is not None and int(pmid) == int(SIMC[ukey].old_pmid):
        pmid = int(SIMC[ukey].pmid)
        how = 'simultaneous reports (lowest PMID)'
        note = SIMC[ukey].note
    # user's corrections from the draft workbook take precedence
    user_set = False
    if ukey in USRD:
        u = USRD[ukey]
        if u.status in ('user', 'user_swapped') and isinstance(u.pmid, str) and u.pmid.isdigit():
            if pmid is None or int(pmid) != int(u.pmid):
                note = (f'User correction (was PMID {int(pmid)}). ' if pmid is not None else 'User-supplied PMID. ') + \
                       (u.note if u.status == 'user_swapped' else '')
            else:
                note = 'Confirmed by user.' + (f' {COR.loc[key].note}' if key in COR.index and isinstance(COR.loc[key].note, str) else '')
            if key in COR.index and COR.loc[key].status == 'keep' and isinstance(COR.loc[key].note, str) and COR.loc[key].note not in note:
                note = (note + ' ' + COR.loc[key].note).strip()
            pmid = int(u.pmid)
            how = 'user-verified'
            conf = 'user-verified' if u.status == 'user' else 'user (please confirm)'
            check = '' if u.status == 'user' else 'Y'
            user_set = True
        elif u.status == 'hold':
            check = 'Y'
            note = u.note
        elif u.status == 'remove':
            excl.append({**base, 'reason': 'removed by user'})
            continue
    if incl_override:
        note = (f'Included by expert decision although excluded automatically ({incl_override}). ' + (str(USRD[ukey].note) if ukey in USRD and isinstance(USRD[ukey].note, str) else '')).strip()
    if user_set and key in COH and COH[key]['decision'] == 'cohort_first' and COH[key].get('pmid'):
        c = COH[key]
        u_note = str(USRD[ukey].note) if ukey in USRD else ''
        if COH_DATE.get(int(c['pmid']), 9999) < pmdate.get(int(pmid), 9999) and int(c['pmid']) != int(pmid) and f"was PMID {int(c['pmid'])}" not in note:
            check = 'Y'
            note = (note + ' | ' if note else '') + (f"Cohort-first review suggests an earlier report: {COHORT_AU.get(c.get('cohort'), c.get('cohort'))} "
                                                       f"(PMID {int(c['pmid'])}): {c['note']} Please confirm.")
    if pmid is not None:
        pmid = int(pmid)
        # a user confirmation of the corrected paper may still use the correction's author/date details
        cor_same = (key in COR.index and COR.loc[key].status in ('corrected', 'corrected_check') and COR.loc[key].pmid == COR.loc[key].pmid
                    and int(COR.loc[key].pmid) == pmid)
        au, ttl, jr = ref_lookup(pmid, [P] + gms)
        if (cohort_set or user_set) and not au:
            au = COHORT_AU.get(COH_LABEL.get(pmid, ''), '')
        if not au:
            au = EXTRA_AUTHOR.get(pmid, '')
        if (not user_set and key in COR.index and COR.loc[key].status in ('corrected', 'corrected_check')) or (user_set and cor_same and not au):
            au = COR.loc[key].author_year
        if not user_set and not au and key in DEC.index and isinstance(DEC.loc[key].author_year, str):
            au = DEC.loc[key].author_year
        au = re.sub(r'[{}]', '', au or '')
        dt = pmdate.get(pmid, np.nan)
        if dt != dt and pmid in COH_DATE:
            dt = COH_DATE[pmid]
        if dt != dt and pmid in EXTRA_DATE:
            dt = EXTRA_DATE[pmid]
        if dt != dt and (not user_set or cor_same) and key in COR.index and COR.loc[key].date_approx == COR.loc[key].date_approx:
            dt = float(COR.loc[key].date_approx)
        if (dt != dt) and a is not None and a.pmid == a.pmid and int(a.pmid) == pmid:
            dt = a.date
    else:
        au = ttl = jr = ''; dt = np.nan
        if not check:
            check = 'Y'
        if not note:
            note = 'no qualifying first report with a PMID found in OMIM text'
    rows.append({**base, 'pmid': pmid, 'author_year': au, 'title': ttl, 'journal': jr, 'date': dt, 'date_ym': ym(dt),
                 'how': how, 'confidence': conf, 'check': check, 'note': note,
                 'ehrhart_pmid': ';'.join(str(x) for x in eh_p),
                 'same_as_ehrhart': ('' if not eh_p else ('Y' if pmid in eh_p else 'N')),
                 'simultaneous': (';'.join(str(x) for x in sorted(SIMG[ukey] - {pmid})) if (ukey in SIMG and pmid is not None and pmid in SIMG[ukey]) else ''),
                 'complete': complete})
# pairs that are current OMIM # gene-phenotype links but are missing from NCBI's mim2gene_medgen file; found by
# comparison with the manual compilation and verified against the OMIM entries (adjudication/omim19/added_pairs.tsv)
if ADDED is not None:
    have = {(r['omim'], int(r['geneid'])) for r in rows} | {(r['omim'], int(r['geneid'])) for r in excl}
    for r in ADDED.itertuples(index=False):
        if (r.pheno_mim, int(r.geneid)) in have:
            continue
        name, _, abbr = ENT_TITLE.get(r.pheno_mim, '').partition(';')
        pm = int(r.pmid)
        t, j = meta.get(pm, EXTRA_META.get(pm, ('', '')))
        dt = float(r.date) if r.date == r.date else pmdate.get(pm, EXTRA_DATE.get(pm, np.nan))
        sim = str(r.simultaneous) if isinstance(r.simultaneous, str) and r.simultaneous not in ('', 'nan') else ''
        rows.append({'omim': r.pheno_mim, 'name': name.strip(), 'abbr': abbr.strip(), 'gene': r.symbol, 'gene_mim': r.gene_mim if isinstance(r.gene_mim, str) else '',
                     'geneid': int(r.geneid), 'provisional': 'Y' if r.provisional == 'Y' else '', 'pmid': pm, 'author_year': r.author_year,
                     'title': t, 'journal': j, 'date': dt, 'date_ym': ym(dt), 'how': 'added (missing from NCBI file; manual compilation)',
                     'confidence': r.confidence, 'check': 'Y' if r.confidence == 'low' else '',
                     'note': ('Pair missing from NCBI mim2gene_medgen; found in the manual compilation and verified against OMIM. ' + (r.note if isinstance(r.note, str) else '')).strip(),
                     'ehrhart_pmid': ';'.join(str(x) for x in EHR.get((r.pheno_mim, int(r.geneid)), [])),
                     'same_as_ehrhart': '', 'simultaneous': sim, 'complete': False})
T = pd.DataFrame(rows).sort_values(['omim', 'gene'])
X = pd.DataFrame(excl).sort_values(['omim', 'gene'])
T.to_csv(os.path.join(WORK, 'final_pmid_table.tsv'), sep='\t', index=False)
X.to_csv(os.path.join(WORK, 'final_pmid_excluded.tsv'), sep='\t', index=False)
print('table rows', len(T), ' excluded', len(X))
print(T.how.str.replace(r' \(gene entry.*', ' [prelim]', regex=True).value_counts().to_string())
print(T.confidence.value_counts().to_dict(), ' please check', int((T.check == 'Y').sum()), ' no PMID', int(T.pmid.isna().sum()))
print('same as Ehrhart:', T.same_as_ehrhart.value_counts().to_dict())
