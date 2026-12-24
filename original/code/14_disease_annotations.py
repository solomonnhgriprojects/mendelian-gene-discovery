"""14_disease_annotations.py - inheritance mode and organ-system categories for OMIM # phenotypes (HPO).
Output: omim_pheno_annot.tsv (pheno_mim, inh_AD, inh_AR, inh_XL, inh_MT, inh_denovo_sporadic, inh_mosaic, sys_* flags)
        hpo_systems.tsv (top-level HPO system id -> label)
"""
import os, sys
import pandas as pd

DATA, WORK = sys.argv[1], sys.argv[2]
# HPO ontology
par, name = {}, {}
cur = None
with open(os.path.join(DATA, 'hp.obo')) as fh:
    for line in fh:
        line = line.strip()
        if line == '[Term]':
            cur = None
        elif line.startswith('id: HP:'):
            cur = line[4:]; par.setdefault(cur, set())
        elif line.startswith('name: ') and cur:
            name[cur] = line[6:]
        elif line.startswith('is_a: HP:') and cur:
            par[cur].add(line[6:16])
        elif line.startswith('[Typedef]'):
            cur = None
top = sorted(t for t, ps in par.items() if 'HP:0000118' in ps)
anc = {}


def get_anc(t):
    if t in anc:
        return anc[t]
    s = set(); st = list(par.get(t, ()))
    while st:
        p = st.pop()
        if p not in s:
            s.add(p); st.extend(par.get(p, ()))
    anc[t] = s
    return s


lab = {t: name[t].replace('Abnormality of the ', '').replace('Abnormality of ', '').replace('Abnormal ', '') for t in top}
pd.DataFrame({'hpo': top, 'label': [lab[t] for t in top]}).to_csv(os.path.join(WORK, 'hpo_systems.tsv'), sep='\t', index=False)

h = pd.read_csv(os.path.join(DATA, 'phenotype.hpoa'), sep='\t', comment='#', dtype=str)
h = h[h.database_id.str.startswith('OMIM:')]
h['pheno_mim'] = h.database_id.str.replace('OMIM:', '', regex=False)
inh = h[h.aspect == 'I']
I = pd.DataFrame(index=sorted(set(h.pheno_mim)))
codes = {'inh_AD': {'HP:0000006', 'HP:0025352'}, 'inh_AR': {'HP:0000007'},
         'inh_XL': {'HP:0001417', 'HP:0001419', 'HP:0001423'}, 'inh_MT': {'HP:0001427'},
         'inh_sporadic': {'HP:0003745'}, 'inh_mosaic': {'HP:0001442'}}
for k, v in codes.items():
    s = set(inh[inh.hpo_id.isin(v)].pheno_mim)
    I[k] = [int(m in s) for m in I.index]
ph = h[(h.aspect == 'P') & (h.qualifier.fillna('') != 'NOT')]
sysmap = {}
for m, t in zip(ph.pheno_mim, ph.hpo_id):
    tops = ({t} | get_anc(t)) & set(top)
    sysmap.setdefault(m, set()).update(tops)
for t in top:
    col = 'sys_' + ''.join(ch if ch.isalnum() else '_' for ch in lab[t].lower())[:30]
    I[col] = [int(t in sysmap.get(m, ())) for m in I.index]
# finer clinical categories (any annotated HPO term at or below these terms)
CATS = {'cat_genital': 'HP:0000078', 'cat_kidney_urinary': 'HP:0000079', 'cat_ndd': 'HP:0012759',
        'cat_seizure': 'HP:0001250', 'cat_hearing': 'HP:0000365', 'cat_retina': 'HP:0000479',
        'cat_eye': 'HP:0000478', 'cat_skeletal': 'HP:0000924', 'cat_muscle': 'HP:0003011',
        'cat_immunodef': 'HP:0002721', 'cat_cardiovascular': 'HP:0001626', 'cat_skin': 'HP:0000951',
        'cat_metabolic': 'HP:0001939', 'cat_blood': 'HP:0001871', 'cat_endocrine': 'HP:0000818',
        'cat_respiratory': 'HP:0002086', 'cat_digestive': 'HP:0025031', 'cat_growth': 'HP:0001507',
        'cat_craniofacial': 'HP:0000234'}
catmap = {}
for m, t in zip(ph.pheno_mim, ph.hpo_id):
    catmap.setdefault(m, set()).update({t} | get_anc(t))
for k, t in CATS.items():
    I[k] = [int(t in catmap.get(m, ())) for m in I.index]
I.index.name = 'pheno_mim'
I.reset_index().to_csv(os.path.join(WORK, 'omim_pheno_annot.tsv'), sep='\t', index=False)
print('OMIM phenotypes annotated:', len(I))
print(I.sum().sort_values(ascending=False).to_string())
