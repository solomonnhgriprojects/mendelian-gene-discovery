"""exp_lib.py - experiment helpers: cached windows, feature groups, model fitting, evaluation, bootstrap."""
import os, json
import numpy as np
import pandas as pd
from model_lib import HistGBM, LogisticL2, summarize, auroc, avg_precision, at_k

LABELS = ['P30', 'P40', 'P50', 'P60', 'P70', 'P80', 'P90', 'NOW']


class Cache:
    def __init__(self, work):
        self.dir = os.path.join(work, os.environ.get('CACHE_NAME', 'cache'))   # CACHE_NAME=cache_v3_loci for the mapped-locus runs
        self.cols = [l.strip() for l in open(os.path.join(self.dir, 'columns.txt')) if l.strip()]
        self.ci = {c: i for i, c in enumerate(self.cols)}
        self._m = {}

    def load(self, target, label):
        k = (target, label)
        if k not in self._m:
            z = np.load(os.path.join(self.dir, f'{target}_{label}.npz'), allow_pickle=False)
            self._m[k] = (z['X'].astype(float), z['y'].astype(int), z['g'])
        return self._m[k]

    def stack(self, target, labels):
        Xs, ys, gs, ws = [], [], [], []
        for l in labels:
            X, y, g = self.load(target, l)
            Xs.append(X); ys.append(y); gs.append(g); ws.append(np.full(len(y), l))
        return np.vstack(Xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(ws)


def groups(cols):
    G = {
        'constraint': [c for c in cols if c.startswith('gnomad_')],
        'expression': [c for c in cols if c.startswith(('gtex_', 'hpa_spec_', 'hpa_tissue_', 'hpa_not_detected', 'hpa_cell_'))],
        'protein_class_location': [c for c in cols if c.startswith(('hpa_class_', 'hpa_loc_', 'hpa_secreted', 'up_', 'mitocarta'))],
        'gene_structure': [c for c in cols if c.startswith(('ens_', 'chrX', 'chrY'))],
        'orthology_essentiality': [c for c in cols if c.startswith(('orth_', 'core_essential', 'nonessential'))],
        'literature_naming': [c for c in cols if c.startswith(('lit_', 'name_'))],
        'gene_ontology': [c for c in cols if c.startswith('go_')],
        'protein_interactions': [c for c in cols if c.startswith('ppi_')],
        'mouse_phenotypes': [c for c in cols if c.startswith('mouse_')],
        'paralogs_families': [c for c in cols if c.startswith(('para_', 'fam_'))],
        'coexpression_neighbors': [c for c in cols if c.startswith('coexp_')],
        'category_neighbors': [c for c in cols if c.startswith(('cx_', 'cxr_', 'pp_', 'ppr_'))],
        'disease_status': [c for c in cols if c.startswith('dis_')],
        # version 2 additions
        'shet': [c for c in cols if c.startswith('shet_')],
        'depmap': [c for c in cols if c.startswith('depmap_')],
        'impc': [c for c in cols if c.startswith('impc_')],
        'brain_dev': [c for c in cols if c.startswith('bs_')],
        'systematic_interactomes': [c for c in cols if c.startswith(('huri_', 'bioplex_'))],
        'coessential_neighbors': [c for c in cols if c.startswith('coess_')],
        'cohort_reports': [c for c in cols if c.startswith('coh_')],
        # version 3 addition: mapped-but-unsolved disease loci (60_mapped_loci.py)
        'mapped_loci': [c for c in cols if c.startswith('loc_')],
    }
    return G


# features describing how much is already known about a gene (attention/annotation volume)
ATTENTION = ['lit_log_n', 'lit_log_n_5y', 'lit_frac_5y', 'lit_has_pre1998', 'name_orf_placeholder',
             'name_domain_family', 'go_log_n_exp', 'go_log_n_terms', 'ppi_log_deg', 'ppi_log_deg_lt',
             'mouse_has', 'mouse_log_n']


def colsel(cache, drop_groups=(), drop_cols=(), keep_groups=None):
    G = groups(cache.cols)
    if keep_groups is not None:
        keep = set(sum([G[g] for g in keep_groups], []))
    else:
        keep = set(cache.cols)
    for g in drop_groups:
        keep -= set(G[g])
    keep -= set(drop_cols)
    return [i for i, c in enumerate(cache.cols) if c in keep]


def fit_predict(Xtr, ytr, Xte, model='gbm', params=None, seeds=(0,), wtr=None):
    params = params or {}
    if model == 'gbm':
        s = np.zeros(len(Xte))
        for sd in seeds:
            m = HistGBM(random_state=sd, **params).fit(Xtr, ytr, w=wtr)
            s += m.decision_function(Xte)
        return s / len(seeds), m
    if model == 'lr':
        m = LogisticL2(**params).fit(Xtr, ytr, w=wtr)
        return m.decision_function(Xte), m
    raise ValueError(model)


def rank01(s):
    r = pd.Series(s).rank(pct=True).values
    return r


def bootstrap(y, s, B=500, ks=(100, 500, 1000), seed=1):
    rng = np.random.RandomState(seed)
    n = len(y)
    res = {'auroc': [], 'auprc': []}
    for k in ks:
        res[f'prec@{k}'] = []
    s = s + rng.rand(n) * 1e-9
    for _ in range(B):
        i = rng.randint(0, n, n)
        yy, ss = y[i], s[i]
        res['auroc'].append(auroc(yy, ss)); res['auprc'].append(avg_precision(yy, ss))
        for k in ks:
            res[f'prec@{k}'].append(at_k(yy, ss, k)[1])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in res.items()}


def log_result(path, rec):
    with open(path, 'a') as fh:
        fh.write(json.dumps(rec) + '\n')
