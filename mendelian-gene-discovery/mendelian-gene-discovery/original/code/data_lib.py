"""data_lib.py - assemble gene x knowledge-cutoff design matrices and labels."""
import os
import numpy as np
import pandas as pd

RANK_COLS = ['lit_log_n', 'lit_log_n_5y', 'lit_frac_5y', 'go_log_n_exp', 'go_log_n_terms', 'go_gba_max',
             'go_gba_recent_max', 'go_gba_top5', 'ppi_log_deg', 'ppi_log_deg_lt', 'ppi_n_dis', 'ppi_frac_dis',
             'ppi_n_dis_recent', 'ppi_frac_dis_recent', 'ppi_frac_dis_lt', 'ppi_rwr', 'ppi_rwr_recent',
             'mouse_log_n', 'para_n_dis', 'coexp_dis_frac', 'coexp_recent_frac', 'fam_dis_frac', 'fam_recent_frac',
             # version 2 additions (19_new_timefeatures.py)
             'huri_n_dis', 'huri_frac_dis', 'huri_frac_recent', 'bioplex_n_dis', 'bioplex_frac_dis', 'bioplex_frac_recent',
             'coess_frac_dis10', 'coess_frac_dis50', 'coess_frac_recent50', 'coess_wsum_dis']


class Store:
    def __init__(self, work, use_categories=True, use_new=True, use_loci=False):
        self.work = work
        self.use_categories = use_categories
        self.use_loci = use_loci  # mapped-but-unsolved loci features: feat/time5_<label>.tsv (60_mapped_loci.py)
        self.use_new = use_new   # version 2 features: feat/static2.tsv (18_new_static.py), feat/time4_<label>.tsv (19_*)
        F = os.path.join(work, 'feat')
        self.genes = pd.read_csv(os.path.join(F, 'genes.tsv'), sep='\t', dtype=str)
        self.genes['geneid'] = self.genes.geneid.astype(int)
        self.static = pd.read_csv(os.path.join(F, 'static.tsv'), sep='\t').set_index('geneid')
        if use_new and os.path.exists(os.path.join(F, 'static2.tsv')):
            self.static = self.static.join(pd.read_csv(os.path.join(F, 'static2.tsv'), sep='\t').set_index('geneid'), how='left')
        self.cut = pd.read_csv(os.path.join(work, 'cutoffs.tsv'), sep='\t').set_index('label').cutoff.to_dict()
        self.pairs = pd.read_csv(os.path.join(work, 'pairs_final.tsv'), sep='\t', dtype={'pheno_mim': str})
        self.first = self.pairs.groupby('geneid').disc_date.min()
        self._time = {}

    def time(self, label):
        if label not in self._time:
            T = pd.read_csv(os.path.join(self.work, 'feat', f'time_{label}.tsv'), sep='\t').set_index('geneid')
            p2 = os.path.join(self.work, 'feat', f'time2_{label}.tsv')
            if os.path.exists(p2):
                T = T.join(pd.read_csv(p2, sep='\t').set_index('geneid'), how='left')
            p4 = os.path.join(self.work, 'feat', f'time4_{label}.tsv')
            if self.use_new and os.path.exists(p4):
                T = T.join(pd.read_csv(p4, sep='\t').set_index('geneid'), how='left')
            p5 = os.path.join(self.work, 'feat', f'time5_{label}.tsv')
            if self.use_loci and os.path.exists(p5):
                T = T.join(pd.read_csv(p5, sep='\t').set_index('geneid'), how='left')
            p3 = os.path.join(self.work, 'feat', f'time3_{label}.tsv')
            if self.use_categories and os.path.exists(p3):
                T3 = pd.read_csv(p3, sep='\t').set_index('geneid')
                T3 = T3.rank(pct=True, na_option='keep')
                T = T.join(T3, how='left')
            for c in RANK_COLS:
                if c in T.columns:
                    T[c] = T[c].rank(pct=True, na_option='keep')
            self._time[label] = T
        return self._time[label]

    def matrix(self, label, drop=()):
        T = self.time(label)
        X = self.static.join(T, how='inner')
        X = X.drop(columns=[c for c in drop if c in X.columns])
        return X

    def window(self, start, end, target='new', drop=()):
        """Rows: genes eligible at cutoff `start`; label: event in [start, end).
        target 'new'  : first-ever OMIM # discovery in window (eligible: not known at start)
        target 'pair' : any new OMIM # gene-phenotype pair in window (eligible: all genes)"""
        c0 = self.cut[start]
        c1 = self.cut[end] if end in self.cut else np.inf
        X = self.matrix(start, drop)
        g = X.index.values
        fd = self.first.reindex(g).values
        if target == 'new':
            elig = np.isnan(fd) | (fd >= c0)
            y = (fd >= c0) & (fd < c1)
        else:
            ev = self.pairs[(self.pairs.disc_date >= c0) & (self.pairs.disc_date < c1)].geneid.unique()
            elig = np.ones(len(g), bool)
            y = np.isin(g, ev)
        X = X[elig]
        return X, y[elig].astype(int), g[elig]
