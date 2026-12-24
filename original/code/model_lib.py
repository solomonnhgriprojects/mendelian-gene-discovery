"""model_lib.py - NumPy implementations used for training and evaluation.

HistGBM      : histogram gradient-boosted trees for binary logistic loss (XGBoost-style split gain,
               learned missing-value direction, row/column subsampling, negative down-sampling).
LogisticL2   : L2-regularised logistic regression (Newton / IRLS) on standardised, median-imputed features.
Metrics      : AUROC (Mann-Whitney), average precision (AUPRC), precision/recall at k, enrichment.
"""
import numpy as np


# ----------------------------------------------------------------------------- metrics
def auroc(y, s):
    y = np.asarray(y).astype(bool); s = np.asarray(s, dtype=float)
    n1 = y.sum(); n0 = (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def avg_precision(y, s):
    y = np.asarray(y).astype(int); s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind='mergesort')
    yy = y[order]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return (prec * yy).sum() / max(yy.sum(), 1)


def at_k(y, s, k):
    y = np.asarray(y).astype(int); s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind='mergesort')[:k]
    hits = y[order].sum()
    return hits, hits / k, hits / max(y.sum(), 1)


def summarize(y, s, ks=(50, 100, 200, 500, 1000, 2000)):
    y = np.asarray(y).astype(int)
    out = {'n': int(len(y)), 'n_pos': int(y.sum()), 'base_rate': float(y.mean()),
           'auroc': float(auroc(y, s)), 'auprc': float(avg_precision(y, s))}
    for k in ks:
        if k <= len(y):
            h, p, r = at_k(y, s, k)
            out[f'hits@{k}'] = int(h); out[f'prec@{k}'] = float(p); out[f'recall@{k}'] = float(r)
            out[f'enrich@{k}'] = float(p / max(y.mean(), 1e-12))
    return out


# ----------------------------------------------------------------------------- GBM
class HistGBM:
    def __init__(self, n_estimators=400, learning_rate=0.05, max_depth=4, reg_lambda=2.0, min_child_weight=2.0,
                 min_samples_leaf=20, n_bins=63, row_subsample=0.8, neg_rate=0.25, colsample=0.6, gamma=0.0,
                 random_state=0):
        self.__dict__.update(dict(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                                  reg_lambda=reg_lambda, min_child_weight=min_child_weight,
                                  min_samples_leaf=min_samples_leaf, n_bins=n_bins, row_subsample=row_subsample,
                                  neg_rate=neg_rate, colsample=colsample, gamma=gamma, random_state=random_state))
        self.MISS = n_bins          # bin index used for missing values
        self.NB = n_bins + 1        # bins per feature

    # --- binning
    def _fit_bins(self, X):
        self.th = []
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        for j in range(X.shape[1]):
            c = X[:, j]; c = c[~np.isnan(c)]
            self.th.append(np.unique(np.quantile(c, qs)) if c.size else np.array([]))

    def _bin(self, X):
        Xb = np.empty(X.shape, dtype=np.uint8)
        for j in range(X.shape[1]):
            c = X[:, j]
            b = np.searchsorted(self.th[j], c, side='right')
            b[np.isnan(c)] = self.MISS
            Xb[:, j] = b
        return Xb

    # --- histograms for rows r over feature subset fs
    def _hist(self, Xb, r, fs, g, h):
        sub = Xb[np.ix_(r, fs)].astype(np.int32) + (np.arange(len(fs), dtype=np.int32) * self.NB)[None, :]
        flat = sub.ravel()
        m = len(fs) * self.NB
        G = np.bincount(flat, weights=np.repeat(g[r], len(fs)), minlength=m).reshape(len(fs), self.NB)
        H = np.bincount(flat, weights=np.repeat(h[r], len(fs)), minlength=m).reshape(len(fs), self.NB)
        Cn = np.bincount(flat, minlength=m).reshape(len(fs), self.NB).astype(float)
        return G, H, Cn

    def _best_split(self, G, H, Cn):
        lam = self.reg_lambda
        Gt, Ht, Ct = G.sum(1), H.sum(1), Cn.sum(1)
        Gm, Hm, Cm = G[:, self.MISS], H[:, self.MISS], Cn[:, self.MISS]
        GL = np.cumsum(G[:, :self.MISS], 1)[:, :-1]; HL = np.cumsum(H[:, :self.MISS], 1)[:, :-1]
        CL = np.cumsum(Cn[:, :self.MISS], 1)[:, :-1]
        parent = (Gt ** 2 / (Ht + lam))[:, None]
        best = (-np.inf, None, None, None)
        for miss_left in (False, True):
            gl = GL + (Gm[:, None] if miss_left else 0); hl = HL + (Hm[:, None] if miss_left else 0)
            cl = CL + (Cm[:, None] if miss_left else 0)
            gr = Gt[:, None] - gl; hr = Ht[:, None] - hl; cr = Ct[:, None] - cl
            gain = gl ** 2 / (hl + lam) + gr ** 2 / (hr + lam) - parent
            bad = (hl < self.min_child_weight) | (hr < self.min_child_weight) | \
                  (cl < self.min_samples_leaf) | (cr < self.min_samples_leaf)
            gain = np.where(bad, -np.inf, gain)
            k = np.argmax(gain)
            fi, t = np.unravel_index(k, gain.shape)
            if gain[fi, t] > best[0]:
                best = (gain[fi, t], fi, t, miss_left)
        return best

    def _build_tree(self, Xb, r, fs, g, h):
        # node arrays
        feat, thr, mleft, left, right, val = [], [], [], [], [], []

        def new_node():
            feat.append(-1); thr.append(0); mleft.append(False); left.append(-1); right.append(-1); val.append(0.0)
            return len(feat) - 1

        root = new_node()
        G, H, Cn = self._hist(Xb, r, fs, g, h)
        frontier = [(root, r, G, H, Cn, 0)]
        while frontier:
            nxt = []
            for node, rows, G, H, Cn, d in frontier:
                gsum, hsum = G[0].sum(), H[0].sum()
                val[node] = -gsum / (hsum + self.reg_lambda)
                if d >= self.max_depth or len(rows) < 2 * self.min_samples_leaf:
                    continue
                gain, fi, t, ml = self._best_split(G, H, Cn)
                if not np.isfinite(gain) or gain <= self.gamma:
                    continue
                j = fs[fi]
                b = Xb[rows, j]
                goleft = (b <= t) & (b != self.MISS)
                if ml:
                    goleft |= (b == self.MISS)
                rl, rr = rows[goleft], rows[~goleft]
                if len(rl) == 0 or len(rr) == 0:
                    continue
                feat[node], thr[node], mleft[node] = j, t, ml
                ln, rn = new_node(), new_node()
                left[node], right[node] = ln, rn
                # histogram subtraction: compute smaller child explicitly
                if len(rl) <= len(rr):
                    Gl, Hl, Cl = self._hist(Xb, rl, fs, g, h)
                    Gr, Hr, Cr = G - Gl, H - Hl, Cn - Cl
                else:
                    Gr, Hr, Cr = self._hist(Xb, rr, fs, g, h)
                    Gl, Hl, Cl = G - Gr, H - Hr, Cn - Cr
                nxt.append((ln, rl, Gl, Hl, Cl, d + 1))
                nxt.append((rn, rr, Gr, Hr, Cr, d + 1))
            frontier = nxt
        return (np.array(feat), np.array(thr), np.array(mleft), np.array(left), np.array(right),
                np.array(val) * self.learning_rate)

    def _tree_predict(self, tree, Xb):
        feat, thr, mleft, left, right, val = tree
        node = np.zeros(Xb.shape[0], dtype=np.int64)
        for _ in range(self.max_depth + 1):
            f = feat[node]
            internal = f >= 0
            if not internal.any():
                break
            idx = np.where(internal)[0]
            b = Xb[idx, f[idx]]
            gl = ((b <= thr[node[idx]]) & (b != self.MISS)) | ((b == self.MISS) & mleft[node[idx]])
            node[idx] = np.where(gl, left[node[idx]], right[node[idx]])
        return val[node]

    def fit(self, X, y, w=None, feature_names=None):
        rng = np.random.RandomState(self.random_state)
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
        n, F = X.shape
        w = np.ones(n) if w is None else np.asarray(w, float)
        self._fit_bins(X)
        Xb = self._bin(X)
        p = np.clip(np.average(y, weights=w), 1e-6, 1 - 1e-6)
        self.base = np.log(p / (1 - p))
        raw = np.full(n, self.base)
        self.trees = []
        self.feature_names = feature_names
        self.gain_importance = np.zeros(F)
        pos = np.where(y > 0.5)[0]; neg = np.where(y <= 0.5)[0]
        for it in range(self.n_estimators):
            pr = 1 / (1 + np.exp(-raw))
            g = (pr - y) * w; h = np.maximum(pr * (1 - pr), 1e-6) * w
            # stratified subsample: positives at row_subsample, negatives at row_subsample*neg_rate (re-weighted)
            sp = pos[rng.rand(len(pos)) < self.row_subsample]
            sn = neg[rng.rand(len(neg)) < self.row_subsample * self.neg_rate]
            r = np.concatenate([sp, sn])
            gw = g.copy(); hw = h.copy()
            gw[sn] /= self.neg_rate; hw[sn] /= self.neg_rate
            fs = np.sort(rng.choice(F, max(1, int(round(self.colsample * F))), replace=False))
            tree = self._build_tree(Xb, r, fs, gw, hw)
            self.trees.append(tree)
            raw += self._tree_predict(tree, Xb)
        return self

    def decision_function(self, X):
        Xb = self._bin(np.asarray(X, dtype=float))
        raw = np.full(Xb.shape[0], self.base)
        for t in self.trees:
            raw += self._tree_predict(t, Xb)
        return raw

    def predict_proba(self, X):
        return 1 / (1 + np.exp(-self.decision_function(X)))

    def split_counts(self):
        F = len(self.th)
        c = np.zeros(F)
        for t in self.trees:
            f = t[0]
            for j in f[f >= 0]:
                c[j] += 1
        return c


# ----------------------------------------------------------------------------- logistic regression
class LogisticL2:
    def __init__(self, C=1.0, max_iter=50):
        self.C = C; self.max_iter = max_iter

    def _prep(self, X, fit=False):
        X = np.asarray(X, float)
        if fit:
            self.med = np.nanmedian(X, axis=0)
            self.med = np.where(np.isnan(self.med), 0, self.med)
        miss = np.isnan(X)
        Xf = np.where(miss, self.med[None, :], X)
        if fit:
            self.mu = Xf.mean(0); self.sd = Xf.std(0); self.sd[self.sd == 0] = 1
            self.miss_cols = np.where(miss.any(0))[0]
        Z = (Xf - self.mu) / self.sd
        M = miss[:, self.miss_cols].astype(float)
        return np.hstack([Z, M, np.ones((X.shape[0], 1))])

    def fit(self, X, y, w=None):
        A = self._prep(X, fit=True)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        beta = np.zeros(A.shape[1])
        lam = 1.0 / self.C
        R = np.eye(A.shape[1]) * lam; R[-1, -1] = 0
        for _ in range(self.max_iter):
            z = A @ beta
            p = 1 / (1 + np.exp(-z))
            g = A.T @ ((p - y) * w) + R @ beta
            W = p * (1 - p) * w
            Hm = (A * W[:, None]).T @ A + R
            step = np.linalg.solve(Hm, g)
            beta -= step
            if np.abs(step).max() < 1e-6:
                break
        self.beta = beta
        return self

    def decision_function(self, X):
        return self._prep(X) @ self.beta

    def predict_proba(self, X):
        return 1 / (1 + np.exp(-self.decision_function(X)))
