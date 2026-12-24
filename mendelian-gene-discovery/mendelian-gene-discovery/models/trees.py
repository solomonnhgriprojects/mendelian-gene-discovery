"""Study histogram learner and reproducible exponential for matched fits."""
import math
import numpy as np

# Float64 arithmetic for the two matched models. This implementation uses
# range reduction in sixteenths of log(2), followed by an exponential polynomial.
# Mathematical constants and evaluation order correspond to Intel's SVML exp8_ha
# as used by NumPy. See https://github.com/numpy/SVML/blob/main/linux/avx512/svml_z0_exp_d_ha.s
# It is limited to the range of tree margins used in this audit.
def _binary_scale():
    from decimal import Decimal as D, localcontext
    with localcontext() as ctx:
        ctx.prec=80
        powers=[D(2)**(D(i)/16) for i in range(16)]
        main=np.array([float(x) for x in powers])
        residue=np.array([float(x/D(float(y))-1) for x,y in zip(powers,main)])
    return main,residue

_SCALE16,_RESIDUE16=_binary_scale()

def _fused(a,b,c):
    """Form a*b+c with a single binary64 rounding for the range-reduced terms."""
    # Accumulate first in extended precision, and resolve halfway results exactly.
    if np.finfo(np.longdouble).nmant < 63:
        if not hasattr(math,"fma"):
            raise RuntimeError("Use Linux x86-64 or a Python installation with math.fma for this refit.")
        return np.frompyfunc(math.fma,3,1)(a,b,c).astype(float)
    w=np.multiply(a,b,dtype=np.longdouble)+c
    v=w.astype(np.float64)
    ix=np.flatnonzero(np.abs(w-v)==np.abs(np.spacing(v))*0.5)
    if ix.size:
        aa,bb,cc=(np.asarray(x,dtype=float).ravel() for x in np.broadcast_arrays(a,b,c))
        if hasattr(math,"fma"):
            for i in ix:
                v[i]=math.fma(aa[i],bb[i],cc[i])
        else:
            from fractions import Fraction as Q
            for i in ix:
                v[i]=float(Q(float(aa[i]))*Q(float(bb[i]))+Q(float(cc[i])))
    return v

def _reference_exp(x):
    """Approximate exp on finite 1D arrays of matched-model margins only."""
    x=np.asarray(x,dtype=float)
    if x.ndim!=1 or not np.isfinite(x).all() or np.max(np.abs(x))>50:
        raise ValueError("Expected a finite vector of tree margins in [-50,50].")
    j=np.floor(x.astype(np.longdouble)*(16*1.4426950408889634)).astype(np.int64)
    n=j*(1/16)
    r=_fused(-n,0.6931471805599453,x)
    r=_fused(-n,2.3190468138462996e-17,r)
    z=r*r
    lo=_fused(0.5000000000059126,r,0.999999999999984)
    mid=_fused(0.0416667205488057,r,0.1666666658485894)
    high=_fused(0.0014193283516881214,r,0.008331512908898442)
    poly=_fused(_fused(high,z,mid),z,lo)
    tail=_fused(poly,r,_RESIDUE16[j%16])
    scale=_SCALE16[j%16]
    return np.ldexp(_fused(scale,tail,scale),j//16)

class HistGBM:
    input_dtype = float
    exp_function = staticmethod(np.exp)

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
        X = np.asarray(X, dtype=self.input_dtype); y = np.asarray(y, dtype=float)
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
            exp_neg = self.exp_function(-raw)
            pr = 1 / (1 + exp_neg)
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
        Xb = self._bin(np.asarray(X, dtype=self.input_dtype))
        raw = np.full(Xb.shape[0], self.base)
        for t in self.trees:
            raw += self._tree_predict(t, Xb)
        return raw


    def split_counts(self):
        F = len(self.th)
        c = np.zeros(F)
        for t in self.trees:
            f = t[0]
            for j in f[f >= 0]:
                c[j] += 1
        return c


_PROBE_DIGEST='75ac387640e9e01e983a3453160a212071d1e59a6eba2c15868f8edd66ff17a3'

