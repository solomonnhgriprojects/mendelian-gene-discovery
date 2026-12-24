"""Fit the study models from training-only bin codes."""
import hashlib
import math
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score
from .trees import HistGBM, _reference_exp, _PROBE_DIGEST


def digest(a, dtype):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=dtype).tobytes()).hexdigest()


def scalar_exp(x):
    return np.fromiter(map(math.exp, x), dtype=float, count=len(x))


def numeric_check():
    probe = np.random.default_rng(1234).uniform(-12, 12, 65536)
    if digest(_reference_exp(probe), "<f8") != _PROBE_DIGEST:
        raise ArithmeticError("Reference exponential self-test failed. Use the documented Linux environment.")


class BinnedGBM(HistGBM):
    """Use the study's train-derived quantile bins directly, without a second binning step."""
    input_dtype = np.uint8
    def _fit_bins(self, X):
        pass

    def _bin(self, X):
        if X.dtype != np.uint8 or np.max(X) > self.MISS:
            raise ValueError("Expected unsigned bytes in [0, 63]")
        return X


def combine(margins):
    return sum(rankdata(a, method="average") / len(a) for a in margins)


def order(score):
    return np.argsort(-np.asarray(score), kind="stable")


def evaluate(y, score, full):
    y = np.asarray(y, dtype=int)
    ids = order(score)
    h = y[ids]
    ap = (h * h.cumsum() / np.arange(1, len(y)+1)).sum() / y.sum() if full else average_precision_score(y, score)
    return dict(auroc=float(roc_auc_score(y, score)), ap=float(ap),
                hits500=int(h[:500].sum()), scores=digest(score, "<f8"), ranks=digest(ids, "<i8"))


def train(x, y, test, full, quick=False, native=False):
    def fit_depth(depth, seeds):
        raw = []
        for seed in seeds:
            print(f"  depth {depth}, seed {seed}, {len(y):,} rows, {x.shape[1]} columns", flush=True)
            m = BinnedGBM(n_estimators=4 if quick else (300 if depth == 4 else 400),
                          learning_rate=.05 if depth == 4 else .03, max_depth=depth,
                          colsample=.5, neg_rate=.25, min_samples_leaf=20 if depth == 4 else 30,
                          random_state=seed)
            m.exp_function = np.exp if native else (scalar_exp if full else _reference_exp)
            raw.append(m.fit(x, y).decision_function(test))
        return np.mean(raw, axis=0)
    return np.stack([fit_depth(4, (0, 1) if full else (0,)),
                     fit_depth(5, (2, 3) if full else (1,))])


def refit(data, match, assign_folds, mode="all", quick=False, native=False):
    """Yield results separately so a long refit can report each completed model."""
    x, y, test = data["train"], data["outcome"], data["test"]
    if mode in ("all", "full"):
        print("Full temporal", flush=True)
        yield "full", combine(train(x, y, test, True, quick, native))
    if mode in ("all", "matched", "temporal"):
        print("Matched temporal", flush=True)
        yield "temporal", combine(train(x[:, match], y, test[:, match], False, quick, native))
    if mode in ("all", "matched", "static"):
        prior = data["prior"].astype(bool)
        fold = assign_folds(prior)
        candidate = fold[~prior]
        margins = np.full((2, len(test)), np.nan)
        result = np.zeros(len(test))
        for k in range(4):
            print(f"Static fold {k+1} of 4", flush=True)
            hold = fold == k
            a = data[f"fold{k}"]
            raw = train(a[~hold], prior[~hold].astype(int), a[hold], False, quick, native)
            margins[:, candidate == k] = raw
            result[candidate == k] = combine(raw)
        if not np.isfinite(margins).all():
            raise ValueError("Incomplete held-out scores")
        yield "static", result
        yield "pooled", combine(margins)
