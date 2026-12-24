"""20_cache_windows.py - cache design matrices for every (cutoff, next cutoff) window and both targets."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from data_lib import Store

WORK = sys.argv[1]
OUTNAME = sys.argv[2] if len(sys.argv) > 2 else 'cache'
USE_CAT = len(sys.argv) > 3 and 'cat' in sys.argv[3:]
USE_LOCI = len(sys.argv) > 3 and 'loci' in sys.argv[3:]   # version 2.1 test: add mapped-locus features (time5)
S = Store(WORK, use_categories=USE_CAT, use_loci=USE_LOCI)
OUT = os.path.join(WORK, OUTNAME); os.makedirs(OUT, exist_ok=True)
labels = ['P30', 'P40', 'P50', 'P60', 'P70', 'P80', 'P90', 'NOW']
cols = None
for target in ['new', 'pair']:
    for a, b in zip(labels[:-1], labels[1:]):
        X, y, g = S.window(a, b, target)
        if cols is None:
            cols = list(X.columns)
        X = X[cols]
        np.savez_compressed(os.path.join(OUT, f'{target}_{a}.npz'), X=X.values.astype(np.float32), y=y, g=g)
        print(target, a, b, X.shape, int(y.sum()))
    # prediction matrix at NOW (no labels)
    X = S.matrix('NOW')[cols]
    g = X.index.values
    fd = S.first.reindex(g).values
    elig = np.isnan(fd) if target == 'new' else np.ones(len(g), bool)
    np.savez_compressed(os.path.join(OUT, f'{target}_NOWpred.npz'), X=X.values[elig].astype(np.float32),
                        y=np.zeros(elig.sum(), int), g=g[elig])
    print(target, 'NOW prediction rows', int(elig.sum()))
pd.Series(cols).to_csv(os.path.join(OUT, 'columns.txt'), index=False, header=False)
print('n features', len(cols))
