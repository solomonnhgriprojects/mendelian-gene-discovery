"""Train the four nested predictor subsets for Data S17e and S17f."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score, average_precision_score
from study import arguments

args = arguments(__doc__)
cache = args.archive / "features/model_inputs_npz"
C = (cache / "columns.txt").read_text().splitlines()
W = ["P30", "P40", "P50", "P60", "P70", "P80", "P90"]

def tier(c):
    if c.startswith(('lit_','go_','mouse_','coh_','ppi_')):return 'A'
    if c.startswith(('gnomad_','shet_','ens_','chr','orth_','up_')) or c in ('para_n','para_max_ident','para_n_ident50','para_log_n'):return 'B'
    if c.startswith(('depmap_','impc_','bs_','gtex_','hpa_cell_','hpa_spec_','hpa_tissue_','hpa_not_detected','core_essential','nonessential','coess_','coexp_','huri_','bioplex_')):return 'C'
    return 'D'
t=np.array([tier(c) for c in C])
def hgb(x,y,q,seed=31,small=False):
    m=HGB(max_iter=105 if not small else 80,learning_rate=.065,max_leaf_nodes=11 if not small else 6,
          min_samples_leaf=65,l2_regularization=3,max_bins=63,max_features=.65,
          early_stopping=False,random_state=seed)
    return m.fit(x,y).predict_proba(q)[:,1]
def metric(y,s):
    ys=y[np.argsort(-s,kind='stable')]
    return dict(n=len(y),positive=y.sum(),auroc=roc_auc_score(y,s),ap=average_precision_score(y,s),
                p100=ys[:100].mean(),p500=ys[:500].mean(),r1000=ys[:1000].sum()/sum(y),r2000=ys[:2000].sum()/sum(y))

def load(window):
    with np.load(cache / f"new_{window}.npz", allow_pickle=False) as data:
        return data["X"], data["y"]

rows = []
membership = pd.DataFrame({"feature": C, "first_tier": t})
for key, size in zip("ABCD", (87, 140, 231, 276)):
    membership[key] = t <= key
    assert membership[key].sum() == size
membership.to_csv(args.out / "feature_tiers.tsv", sep="\t", index=False)
for i in range(3, len(W)):
    x, y = zip(*(load(window) for window in W[i-3:i]))
    x, y = np.vstack(x), np.concatenate(y)
    q, labels = load(W[i])
    for key in "ABCD":
        mask = t <= key
        pred = hgb(x[:, mask], y, q[:, mask])
        rows.append(dict(origin=W[i], model=key, n_features=mask.sum(), **metric(labels, pred)))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(args.out / "availability.tsv", sep="\t", index=False)
