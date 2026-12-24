"""Independent adaptation of the two-stage label update from Zhou et al. (2026).
This is NOT the external MENDELSEEK model. Uses only this study's 241 columns and
fits a histogram regressor. Nested training prevents indirect reuse of scored genes.
No data retrieval. Usage: python two_pass.py ARCHIVE --out NEW_DIRECTORY
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from study import arguments, ROOT

def design(archive, window):
    cache = archive / "features/model_inputs_npz"
    dictionary = pd.read_csv(ROOT / "data/predictors.tsv", sep="\t")
    columns = (cache / "columns.txt").read_text().splitlines()
    if columns != dictionary["Predictor ID"].tolist():
        raise ValueError("Predictor order differs from Data S5")
    with np.load(cache / f"pair_{window}.npz", allow_pickle=False) as data:
        x, g = data["X"], data["g"]
    prior = x[:, columns.index("dis_known")]
    assert np.isin(prior, (0, 1)).all()
    mask = dictionary["In 241"].eq("Yes").to_numpy()
    return x[:, mask].astype(float), g, prior.astype(bool)


seed=20152020
def soft(s,y):
    # Round down to the last 0.01 threshold strictly exceeded.
    thresholds=np.arange(1,101)/100.
    k=np.searchsorted(thresholds,s,side='left')
    n=np.bincount(k,minlength=101)
    pos=np.bincount(k,weights=y,minlength=101)
    ppv=np.cumsum(pos[::-1])[::-1]/(np.cumsum(n[::-1])[::-1]+1e-5)
    ppv[0]=0.
    return np.where(y,1.,ppv[k])
def fit(task):
    archive,w,fold=task; start=time.time()
    x,g,known=design(archive,w)
    y=known.astype(float)
    assert x.shape[1]==241 and len(np.unique(g))==len(g)
    tr,te=list(KFold(10,shuffle=True,random_state=seed).split(g))[fold]
    def reg(x,y,Q):
        return HistGradientBoostingRegressor(loss='squared_error',max_iter=1000,
            learning_rate=.05,max_depth=6,max_leaf_nodes=31,min_samples_leaf=20,
            max_bins=63,early_stopping=False,random_state=seed).fit(x,y).predict(Q)
    inner=np.full(len(tr),np.nan)
    for i,j in KFold(2,shuffle=True,random_state=seed+fold+1).split(tr):
        inner[j]=reg(x[tr[i]],y[tr[i]],x[tr[j]])
    assert np.isfinite(inner).all() and not np.intersect1d(g[tr],g[te]).size
    z=soft(inner,y[tr])
    one=reg(x[tr],y[tr],x[te])
    two=reg(x[tr],z,x[te])
    print(w,fold,'seconds',round(time.time()-start,1),flush=True)
    return pd.DataFrame(dict(origin=w,geneid=g[te],fold=fold,known=known[te].astype(int),pass1=one,pass2=two))
if __name__=='__main__':
    args=arguments(__doc__)
    O=args.out
    for w in ('P70','P90'):
        assert w in ('P70','P90')
        with ProcessPoolExecutor(max_workers=int(os.environ.get('JOBS','1'))) as pool:
            out=pd.concat(list(pool.map(fit,[(args.archive,w,i) for i in range(10)])))
        assert out.geneid.is_unique and len(out)==19283 and np.isfinite(out[['pass1','pass2']]).all().all()
        out.sort_values('geneid').to_csv(O/('adapted_'+w+'.tsv.gz'),index=False,sep='\t',float_format='%.17g')
