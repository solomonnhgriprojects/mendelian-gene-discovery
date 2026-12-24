"""Evaluate the 2015 scores against a 10-year FIRST PUBLICATION endpoint, with a sampling sensitivity.
The PLOS results are study context only; we have not imported historical MENDELSEEK model scores.
"""
from pathlib import Path
import sys,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from study import arguments
args=arguments(__doc__, design=True)
D=args.archive
O=args.out
def load(p):return pd.read_csv(p,sep='\t',float_precision='round_trip')
def save(df,name):df.to_csv(O/(name+'.tsv'),index=False,sep='\t',float_format='%.12g')
def stat(y,s):
    a=y[np.argsort(-s,kind='stable')]
    return dict(n=len(y),events=y.sum(),fraction=y.mean(),auroc=roc_auc_score(y,s),ap=average_precision_score(y,s),
        hits60=a[:60].sum(),enrich60=a[:60].mean()/y.mean(),hits100=a[:100].sum(),hits500=a[:500].sum(),hits1000=a[:1000].sum())
def window(w,stop):
    start=load(D/'catalog/cutoffs.tsv').set_index('label').cutoff[w]
    y=load(D/'catalog/pairs_final.tsv').groupby('geneid').disc_date.min()
    with np.load(D/'predictions/npz'/('new_'+w+'_ens.npz')) as z:
        f=pd.DataFrame(dict(geneid=z['g'],reference=z['s']))
    q=y.reindex(f.geneid)
    assert not (q<start).any()
    f['y']=q.lt(stop).astype(int).values
    return f
def joined(w, f):
    if args.matched:
        with np.load(D / "features/model_inputs_npz" / f"new_{w}.npz", allow_pickle=False) as z:
            assert np.array_equal(z["g"], f.geneid)
            events = z["y"]
        for model in ("temporal", "static"):
            t = load(args.matched.expanduser() / f"{w}_{model}.tsv")
            if not np.array_equal(t.event, events) or not np.isfinite(t.score).all():
                raise ValueError("Check matched row order and original interval labels")
            f["matched_" + model] = t.score.to_numpy()
    if args.two_pass:
        t = load(args.two_pass.expanduser() / f"adapted_{w}.tsv.gz")
        t = t.loc[(t.origin == w) & (t.known == 0), ["geneid","pass1","pass2"]]
        assert set(t.geneid) == set(f.geneid) and np.isfinite(t[["pass1","pass2"]]).all().all()
        f = f.merge(t, on="geneid", validate="one_to_one", how="left")
    return f

def run():
    # A cohort with the same event proportion illustrates the effect of control selection on AP.
    # No replacement in a draw. All positives retained. Complement for the 10-year endpoint includes
    # genes receiving their first eligible report after 2025.8635.
    cuts=load(D/'catalog/cutoffs.tsv').set_index('label').cutoff
    h=joined('P70',window('P70',cuts.P70+10));y=h.y.to_numpy()
    assert len(h)==16046 and y.sum()==1433
    scores=h.reference.to_numpy()
    cases=np.flatnonzero(y==1);controls=np.flatnonzero(y==0)
    count=round(len(cases)*4462/1584)
    rng=np.random.default_rng(20152025);R=[]
    for i in range(1000):
        take=np.sort(np.r_[cases,rng.choice(controls,size=count,replace=False)])
        R.append(stat(y[take],scores[take]))
    z=pd.DataFrame(R)
    save(z,'ten_year_control_draws')
    tab=pd.concat([z.mean(),z.median(),z.quantile(.025),z.quantile(.975)],axis=1)
    tab.columns=['mean','median','p025','p975'];save(tab.rename_axis('metric').reset_index(),'control_sampling')
    rows=[]
    for w,f in [('P70_10years',h),('P90_final',joined('P90',window('P90',cuts.NOW)))]:
        for name in f:
            if name in ['geneid','y']:continue
            rows.append(dict(evaluation=w,model=name,**stat(f.y.to_numpy(),f[name].to_numpy())))
    r=pd.DataFrame(rows);save(r,'horizon_comparison')
    print(r.round(4).to_string(index=False));print('control sampling (not confidence intervals)');print(tab.round(5))

if __name__=='__main__':run()
