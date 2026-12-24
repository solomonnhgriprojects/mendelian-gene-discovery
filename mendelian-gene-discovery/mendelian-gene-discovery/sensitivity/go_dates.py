#!/usr/bin/env python3
"""Refit fixed sensitivity models with GO dates gated or GO excluded.
Usage: python go_dates.py ARCHIVE_ROOT --out NEW_DIRECTORY
Source of GO terms, features and fixed model settings: script 13 and the archived single-classifier experiment.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[key]='1'
import ast
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,roc_auc_score
from threadpoolctl import threadpool_limits

from study import arguments, CODE
args=arguments(__doc__)
a=args.archive
f=a/'features/source_tables'
cache=a/'features/model_inputs_npz'

def read(p,**kwargs):
    return pd.read_csv(p,sep='\t',**kwargs)

def save(df,name):
    df.to_csv(args.out/('time_'+name+'.tsv'),index=False,sep='\t',float_format='%.12g')

def setup_ontology():
    # Read the original literals without executing the archived model pipeline.
    tree=ast.parse((CODE/'13_build_timefeatures.py').read_text())
    literals={e.targets[0].id:ast.literal_eval(e.value) for e in tree.body
              if isinstance(e,ast.Assign) and isinstance(e.targets[0],ast.Name)
              and e.targets[0].id in ['flags','comp']}
    go=read(f/'go_ann.tsv')
    go=go[(~go.evidence.isin(literals['comp']))&go.geneid.isin(gids)].copy()
    anc={}
    for line in (f/'go_anc.tsv').read_text().splitlines():
        child,values=line.split('\t')
        anc[child]=values.split(',') if values else []
    terms=sorted(set(anc).union(go.go))
    idx={k:i for i,k in enumerate(terms)}
    child=[]
    parent=[]
    for k,term in enumerate(terms):
        v=anc.get(term,[])
        child.extend([k]*(1+len(v)))
        parent.append(k)
        parent.extend(idx[q] for q in v)
    adj=csr_matrix((np.ones(len(child),dtype=bool),(child,parent)),shape=(len(terms),len(terms)))
    mapping=pd.Series(np.arange(len(gids)),index=gids)
    go['g']=go.geneid.map(mapping)
    go['t']=go.go.map(idx)
    return go,adj,{f'go_{k}':idx[v] for k,v in literals['flags'].items()}

def rebuild(rows,cut):
    """Recalculate all GO features at all genes including known genes, before ranking."""
    n=len(gids)
    known=(dates<cut).astype(float)
    recent=((dates<cut)&(dates>=cut-5)).astype(float)
    direct=csr_matrix((np.ones(len(rows),dtype=bool),(rows.g,rows.t)),shape=(n,adj.shape[0]))
    cols={}
    cols['go_log_n_exp']=np.log1p(np.bincount(rows.g[rows.pmid>0],minlength=n).astype(float))
    cols['go_log_n_terms']=np.log1p(np.diff(direct.indptr).astype(float))
    expanded=direct@adj
    expanded.sort_indices()
    g,t=expanded.nonzero()
    nterm=np.bincount(t,minlength=adj.shape[0]).astype(float)
    sel=(nterm[t]>=5)&(nterm[t]<=2000)
    for name,d in [('go_gba_max',known),('go_gba_recent_max',recent)]:
        count=np.bincount(t,weights=d[g],minlength=adj.shape[0])
        rate=(count[t]-d[g]+5*d.mean())/(nterm[t]-1+5)
        v=np.full(n,-1.)
        np.maximum.at(v,g[sel],rate[sel])
        v[v<0]=np.nan
        cols[name]=v
        if name=='go_gba_max':
            z=pd.DataFrame({'g':g[sel],'rate':rate[sel]}).sort_values(['g','rate'],ascending=[True,False])
            cols['go_gba_top5']=z.groupby('g').head(5).groupby('g').rate.mean().reindex(range(n)).values
    for name,term in flags.items():
        v=np.zeros(n)
        v[g[t==term]]=1
        cols[name]=v
    return pd.DataFrame(cols,index=gids)[go_cols]

def ranks(data):
    # Reproduce the original TSV roundtrip before applying percentile ranks.
    d=read(StringIO(data.to_csv(sep='\t',index=False)))
    d.index=gids
    d[go_cols[:5]]=d[go_cols[:5]].rank(pct=True)
    return d.astype('float32')

def scores(x,y,q):
    clf=HistGradientBoostingClassifier(max_iter=105,learning_rate=.065,max_leaf_nodes=11,
                                        min_samples_leaf=65,l2_regularization=3,max_bins=63,
                                        max_features=.65,early_stopping=False,random_state=31)
    return clf.fit(x,y).predict_proba(q)[:,1]

def metrics(y,s):
    ys=y[np.argsort(-s,kind='stable')]
    return dict(n=len(y),positive=y.sum(),auroc=roc_auc_score(y,s),ap=average_precision_score(y,s),
                p100=ys[:100].mean(),p500=ys[:500].mean(),r1000=ys[:1000].sum()/sum(y),r2000=ys[:2000].sum()/sum(y))

cuts=read(a/'catalog/cutoffs.tsv').set_index('label').cutoff
wins=list(cuts.index[:-1])
curve=read(a/'intermediate/pmid_date_curve.tsv')
gids=read(f/'genes.tsv',usecols=['geneid']).geneid.to_numpy()
dates=read(a/'catalog/pairs_final.tsv',usecols=['geneid','disc_date']).groupby('geneid').disc_date.min().reindex(gids).values
all_cols=(cache/'columns.txt').read_text().splitlines()
go_cols=[c for c in all_cols if c.startswith('go_')]
mask=np.array([c in go_cols for c in all_cols])
go,adj,flags=setup_ontology()
mats={}
replay=[]
for w in wins:
    c=cuts[w]
    thr=np.interp(c,curve.date,curve.pmid)
    month=int(c)*100+int(1+12*(c-int(c)))
    original=go[((go.pmid>0)&(go.pmid<thr))|((go.pmid==0)&(go.date<=month*100+1))]
    prior=original[(original.date>0)&(original.date//100<month)]
    replayed=rebuild(original,c)
    raw=read(f/f'time_{w}.tsv',usecols=['geneid']+go_cols).set_index('geneid').loc[gids,go_cols]
    assert np.allclose(replayed.values,raw.values,atol=1e-12,rtol=1e-12,equal_nan=True)
    audited=ranks(replayed)
    gated=ranks(rebuild(prior,c))
    with np.load(cache/f'new_{w}.npz',allow_pickle=False) as z:
        gene=z['g']
        y=z['y']
        x=z['X']
    # Ensure the independent raw rebuild also reproduces every GO column in the model inputs.
    delta=~np.isclose(audited.loc[gene].values,x[:,mask],atol=0,rtol=0,equal_nan=True)
    if delta.any():
        raise RuntimeError(f'{w} failed GO matrix verification: {delta.sum()} elements')
    q=gated.loc[gene].values
    changed=~np.isclose(q,x[:,mask],atol=0,rtol=0,equal_nan=True)
    replay.append(dict(origin=w,n_features=int(mask.sum()),n_candidates=len(y),n_mismatches=delta.sum(),
                       original_rows=len(original),retained_prior_month_rows=len(prior),affected_after_ranking=changed.any(axis=1).sum()))
    mats[w]=(x,y,gene,q)
    print('GO verified',w,replay[-1],flush=True)
save(pd.DataFrame(replay),'go_rebuild')
del go,adj
rows=[]
test_predictions=[]
with threadpool_limits(limits=1):
    for i in range(3,len(wins)):
        w=wins[i]
        tr=wins[i-3:i]
        x=np.vstack([mats[t][0] for t in tr])
        y=np.concatenate([mats[t][1] for t in tr])
        q,Y,g,alt=mats[w]
        q=q.copy()
        preds=pd.DataFrame({'origin':w,'geneid':g,'label':Y})
        for model in ['as_archived','prior_month','no_GO']:
            if model=='prior_month':
                x[:,mask]=np.vstack([mats[t][3] for t in tr])
                q[:,mask]=alt
            keep=(~mask) if model=='no_GO' else np.ones(len(mask),dtype=bool)
            s=scores(x[:,keep],y,q[:,keep])
            preds[model]=s
            rows.append(dict(origin=w,model=model,n_features=keep.sum(),**metrics(Y,s)))
            print(rows[-1],flush=True)
        test_predictions.append(preds)
res=pd.DataFrame(rows)
save(res,'go_sensitivity')
pd.concat(test_predictions,ignore_index=True).to_csv(args.out/'time_go_scores.tsv.gz',index=False,sep='\t',float_format='%.15g',compression={'method':'gzip','mtime':0})
