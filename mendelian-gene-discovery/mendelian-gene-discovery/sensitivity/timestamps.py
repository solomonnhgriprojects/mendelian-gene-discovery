#!/usr/bin/env python3
"""Audit cutoff-specific PubMed filters, linked discovery PMIDs and Gene Ontology date stamps.
Usage: python timestamps.py ARCHIVE_ROOT --out NEW_DIRECTORY
The input must be the original trusted v2.6 archive (uses the bundled date parser).
All outputs contain only aggregate data.
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

from study import arguments, CODE
args=arguments(__doc__)
a=args.archive
sys.dont_write_bytecode=True
sys.path.insert(0,str(CODE))
from omim_lib import load_pmdates

def read(f,**kwargs):
    return pd.read_csv(a/f,sep='\t',**kwargs)

def src(f,**kwargs):
    return read('features/source_tables/'+f+'.tsv',**kwargs)

def save(rows,name):
    df=pd.DataFrame(rows)
    df.to_csv(args.out/('time_'+name+'.tsv'),index=False,sep='\t',float_format='%.12g')
    return df

def counts(x,gidx):
    return x.value_counts(sort=False).reindex(gidx,fill_value=0)

def terms(x,col,gidx):
    return x.groupby('geneid')[col].nunique().reindex(gidx,fill_value=0)

def validate(x,gidx,stored,name):
    assert np.allclose(np.log1p(x.reindex(gidx,fill_value=0)),stored[name],atol=1e-10,rtol=1e-9),name

pairs=read('catalog/pairs_final.tsv',usecols=['geneid','disc_pmid','disc_date','date_imputed'])
assert pairs.disc_pmid.notna().all() and not pairs.date_imputed.any()
pairs['disc_pmid']=pairs.disc_pmid.astype('int64')
assert pairs.groupby('disc_pmid').disc_date.nunique().max()==1
pdmap=pairs.groupby('disc_pmid').disc_date.min()
first=pairs.groupby('geneid').disc_date.min()
gids=src('genes',usecols=['geneid']).geneid
assert gids.is_unique
pairs=pairs[pairs.geneid.isin(gids)].copy()
pairs['first']=pairs.disc_date.eq(pairs.geneid.map(first))
cuts=read('catalog/cutoffs.tsv').set_index('label').cutoff
curve=read('intermediate/pmid_date_curve.tsv')
assert curve.date.is_monotonic_increasing
assert curve.pmid.is_monotonic_increasing
pubdate=pd.Series(load_pmdates(str(a/'intermediate')),dtype=float).dropna()
known_both=pdmap.index.intersection(pubdate.index)
date_discrepancy=((pdmap.loc[known_both]-pubdate.loc[known_both]).abs()>1e-6).sum()
go=src('go_ann')
comp={'IEA','IBA','ISS','ISO','ISA','ISM','IGC','RCA','IKR','IRD'}
go=go[(~go.evidence.isin(comp))&go.geneid.isin(gids)].copy()
lit=src('lit')
mouse=src('mouse')
mouse=mouse[mouse.geneid.isin(gids)]
ppi=src('ppi')
coh=read('curation/cohort/cohort_genes_all.tsv',usecols=['label','geneid','cohort_date','pmid'])
coh=coh[coh.geneid.isin(gids)]
assert lit.geneid.isin(gids).all() and ppi.a.isin(gids).all() and ppi.b.isin(gids).all()
sources={'literature':lit,'interactions':ppi,'GO':go,'mouse':mouse,'cohort':coh}
# Each paper has a single date in a given source filter. Use sorted arrays
# of distinct PMIDs for coverage, but check retained rows at full resolution.
ids={s:np.unique(z.pmid[z.pmid>0].values) for s,z in sources.items()}
date={s:pubdate.reindex(ix).values for s,ix in ids.items()}
assert coh.groupby('pmid').cohort_date.nunique().max()==1
cohort_dates=coh.groupby('pmid').cohort_date.min().reindex(ids['cohort']).values
summ=[]
scans=[]
golist=[]
for label,cut in cuts.items():
    print(label, flush=True)
    nextcut=cuts.shift(-1)[label]
    threshold=np.interp(cut,curve.date,curve.pmid)
    start_month=int(cut)*100+int(1+12*(cut-int(cut)))
    first_day=start_month*100+1
    stored=src('time_'+label,usecols=['geneid','lit_log_n','go_log_n_exp','go_log_n_terms','ppi_log_deg','ppi_log_deg_lt','mouse_log_n','dis_known']).set_index('geneid').reindex(gids)
    assert stored.dis_known.eq(first.reindex(gids).lt(cut).astype(int)).all()
    cand=gids[~gids.map(first).lt(cut)]
    positive=cand[cand.map(first).lt(nextcut)]
    future=pairs[pairs.disc_date.ge(cut)]
    next_events=future[future.disc_date.lt(nextcut)&future['first']]
    assert len(positive)==next_events.geneid.nunique()
    # Verify counts in the supplied source tables, prior to rank transforms.
    m=lit.pmid<threshold
    validate(counts(lit.geneid[m],gids),gids,stored,'lit_log_n')
    q=ppi[ppi.pmid<threshold]
    mlt=q[q.lowthroughput==1].drop_duplicates(['a','b'])
    e=q.drop_duplicates(['a','b'])
    for tb,col in [(e,'ppi_log_deg'),(mlt,'ppi_log_deg_lt')]:
        validate(counts(tb.a,gids)+counts(tb.b,gids),gids,stored,col)
    del q,e,mlt
    validate(terms(mouse[mouse.pmid<threshold],'mp',gids),gids,stored,'mouse_log_n')
    cg=coh[coh.cohort_date<cut]
    npapers=src('time4_'+label,usecols=['geneid','coh_n_papers']).set_index('geneid').coh_n_papers
    assert terms(cg,'label',gids).eq(npapers.reindex(gids)).all()
    cited=go[(go.pmid>0)&(go.pmid<threshold)]
    uncited=go[(go.pmid==0)&(go.date<=first_day)]
    retained=pd.concat([cited,uncited])
    validate(counts(cited.geneid,gids),gids,stored,'go_log_n_exp')
    original=terms(retained,'go',gids)
    validate(original,gids,stored,'go_log_n_terms')
    # Exclude the cutoff month itself from the flag so dates within that month
    # cannot be counted as late based on a rounding difference.
    late=cited[cited.date//100>start_month]
    timely=retained[retained.date//100<=start_month]
    loss=original-terms(timely,'go',gids)
    assert (loss>=0).all()
    golist.append(dict(origin=label,cutoff_month=start_month,n_go_pmid=len(cited),
                       n_go_no_pmid=len(uncited),n_later_month=len(late),row_fraction=len(late)/len(cited),
                       genes_later=late.geneid.nunique(),eligible=len(cand),eligible_later=cand.isin(late.geneid).sum(),
                       events=len(positive) if label!='NOW' else np.nan,
                       events_later=positive.isin(late.geneid).sum() if label!='NOW' else np.nan,
                       eligible_losing_terms=(loss.reindex(cand)>0).sum(),eligible_losing_all_terms=((loss.reindex(cand)>0)&(loss.reindex(cand)==original.reindex(cand))).sum(),
                       events_losing_terms=(loss.reindex(positive)>0).sum() if label!='NOW' else np.nan))
    out_of_time=[]
    gene_pmids=[]
    for s,df in sources.items():
        ix=ids[s]
        used=(ix<threshold) if s!='cohort' else (cohort_dates<cut)
        dt=date[s]
        available=np.isfinite(dt)
        after=used&(dt>=cut)
        omitted=(~used)&(dt<cut)
        # Measure at the paper level and again for matches to the same gene.
        paper_leaks=ix[used&np.isin(ix,future.disc_pmid)]
        out_of_time.extend(paper_leaks.tolist())
        late_pmids=ix[after]
        if len(late_pmids):
            d=df[df.pmid.isin(late_pmids)]
            flagged=np.union1d(d.a,d.b) if s=='interactions' else d.geneid.unique()
        else:
            flagged=[]
        if len(paper_leaks):
            d=df[df.pmid.isin(paper_leaks)]
            link=(pd.concat([d[['pmid','a']].rename(columns={'a':'geneid'}),d[['pmid','b']].rename(columns={'b':'geneid'})])
                  if s=='interactions' else d[['pmid','geneid']])
            direct=link.merge(future,left_on=['pmid','geneid'],right_on=['disc_pmid','geneid']).drop_duplicates(['pmid','geneid'])
            direct_next=direct[direct['first']&direct.disc_date.lt(nextcut)].geneid.unique()
        else:
            direct_next=[]
        gene_pmids.extend(direct_next)
        match=(used&available).sum()
        scans.append(dict(origin=label,source=s,unique_pmids_total=len(ix),unique_pmids_retained=used.sum(),
                          retained_with_dates=match,coverage=match/used.sum() if used.sum() else np.nan,
                          retained_dated_on_or_after=after.sum(),retained_dated_30d_or_more_after=(used&(dt>=cut+30/365)).sum(),
                          eligible_genes_linked_to_late_pmids=cand.isin(flagged).sum(),excluded_dated_before=omitted.sum(),
                          retained_any_future_catalog_pmids=len(paper_leaks),
                          next_event_genes_with_own_index_pmid=len(direct_next) if label!='NOW' else np.nan))
    summ.append(dict(origin=label,cutoff=cut,pmid_threshold_exclusive=threshold,beyond_curve=cut>curve.date.max(),
                     eligible=len(cand),events=len(positive) if label!='NOW' else np.nan,
                     future_coding_pairs=len(future),future_coding_pmids=future.disc_pmid.nunique(),
                     future_coding_pmids_below_threshold=future.disc_pmid[future.disc_pmid<threshold].nunique(),
                     future_all_genes_pmids_below_threshold=((pdmap>=cut)&(pdmap.index<threshold)).sum(),
                     retained_future_coding_pmids=len(set(out_of_time)),next_event_genes_with_own_index_pmid=len(set(gene_pmids)) if label!='NOW' else np.nan))
summary=save(summ,'discovery_overlap')
coverage=save(scans,'pmid_coverage')
gof=save(golist,'go_stamps')
