"""Optional, local audit for researchers authorized to hold archived study inputs.
Use --help for input filenames and settings. Reports may contain sensitive information.
The public, archive-free entry point is reproduce.py.
"""
from models.trees import HistGBM, _reference_exp
from models.fit import scalar_exp, numeric_check
import argparse
import os, sys, re, io, math, json, gzip, time, zipfile, hashlib, csv, html, platform
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
try:
    import numpy as np, pandas as pd, scipy, scipy.stats as stats, sklearn, openpyxl
    from sklearn.metrics import roc_auc_score, average_precision_score
except ImportError as exc:
    raise ImportError("Install the analysis packages once in this Python environment with "
                      "pip install numpy pandas scipy scikit-learn openpyxl, then rerun.") from exc

def prefix(archive, end):
    matches = [k for k in archive.namelist() if k.endswith(end) and "__MACOSX" not in k]
    if len(matches) != 1:
        raise ValueError("Expected one archive member ending in "+end)
    return matches[0][:-len(end)]

def read(path):
    b = source.read(base + path)
    return gzip.decompress(b) if path.endswith(".gz") else b

def V(path):
    return verification.read(vbase + path)

def parse_tsv(b, **kw):
    opts = dict(sep="\t",float_precision="round_trip",low_memory=False)
    opts.update(kw)
    return pd.read_csv(io.BytesIO(b), **opts)

def frame(path, **kw):
    return parse_tsv(read(path), **kw)

def vt(path, **kw):
    b = V(path)
    return parse_tsv(gzip.decompress(b) if path.endswith(".gz") else b, **kw)

def arrays(path, keys):
    with np.load(io.BytesIO(read(path+".npz")), allow_pickle=False) as a:
        return tuple(a[k] for k in keys)

def inputs(name, keys="Xyg"):
    return arrays("features/model_inputs_npz/"+name,keys)

def saved(name):
    return arrays("predictions/npz/"+name,"gys")

def analysis(name):
    return frame("results/analysis/"+name+".tsv")

def mask_for_match(cols):
    omitted = ("dis_","go_gba_","ppi_n_dis","ppi_frac_dis","ppi_rwr","para_dis_",
               "para_n_dis","coexp_","fam_dis_","fam_recent_","huri_n_dis","huri_frac_",
               "bioplex_n_dis","bioplex_frac_","coess_frac_","coess_wsum_")
    return np.array([not c.startswith(omitted) for c in cols])

def ordered(s):
    return np.argsort(-np.asarray(s),kind="stable")

def metrics(y,s):
    # Original full-model convention: stable order for AP and top-k counts, midranks for AUROC.
    y = np.asarray(y).astype(int)
    d = y[ordered(s)]
    ap = (d*d.cumsum()/np.arange(1,len(d)+1)).sum()/d.sum()
    return [len(d),int(d.sum()),d.mean(),roc_auc_score(y,s),ap,
            *[int(d[:k].sum()) for k in (100,500,1000,2000)]]

def compound_scores(predictions):
    return sum(stats.rankdata(x)/len(x) for x in predictions)


# Release checksums and worksheet sizes identify workbook versions, not scientific correctness.
fingerprint = {
    1: ('5f09e9c19f7f54291e48895aeed21b64f88b42294064fe78da64d33fd367e565', {'1': 6564, '1a': 29, '1b': 10, '1c': 16, '1d': 14, '1e': 15, '1f': 200}),
    2: ('4e91b0d9f7c0131356711cac532dc106561cda434cdac01c973558ecf785b3c3', {'2': 17}),
    3: ('9d9b8352647250c217f2772f70fea8eb8e9fe097e2d5a1fad7182636e6a30a45', {'3': 35, '3a': 13, '3b': 3589, '3c': 5}),
    4: ('0a107d7a90d90f5863e4d4edce2d0818ed4f627204129e67b1315f5c707cdc8c', {'4': 7, '4a': 7, '4b': 12}),
    5: ('0a2be4ba8482423a593c2d9fe9726b4774826528e09c7bfc31f7776d98de8572', {'5': 276, '5a': 19}),
    6: ('8720d96296b9831d76c3e5358ce8510ed94d022ba5bdf6e99228af31889bd72d', {'6a': 27, '6b': 6, '6c': 18, '6d': 12, '6e': 4, '6f': 24, '6g': 5, '6h': 3, '6i': 16522, '6j': 16046, '6k': 15569, '6l': 15068}),
    7: ('612f52e6509fe5acab2150bac935a85e44c1972e9c28690871eca2e5c244e207', {'7a': 19, '7b': 40, '7c': 39}),
    8: ('1c4b8dfb9b62d1414866f487c7a65164b2c055f2f1d7adbd16c259c88bc5a7c0', {'8a': 10, '8b': 4, '8c': 23, '8d': 25, '8e': 25}),
    9: ('421cd358c9845b62288f48655c4b878c561ecb25bb66520f04ac9b34a0a11e32', {'9a': 8, '9b': 12, '9c': 10, '9d': 20, '9e': 11, '9f': 2, '9g': 4, '9h': 3}),
    10: ('de1ca213823dcaa972b2c0452e06264523353df840b3a14ec47482581df862e0', {'10a': 471, '10b': 21, '10c': 148, '10d': 15068, '10e': 19283, '10f': 4215}),
    11: ('35c0e0cd4457e5ad77165c8e41c6fca74ade1f2c0cc474c8c47f94447774966a', {'11a': 14597, '11b': 6, '11c': 12, '11d': 13, '11e': 500}),
    12: ('239f8972462068d6f3b644e58b8c6314a8af71ad16a58cf551c5302dcff548de', {'12': 4686}),
    13: ('9515790f1f581e43df673bcd8af3deb01dcc45f4f6c717114e2a4fe941eb0d1e', {'13a': 8, '13b': 8, '13c': 5}),
    14: ('251a76fd7e07cea352bdbe654c6a95ef70c7cf94b4ae1463127058222c55f0cf', {'14a': 70, '14b': 8, '14c': 32, '14d': 3, '14e': 7}),
    15: ('336ef30954b67b9b2c4094eedaf22e209a93b6e69e9e62c4ee2ccbfa9f85c381', {'15': 32}),
    16: ('4006122c07b50e5fb775445b554cb3a595d720d0fc021c8d40e562c73ea9eab1', {'16a': 18, '16b': 3, '16c': 7, '16d': 1303}),
    17: ('a2358039e496db630ff3b78f83a41b9430f3c17d161e524656e244b2203828b6', {'17a': 12, '17b': 35, '17c': 7, '17d': 12, '17e': 16, '17f': 276, '17g': 35, '17h': 7}),
    18: ('764384a295deb4efb089569283651f9702916fcad529e1dc76f88c3547bdf9b3', {'18a': 12, '18b': 10, '18c': 3}),
}

def fmt(x):
    if isinstance(x,(np.floating,float)):
        return f"{x:.14g}"
    return str(x)

def record(status,kind,label,observed="",expected="",tol=""):
    records.append(dict(Section=section,Method=kind,Check=label,Observed=fmt(observed),
                        Expected=fmt(expected),Tolerance=fmt(tol),Status=status))
    if status!="PASS":
        print(" ",status,label,fmt(observed),fmt(expected),flush=True)

def check(label,got,expected,tol=0,kind="Recalculated"):
    if isinstance(got,(str,bool,np.bool_)) or isinstance(expected,(str,bool,np.bool_)):
        ok=bool(got==expected)
    else:
        ok=math.isfinite(float(got)) and abs(float(got)-float(expected))<=tol
    record("PASS" if ok else "FAIL",kind,label,got,expected,tol)
    return ok

def skip(label,reason):
    record("SKIP","Coverage",label,reason)

def note(message):
    if message not in notes:
        notes.append(message)
        print("  Note:",message)

def run(label,fn):
    global section
    section=label
    n=len(records)
    print("\n"+label,flush=True)
    result=None
    try:
        result=fn()
    except Exception as e:
        import traceback
        last=traceback.extract_tb(e.__traceback__)[-1]
        record("ERROR","Execution",f"{type(e).__name__} in {last.name}, line {last.lineno}",
               "See the local console for the traceback.")
        traceback.print_exc()
    counts=Counter(x["Status"] for x in records[n:])
    print(" ",", ".join(str(v)+" "+k for k,v in sorted(counts.items())),flush=True)
    return result

@lru_cache(maxsize=5)
def workbook(number):
    if release is None or number not in sheets:
        return {}
    z=openpyxl.load_workbook(io.BytesIO(release.read(sheets[number])),read_only=True,data_only=True)
    try:
        out={}
        for title in z.sheetnames:
            if not re.fullmatch(r"S[0-9]+[a-z]?",title):
                continue
            rows=iter(z[title].values)
            names=next(rows)
            out[title[1:]]=pd.DataFrame.from_records(rows,columns=names)
        return out
    finally:
        z.close()

def book(code):
    if release is None:
        return None
    return workbook(int(re.match(r"\d+",code)[0])).get(code)

def integrity():
    check("Released Excel workbooks",len(sheets),18,kind="Integrity")
    for n,(digest,expected) in fingerprint.items():
        if n in (1,6,11,16):
            print("  Reading Data S"+str(n)+" through S"+str(min(n+4,18)),flush=True)
        if n not in sheets:
            check("Data S"+str(n)+" present",False,True,kind="Integrity")
            continue
        got=hashlib.sha256(release.read(sheets[n])).hexdigest()
        check("Data S"+str(n)+" · identical file to reference release",got==digest,True,kind="Integrity")
        tab=workbook(n)
        check(f"Data S{n} · worksheet IDs",set(tab)==set(expected),True,kind="Integrity")
        for k,v in expected.items():
            check("Data S"+k+" · data rows",len(tab[k]) if k in tab else -1,v,kind="Integrity")
    if any(r["Status"]=="FAIL" and r["Method"]=="Integrity" for r in records):
        note("A file integrity difference may mean a workbook was re-saved. Check numerical comparisons separately.")

def open_private(p):
    global verification,vbase
    with zipfile.ZipFile(p) as outer:
        paths=[x for x in outer.namelist() if x.endswith("AJHG_Verification.zip") and "__MACOSX" not in x]
        v=zipfile.ZipFile(io.BytesIO(outer.read(paths[0]))) if paths else zipfile.ZipFile(p)
    vbase=prefix(v,"results/cross_scores.tsv.gz")
    verification=v
    check("Private verification archive located",True,True,kind="Integrity")

def open_public(p):
    global release,sheets
    z=zipfile.ZipFile(p)
    sheets={}
    for path in z.namelist():
        m=re.match(r"Data_S(\d+)_.*\.xlsx$",Path(path).name)
        if m and "__MACOSX" not in path:
            number=int(m[1])
            if number in sheets:
                raise ValueError("Duplicate released workbook number")
            sheets[number]=path
    release=z
    integrity()

def counts_by(column):
    d=defaultdict(Counter)
    for r in records:
        d[r[column]][r["Status"]]+=1
    return d

def report():
    totals=Counter(r["Status"] for r in records)
    statuses=["PASS","FAIL","ERROR","SKIP"]
    print("\nAudit totals:",", ".join(f"{totals[k]:,} {k}" for k in statuses))
    print("Checks include multiple comparisons of the same result. Counts are not independent findings.")
    for method,c in counts_by("Method").items():
        print(" ",method,dict(c))
    print("\nSelected comparisons  |  Observed  |  Expected")
    for r in records:
        if r["Check"] in highlights:
            print(r["Check"],"|",r["Observed"],"|",r["Expected"],r["Status"])
    if totals["FAIL"] or totals["ERROR"]:
        print("Review discrepancies and execution errors first. Model refits can differ across numerical environments.")
    if totals["SKIP"]:
        print("Some checks were skipped. See the coverage rows.")
    out=options.out/("AJHG_audit_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    try:
        out.mkdir(parents=True)
    except OSError:
        raise
    with (out/"checks.csv").open("w",newline="",encoding="utf-8-sig") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    environment=f"Python {platform.python_version()} · NumPy {np.__version__} · pandas {pd.__version__} · SciPy {scipy.__version__} · scikit-learn {sklearn.__version__} · openpyxl {openpyxl.__version__}"
    render_html(out/"report.html",totals,environment)
    print("\n",environment,"\nLocal reports:",out/"report.html","and",out/"checks.csv",sep="\n")
    return out

highlights={"S1c nuclear pairs","S1c phenotypes","S1c genes and loci","S1c genes in prediction set",
    "Prospective new · identical rank positions","Prospective known · identical rank positions","Any pair · identical rank positions",
    "Table 1 · First report · AUROC","Table 1 · First report · AP","Table 1 · First report · hits at 500",
    "Table 1 · Any new pair · AUROC","Table 1 · Additional phenotype · AUROC",
    "Fig 2 / Table S1 P90 AUROC temporal","Fig 2 / Table S1 P90 AUROC static",
    "Fig 2 / Table S1 P90 top 500 temporal","Fig 2 / Table S1 P90 top 500 static",
    "Full model after exclusion · top 500","Figure 4A · only_constraint AUROC","Figure 4B · maximum decrease",
    "Full temporal · identical rank positions","Matched temporal · identical rank positions",
    "Matched static, within folds · identical rank positions","Evidence or lead among top 500"}


def render_html(path,totals,environment):
    esc=lambda x:html.escape(str(x),quote=True)
    def table(rows,fields,ident=""):
        buf=[f'<div class="scroll"><table id="{ident}"><thead><tr>']
        buf.extend("<th>"+esc(x)+"</th>" for x in fields)
        buf.append("</tr></thead><tbody>")
        for r in rows:
            buf.append('<tr class="'+esc(r["Status"])+'">')
            for col in fields:
                part=esc(r[col])
                if col=="Status":
                    part="<b>"+part+"</b>"
                buf.append("<td>"+part+"</td>")
            buf.append("</tr>")
        buf.append("</tbody></table></div>")
        return "".join(buf)
    keys=["Check","Observed","Expected","Status"]
    out=["""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>AJHG | Numerical verification</title><style>
    *{box-sizing:border-box}body{font:15px/1.5 system-ui,sans-serif;color:#162e43;background:#f5f7f8;margin:0}
    main{max-width:1240px;padding:2rem;margin:auto}header{border-top:6px solid #136d68;padding:1.2rem 0}
    .kicker{color:#166d67;font-weight:700;letter-spacing:1.4px;font-size:.8rem}h1{font-size:clamp(26px,4vw,42px);line-height:1.12;margin:12px 0}
    h2{line-height:1.2;font-size:1.35rem;margin:2rem 0 .8rem}p,li{max-width:92ch}small{color:#465f73}
    .stats{display:flex;gap:12px;flex-wrap:wrap}.stat{padding:14px 20px;border:1px solid #d5dee3;background:#fff;flex:1;min-width:110px}
    .stat strong{display:block;font-size:1.8rem}b{font-size:.77rem;letter-spacing:.03em}.PASS b,.PASS strong{color:#08735e}
    .FAIL b,.FAIL strong,.ERROR b,.ERROR strong{color:#ab2d24}.SKIP b,.SKIP strong{color:#865009}
    .scroll{max-width:100%;overflow:auto;border:1px solid #d4dee2;background:white;margin-bottom:1rem}
    table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
    th,td{padding:9px 12px;vertical-align:top;text-align:left;border-bottom:1px solid #dce5e8}
    th{background:#1d3b52;color:white;white-space:nowrap}td:first-child{min-width:185px}
    tr:nth-child(even){background:#f5f9f9}tr.FAIL,tr.ERROR{background:#fff0eb}tr.SKIP{background:#fff7e7}
    input,select{max-width:100%;font:inherit;padding:8px;border:1px solid #8198a4;border-radius:4px;background:white}
    .tools{display:flex;gap:.7rem;flex-wrap:wrap;align-items:center;margin-bottom:1rem}#all td:nth-child(3){min-width:225px}
    details{margin:1rem 0}summary{cursor:pointer;font-weight:650}code{overflow-wrap:anywhere}#all th{position:sticky;top:0}
    .tools+.scroll{max-height:77vh}@media(max-width:600px){main{padding:1rem}}@media print{.tools{display:none}.scroll{max-height:none!important;overflow:visible}table{font-size:9px}td,th{padding:3px}td{min-width:0!important}}
    </style></head><body><main><header><div class="kicker">AJHG &nbsp; / &nbsp; PRIVATE ANALYSIS</div>
    <h1>Mendelian gene discovery</h1><div>Numerical verification &nbsp; · &nbsp; Study snapshot, December 2026</div></header>
    <div class="stats">"""]
    for k,name in zip(("PASS","FAIL","ERROR","SKIP"),("Passed","Differences","Errors","Skipped")):
        out.append(f'<div class="stat {k}">{name}<strong>{totals[k]:,}</strong></div>')
    out.append("</div><p>Several checks can apply to one result. A skipped row may cover an entire analysis. Review differences, execution errors and missing inputs before interpreting the totals.</p>")
    problems=[r for r in records if r["Status"]!="PASS"]
    if problems:
        out+=["<h2>Items to review</h2>",table(problems,["Section"]+keys)]
    if notes:
        out.append("<ul>"+"".join("<li>"+esc(x)+"</li>" for x in notes)+"</ul>")
    out+=["<h2>Selected results</h2>",table([r for r in records if r["Check"] in highlights],keys)]
    out.append("""<h2>How to read the checks</h2>
    <ul><li><strong>Recalculated</strong> covers counts, effect estimates, tests and intervals derived from archived rows, labels and scores. Reference values come from the specified drafts, archived results or supplied tables. The code does not parse later Word revisions.</li>
    <li><strong>Refit</strong> checks retraining on archived feature matrices with the project’s tree algorithm. The full model uses scalar exponentiation and the matched models use NumPy exponentiation. Software and hardware can change nearly tied splits and subsequent rankings.</li>
    <li><strong>Cross-check</strong> compares stored records or summaries. <strong>Integrity</strong> checks file identity and structure. The Figure 3 graphical comparison uses digitized confidence limits within a 1.5-pixel tolerance.</li>
    <li>Average precision follows each analysis’s tie convention. Full-model analyses use stable rank order and matched analyses use grouped thresholds. An absolute tolerance of 0.0005 corresponds to a value shown to three decimal places. Matrix comparisons report the discrepancy count or the maximum error.</li>
    <li>The audit does not repeat article adjudication, searches, or external database construction. The optional extra fits compare the any-pair scores and both prospective rankings with the archives. Future discovery outcomes remain unknown. Ablation and earlier-interval estimates use saved predictions. Data S15 receives only metadata checks.</li></ul>""")
    out.append("<details><summary>Inputs and software</summary><p>"+esc(environment)+"</p>")
    for file,digest in inputs_used:
        out.append("<p>"+esc(file)+"<br><small>SHA-256 &nbsp; <code>"+esc(digest)+"</code></small></p>")
    out.append("</details><h2>All comparisons</h2><div class='tools'><input id='query' placeholder='Find a term or table' aria-label='Find a term or table'>")
    for col in ("Method","Status","Section"):
        out.append(f"<select id='{col}' aria-label='{col}'><option value=''>All {col.lower()}s</option>".replace("statuss","statuses"))
        out.extend("<option>"+esc(k)+"</option>" for k in counts_by(col))
        out.append("</select>")
    out+=["<small id='shown'></small></div>",table(records,list(records[0]),"all")]
    out.append("""<script>
    const el=id=>document.getElementById(id), rows=[...el('all').tBodies[0].rows];
    function filterChecks(){
      const q=el('query').value.trim().toLowerCase();
      let n=0;
      for(const r of rows){
        const ok=(!q||r.textContent.toLowerCase().includes(q))&&
          ['Section','Method','Status'].every((id,i)=>!el(id).value||el(id).value===r.cells[[0,1,6][i]].textContent);
        r.hidden=!ok;if(ok)n++;
      }
      el('shown').textContent=n+' of '+rows.length+' checks';
    }
    for(const id of ['Section','Method','Status','query'])el(id).addEventListener('input',filterChecks);
    filterChecks();</script></main></body></html>""")
    path.write_text("".join(out),encoding="utf-8")


def _catalog_cells(sheet, values, start=0):
    """Compare numeric fields in the published order, including missing cells."""
    d = book(sheet)
    if d is None:
        return
    a = np.asarray(values, dtype=float)
    b = d.iloc[:, start:start+a.shape[1]].to_numpy(dtype=float)
    same = a.shape == b.shape
    check('Data S'+sheet+' numeric dimensions', int(same), 1, kind='Cross-check')
    if same:
        # Zero absolute tolerance matters for the very small historical P values.
        bad = ~np.isclose(a, b, atol=0, rtol=1e-9, equal_nan=True)
        check('Data S'+sheet+' differing numeric cells', int(bad.sum()), 0, kind='Cross-check')


def check_catalog():
    pairs = q.sort_values(['geneid','disc_date','disc_pmid','pheno_mim']).copy()
    pairs['pair_key'] = [f'P{i:04}' for i in range(1, len(pairs)+1)]
    study = pairs[pairs.geneid.isin(genes.index)]
    all_pairs = frame('catalog/omim_pairs_dated.tsv')
    added = pairs.disc_rule.str.startswith('added').sum()
    excluded_log = frame('catalog/final_pmid_excluded.tsv')
    excluded = len(excluded_log) + (all_pairs.geneid == 4508).sum()
    routes = ['automatic; 3 independent methods agree', 'automatic; agrees with citation-overlap method',
              'automatic; agrees with Ehrhart et al. 2021', 'careful review', 'careful review + PubMed search',
              'careful review (manual compilation)', 'careful review (cohort-first)',
              'simultaneous reports (lowest PMID)', 'user-verified',
              'added (missing from NCBI file; manual compilation)']
    codes = dict(zip(routes, 'A1 A2 A3 R1 R2 R3 C1 T1 E1 M1'.split()))
    counts = pairs.disc_rule.value_counts().reindex(routes,fill_value=0)
    check('Figure S1A original candidates', len(all_pairs)-added, 7420)
    check('Figure S1A additional links', added, 31)
    check('Figure S1A total screened', len(all_pairs), 7451)
    check('Figure S1A screening imbalance', len(all_pairs)-excluded-len(pairs), 0)
    retained = all_pairs[all_pairs.excluded_reason.isna() & all_pairs.geneid.ne(4508)]
    def entries(df):
        return set(zip(df.geneid,df.pheno_mim,df.disc_pmid))
    check('Figure S1A screened vs retained key differences',len(entries(retained)^entries(pairs)),0)
    check('S1 repeated pair keys', pairs.duplicated(['geneid','pheno_mim']).sum(), 0)
    check('S1 missing dates or PMIDs', pairs[['disc_date','disc_pmid']].isna().any(axis=1).sum(), 0)
    check('Figure S1B prediction universe', genes.index.nunique(), 19283)
    check('Figure S1B prediction pairs', len(study), 6514)
    check('S1b assignments with known route', counts.sum(), len(pairs))
    _catalog_cells('1b',counts.to_numpy()[:,None],2)
    pub = book('1')
    if pub is not None:
        for field, derived in [('Study pair',pairs.pair_key), ('NCBI Gene ID',pairs.geneid),
                               ('Index PMID',pairs.disc_pmid), ('HGNC symbol',pairs.geneid.map(genes)),
                               ('First for gene',np.where(pairs.disc_date.eq(pairs.groupby('geneid').disc_date.transform('min')),'Yes','No')),
                               ('Route',pairs.disc_rule.map(codes))]:
            left = pd.Series(derived).reset_index(drop=True)
            right = pub[field].reset_index(drop=True)
            if field in ('Index PMID','NCBI Gene ID'):
                left, right = left.astype(float), right.astype(float)
            check('S1 differing '+field+' rows', (~(left.eq(right)|(left.isna() & right.isna()))).sum(), 0, kind='Cross-check')
        _catalog_cells('1',pairs[['disc_date']],5)
    exc = book('2')
    if exc is not None:
        check('S2 total exclusions',exc['Excluded pairs'].sum(),excluded,kind='Cross-check')
        # Match the most specific reason prefixes before the more general ones.
        groups = [('OMIM susceptibility',), ('somatic (tumour)',), ('OMIM non-disease',),
                  ('somatic','acquired','5q-'), ('general cancer','susceptibility allele /'),
                  ('association','susceptibility','type 1 diabetes'), ('removed by user',),
                  ('quantitative',), ('pharmacogenetic',), ('alloimmune',), ('common',),
                  ('type 2 diabetes',), ('promoter',), ('no evidence',), ('single family',), ('contiguous',)]
        hits = Counter(next((i for i,g in enumerate(groups) if reason.startswith(g)),-1)
                       for reason in excluded_log.reason)
        _catalog_cells('2',[[hits[i]] for i in range(len(groups))]+[[all_pairs.geneid.eq(4508).sum()]],1)

    decisions = frame('curation/review_merged/decisions.tsv')
    nuclear = decisions.loc[decisions.geneid != 4508]
    check('S1d duplicate review keys',nuclear.duplicated(['geneid','pheno_mim']).sum(),0)
    rows = []
    for t in [decisions,nuclear]:
        stage = t._file.str.split('/').str[0]
        for group in ['pilot_agent.jsonl','round1','round2','round3','round4','qa',None]:
            s = t if group is None else t[stage == group]
            rows.append([len(s)]+[s.decision.eq(k).sum() for k in ['auto_ok','changed','none_found']])
    _catalog_cells('1d',rows,2)
    check('Review proposals accepted',rows[-1][1],1842)
    check('Review found no report',rows[-1][3],23)

    cohort = frame('curation/cohort/cohort_genes_all.tsv')
    mt = cohort.gene.str.startswith('MT-',na=False)
    earlier = frame('curation/cohort/cohort_matches.tsv')
    check('S3a non-earlier papers in comparison file',(~earlier.cohort_date.lt(earlier.date)).sum(),0)
    review = pd.DataFrame([json.loads(line) for i in range(1,8)
                           for line in read(f'curation/adjudication/cohort/c_{i:02d}.jsonl').decode('utf-8-sig').splitlines()
                           if line.strip()])
    ranked = earlier.drop_duplicates(['omim','geneid'])[['omim','geneid']].copy()
    ranked['id'] = ranked.omim.astype(str)+'|'+ranked.geneid.astype(str)
    ranked = ranked.merge(review[['id','decision']],on='id',validate='1:1').merge(
        pairs[['pheno_mim','geneid','disc_rule','disc_pmid']],left_on=['omim','geneid'],right_on=['pheno_mim','geneid'],validate='1:1')
    ranked['credit'] = np.select([ranked.disc_rule.eq('careful review (cohort-first)'),
                                  ranked.disc_rule.eq('user-verified') & ranked.disc_pmid.isin(cohort.pmid)],
                                  ['Review','Expert'],default='None')
    for label,count in [('cohort_first',108),('keep',170),('unclear',2)]:
        check('S3a initial decision '+label,ranked.decision.eq(label).sum(),count)
    review_counts = Counter(zip(ranked.decision,ranked.credit))
    _catalog_cells('3c',[[review_counts[key]] for key in [('cohort_first','Expert'),('cohort_first','None'),
                           ('cohort_first','Review'),('keep','None'),('unclear','Expert')]],2)
    cited = pairs[pairs.disc_pmid.isin(cohort.pmid)]
    credits = cited[cited.disc_rule.isin(['careful review (cohort-first)','user-verified'])]
    check('S3a cohort entries screened',len(cohort),3589)
    check('S3a mitochondrial entries',mt.sum(),4)
    check('S3a earlier citations',len(earlier),402)
    check('S3a cohort papers credited in expert review',credits.disc_rule.eq('user-verified').sum(),3)
    check('S3a pairs citing any cohort paper',len(cited),186)
    counts1 = [len(pairs),pairs.pheno_mim.nunique(),pairs.geneid.nunique(),
               pairs.loc[pairs.gene_type.eq('protein-coding'),'geneid'].nunique(),study.geneid.nunique(),
               pairs.disc_pmid.nunique(),excluded,pairs.provisional.sum(),
               frame('catalog/final_pmid_table.tsv').simultaneous.notna().sum(),len(nuclear),
               nuclear.decision.eq('changed').sum(),counts.iloc[3:6].sum(),cohort.pmid.nunique(),
               (~mt).sum(),len(earlier.drop_duplicates(['omim','geneid'])),len(credits)]
    for nm,x,y in zip(['nuclear pairs','phenotypes','genes and loci','coding genes','genes in prediction set',
                        'unique PMIDs','excluded pairs','provisional pairs','simultaneous papers',
                        'reviewed pairs','revised proposals','final noncohort review routes','cohort papers',
                        'nuclear entries','distinct cohort comparisons','cohort credits'],counts1,
                       [6564,6465,4723,4689,4686,6006,887,617,330,2206,341,2037,35,3585,280,109]):
        check('S1c '+nm,x,y)
    _catalog_cells('1c',np.array(counts1)[:,None],2)
    pub = book('3')
    if pub is not None:
        rows = []
        for pmid in pub.PMID.astype(int):
            sub = cohort[cohort.pmid == pmid]
            removed = mt.loc[sub.index].sum()
            cg = credits[credits.disc_pmid == pmid]
            expert = cg.disc_rule.eq('user-verified').sum()
            rows.append([len(sub),removed,len(sub)-removed,sub.novelty.eq('novel').sum(),
                         len(cg)-expert,expert,len(cg),cited.disc_pmid.eq(pmid).sum()])
        _catalog_cells('3',rows,4)
        cc = book('3c')
        if cc is not None:
            check('S3c cohort comparisons',cc.Pairs.sum(),counts1[-2],kind='Cross-check')
        cb = book('3b')
        if cb is not None:
            source = Counter(zip(cohort.pmid,cohort.gene.fillna(''),cohort.geneid.fillna(-1)))
            target = Counter(zip(cb['Study PMID'].astype(int),cb.Gene.fillna(''),pd.to_numeric(cb['NCBI Gene ID']).fillna(-1)))
            check('S3b differing paper-gene records',sum((source-target).values())+sum((target-source).values()),0,kind='Cross-check')

    first = study.groupby('geneid').disc_date.min()
    rows, limits = [], []
    for idx,(low,high) in enumerate(zip(cuts.values,cuts.values[1:])):
        sel = pairs[(pairs.disc_date>=low)&(pairs.disc_date<high)]
        ids = sel.loc[sel.geneid.isin(genes.index),'geneid']
        known = first[first<low].index
        eligible = len(genes)-len(known)
        prior = (pairs.disc_date<low).sum()
        quant = (idx+3)/10
        new = ids[~ids.isin(known)].nunique()
        rows.append([len(sel),len(known),eligible,new,new/eligible,ids.nunique(),
                     ids[ids.isin(known)].nunique(),ids.isin(known).sum()])
        limits.append([low,high,quant,prior,prior/len(pairs),pairs.disc_date.quantile(quant)])
    _catalog_cells('4',rows,3)
    _catalog_cells('4a',limits,1)
    for label,i,target in [('nuclear pairs',0,659),('previously known',1,4215),('candidates',2,15068),
                           ('new genes',3,471),('genes with new pairs',5,611),
                           ('known genes with new pairs',6,140),('added pairs for known genes',7,148)]:
        check('S4 P90 '+label,rows[-1][i],target)
    check('S4 partition of first reports',rows[0][1]+sum(r[3] for r in rows),len(first))
    resources = book('15')
    if resources is not None:
        # Metadata completeness only. The download versions cannot be established from scores.
        check('S15 unique resource names',resources.Resource.nunique(),32,kind='Cross-check')
        check('S15 missing resource descriptions or versions',resources.iloc[:,:3].isna().sum().sum(),0,kind='Cross-check')


def check_reviews():
    # The first data line in the source worksheet is an example, not an observation.
    v = pd.read_excel(io.BytesIO(read('supplemental/Validation_sample_200_pairs_reviewed.xlsx')),
                      sheet_name='Validation_sample',header=3).iloc[1:201,:11].copy()
    v.columns = ['sample_id','pheno_mim','phen','symbol','listed','author','month','method','agreement','alt','review_note']
    v = v.merge(q[['symbol','pheno_mim','geneid','disc_pmid','disc_date']],on=['pheno_mim','symbol'],validate='1:1')
    exact = v.agreement.eq('Y')
    simultaneous = v.review_note.str.startswith('simultaneous report',na=False)
    automatic = v.method.str.startswith('automatic')
    check('S1e validation sample',v.sample_id.nunique(),200)
    check('S1e automatic assignments',automatic.sum(),126)
    check('S1e additional review assignments',(~automatic).sum(),74)
    check('S1e final catalog vs expert PMID discrepancies',v.disc_pmid.ne(v.alt.fillna(v.listed)).sum(),0)
    # Check only reassigned PMIDs. Month-level source dates suffice if no cutoff falls inside one.
    changed = v[~exact]
    original = changed.month.str[:4].astype(int) + (changed.month.str[5:7].astype(int)-1)/12
    bucket = lambda d: np.searchsorted(cuts.values,d,side='right')
    check('S1e reassignment months straddling a boundary',(bucket(original)!=bucket(original+1/12-1e-8)).sum(),0)
    check('S1e PMID changes moving intervals',(bucket(original)!=bucket(changed.disc_date)).sum(),1)
    close = (v.month.str[:4].astype(int)-v.disc_date.astype(int)).abs().le(1)
    rates = [(flag.sum(),len(v)) for flag in [exact,simultaneous,exact|simultaneous,~(exact|simultaneous),close]]
    for method in ['automatic; 3 independent methods agree','automatic; agrees with Ehrhart et al. 2021',
                   'automatic; agrees with citation-overlap method','careful review','careful review (cohort-first)',
                   'careful review + PubMed search']:
        take = v.method.eq(method)
        rates.append(((exact & take).sum(),take.sum()))
    for file,year in [('years','first_year'),('pairs','disc_year')]:
        d = frame('catalog/validation_known_'+file+'.tsv')
        if file == 'years':
            dates = d.geneid.map(q.groupby('geneid').disc_date.min())
        else:
            dates = d[['symbol','pheno_mim']].merge(q[['symbol','pheno_mim','disc_date']],how='left',
                                                   on=['symbol','pheno_mim'],validate='1:1').disc_date
        derived_year = np.floor(dates)
        check('S1e reference '+file+' mismatches with final catalog',derived_year.ne(d[year]).sum(),0,kind='Cross-check')
        delta = (derived_year-d.known).abs()
        rates.extend([(delta.le(i).sum(),len(d)) for i in (0,1)])
    for j,label,count,total in [(0,'exact',193,200),(1,'simultaneous',4,200),(2,'inclusive',197,200),
                                (3,'other disagreements',3,200),(4,'within year',198,200),
                                (11,'reference genes exact',134,146),(12,'reference genes within year',143,146),
                                (13,'reference pairs exact',28,31),(14,'reference pairs within year',30,31)]:
        check('S1e '+label+' count',rates[j][0],count)
        check('S1e '+label+' proportion',rates[j][0]/rates[j][1],count/total,1e-12)
    _catalog_cells('1e',[[x,n,x/n,*stats.binomtest(int(x),int(n)).proportion_ci(method='wilson')] for x,n in rates],1)
    pub = book('1f')
    if pub is not None:
        src = Counter(zip(v.sample_id,v.geneid,v.alt.fillna(v.listed),np.select([exact,simultaneous],['Exact match','Same issue'],'Different report')))
        dst = Counter(zip(pub['Sample ID'].astype(int),pub['NCBI Gene ID'].astype(int),pub['Expert PMID'].astype(int),pub.Agreement))
        check('S1f differing validation records',sum((src-dst).values())+sum((dst-src).values()),0,kind='Cross-check')


def check_manual():
    folder = 'curation/omim19_comparison/'
    earlier = frame(folder+'omim19_compared.tsv')
    manual = earlier[earlier.src2.str.startswith(('added','changed'))]
    total = len(manual)
    distinct = len(manual.drop_duplicates(['geneid','pheno']))
    additions = manual.src2.str.startswith('added').sum()
    check('S16 manual PMID assignments',total,1303)
    check('S16 distinct manual PMID values',manual.o19_pmid.nunique(),1229)
    check('S16 distinct manual pairs',distinct,1299)
    check('S16 additions',additions,1270)
    check('S16 replacements',total-additions,33)
    pub = book('16d')
    if pub is not None:
        one = Counter(zip(manual.o19_pmid,manual.src2.str.startswith('added')))
        two = Counter(zip(pub['Manual PMID'].astype(int),pub['Assignment type'].eq('Addition')))
        check('S16d differing manual PMID assignments',sum((one-two).values())+sum((two-one).values()),0,kind='Cross-check')
        check('S16d distinct manual keys',pub['Manual pair key'].nunique(),distinct,kind='Cross-check')
    d = frame(folder+'comparison_pairs.tsv')
    valid = d.dropna(subset=['compilation_first_pmid','catalog_v24_pmid']).copy()
    # The original rule allows any compiled PMID for a given pair, including a second PMID.
    valid['hit'] = [str(int(i)) in str(s).split(';') for i,s in zip(valid.catalog_v24_pmid,valid.compilation_pmids)]
    rows = []
    for source,den,agree in [(None,4848,4276),('Ehrhart',3590,3142),('manual',1258,1134)]:
        a = valid if source is None else valid[valid.compilation_source==source]
        count = a.hit.sum()
        name = 'S16b '+str(source or 'all')
        check(name+' comparable pairs',len(a),den)
        check(name+' agreement',count,agree)
        rows.append([len(a),count,len(a)-count,count/len(a)])
    _catalog_cells('16b',rows,1)
    days = valid.loc[~valid.hit,'delta_days']
    changes = [days.gt(7).sum(),days.lt(-7).sum(),days.abs().le(7).sum(),days.isna().sum(),
               d.decision.str.startswith('changed',na=False).sum(),d.decision.eq('added').sum()]
    for label,x,y in zip(['catalog earlier','compilation earlier','near simultaneous','undated','revised','added'],
                         changes,[358,133,71,10,9,31]):
        check('S16c '+label,x,y)
    e = earlier.src2
    status = d.status
    vals = [len(earlier),earlier.o19_pmid.notna().sum(),earlier.o19_pmid.isna().sum(),
            e.str.startswith('Ehrhart PMID (same phenotype').sum(),e.str.startswith('Ehrhart PMID (same gene').sum(),
            additions,total-additions,total,distinct,len(d),d.compilation_first_pmid.notna().sum(),
            d.match.str.startswith('symbol').sum(),status.eq('in catalog').sum(),status.eq('excluded by design').sum(),
            status.str.startswith('not a current').sum(),status.str.startswith('current #').sum(),
            status.str.startswith('added to catalog').sum()]
    check('S16a rows after deduplication',len(earlier),6691)
    check('S16a rows with PMID',vals[1],5070)
    check('S16a pairs compared',len(d),6504)
    pub = book('16a')
    if pub is not None:
        check('S16a differing rows after deduplication',int(np.sum(pub.Count.iloc[1:].to_numpy()!=vals)),0,kind='Cross-check')


def check_history():
    first = q.groupby('geneid').disc_date.min()
    years = np.arange(int(first.min()),2027)
    n = first.astype(int).value_counts().reindex(years,fill_value=0)
    m = q.disc_date.astype(int).value_counts().reindex(years,fill_value=0)
    _catalog_cells('14a',np.column_stack([years,n,n.cumsum(),m,m.cumsum()]))
    check('S14a peak annual first reports',n.max(),253)
    check('S14a peak years exactly 2013 and 2014',int(n.index[n==n.max()].tolist()==[2013,2014]),1)
    windows = []
    for lo,hi,target in [(1998,2000,333),(2001,2001,132),(2002,2004,333),(2005,2009,587),
                         (2010,2014,1109),(2013,2013,253),(2014,2014,253)]:
        t = hi-lo+1
        ng, npair = n.loc[lo:hi].sum(), m.loc[lo:hi].sum()
        windows.append([t,ng,ng/t,npair,npair/t])
        check(f'S14e genes first reported {lo}-{hi}',ng,target)
    _catalog_cells('14e',windows,1)
    check('2005-09 annual discovery rate',windows[3][2],117.4,1e-8)
    check('2010-14 annual discovery rate',windows[4][2],221.8,1e-8)
    check('Increase in annual rate (%)',100*(windows[4][2]/windows[3][2]-1),89,0.5)

    loci = frame('features/mapped_loci/loci.tsv')
    solved = loci[loci.kind.eq('solved')]
    qa = frame('features/mapped_loci/qa_solved.tsv')
    for nm,val,goal in [('unsolved loci',loci.kind.eq('unsolved').sum(),453),('solved loci',len(solved),1040),
                        ('evaluable loci',len(qa),1025),('genes in region',qa.gene_in_region.sum(),878),
                        ('median region size',qa.n_genes.median(),149)]:
        check('S13a '+nm,val,goal)
    mapped = set()
    for r in solved.dropna(subset=['genes']).itertuples():
        for token in str(r.genes).split(';'):
            if token and abs(first.get(int(token),np.nan)-r.solved) < 1e-6:
                mapped.add(int(token))
    cols = ['inh_AD','inh_AR','inh_XL','cat_ndd']
    ph = frame('intermediate/omim_pheno_annot.tsv',usecols=['pheno_mim']+cols)
    cohort = frame('curation/cohort/cohort_genes_all.tsv',usecols=['pmid'])
    f = q[q.disc_date.eq(q.geneid.map(first))].merge(ph,on='pheno_mim',how='left',validate='many_to_one')
    f['cohort'] = f.disc_pmid.isin(cohort.pmid)
    # Count each gene only once, taking the union of annotations across tied first reports.
    f = f.groupby('geneid')[cols+['cohort','provisional']].max()
    loeuf = frame('features/source_tables/static.tsv',usecols=['geneid','gnomad_oe_lof_upper']).set_index('geneid').gnomad_oe_lof_upper
    mp, hist, ann, contrast = [], [], [], []
    periods = [1980,1990,1995,2000,2005,2010,2015,2020,2027]
    for a,b in zip(periods,periods[1:]):
        g = first[(first>=a)&(first<b)].index
        total = len(g)
        nm = len(mapped.intersection(g))
        mp.append([total,nm,total-nm,nm/total])
        l = loeuf.reindex(g).dropna()
        sub = f.reindex(g)
        h,k = sub.provisional.sum(),sub.cohort.sum()
        hist.append([total,total/(b-a) if b<2027 else np.nan,len(l),l.median(),h,h/total,k,k/total])
        for col in cols:
            y = sub[col].dropna()
            ann.append([total,len(y),total-len(y),y.sum(),y.mean()])
        if a in (2000,2020):
            contrast.append(((total,nm),(len(y),int(y.sum())),l))
    _catalog_cells('13b',mp,1)
    _catalog_cells('14b',hist,1)
    _catalog_cells('14c',ann,2)
    tests = []
    for i,name,targets in [(0,'prior mapping',(570,233,593,9)),(1,'neurodevelopmental',(570,211,585,324))]:
        (na,xa),(nb,xb) = [r[i] for r in contrast]
        for field,z,val in zip(['early N','early cases','late N','late cases'],[na,xa,nb,xb],targets):
            check('S14d '+name+' '+field,z,val)
        p = stats.fisher_exact([[xa,na-xa],[xb,nb-xb]], alternative='two-sided').pvalue
        tests.append([na,xa,xa/na,nb,xb,xb/nb,p])
    a,b = [r[2] for r in contrast]
    check('S14d earlier LOEUF median',a.median(),0.796,0.0005)
    check('S14d later LOEUF median',b.median(),0.645,0.0005)
    tests.append([len(a),np.nan,a.median(),len(b),np.nan,b.median(),
                  stats.mannwhitneyu(a,b,alternative='two-sided',method='asymptotic').pvalue])
    raw = np.asarray([row[-1] for row in tests])
    order = np.argsort(raw)
    holm = np.zeros_like(raw)
    holm[order] = np.minimum(1,np.maximum.accumulate(raw[order]*np.arange(len(raw),0,-1)))
    _catalog_cells('14d',np.column_stack([tests,holm]),2)
    check('Mapping before first report 2000-04 (%)',tests[0][2]*100,41,0.5)
    check('Mapping before first report 2020-26 (%)',tests[0][5]*100,1.5,0.05)
    check('Historical prior mapping Holm P',holm[0],2.23e-71,5e-74)
    check('Historical neurodevelopmental Holm P',holm[1],7.52e-10,5e-13)
    check('Historical LOEUF Holm P',holm[2],1.88e-4,5e-7)


def check_locus_scores():
    rows = []
    pairs = q[q.geneid.isin(genes.index)]
    first = pairs.groupby('geneid').disc_date.min()
    for pos,(target,label) in enumerate([('new','P60'),('new','P70'),('new','P80'),('new','P90'),('pair','P90')]):
        start,end = cuts.loc[label],cuts.iloc[cuts.index.get_loc(label)+1]
        a = frame('features/mapped_loci/regions_'+label+'.tsv')
        active = a.solved.ge(start) | a.solved.isna()
        solved = (active & a.solved.lt(end)).sum()
        ids = set(pairs.loc[(pairs.disc_date>=start)&(pairs.disc_date<end),'geneid'])
        candidates = set(genes.index)
        if target=='new':
            candidates -= set(first[first<start].index)
        positive = ids & candidates
        scores = []
        for suffix in ['ens','ens_v3']:
            name = target+'_'+label+'_'+suffix
            g,y,s = saved(name)
            check('S13c '+name+' candidate set differences',len(set(g)^candidates),0)
            check('S13c '+name+' event set differences',len(set(g[y==1])^positive),0)
            scores.append(metrics(y,s))
        rows.append([len(positive),len(a),solved,scores[0][3],scores[1][3],scores[0][4],scores[1][4]])
        for desc,x,goal in zip(['events','active','solved'],rows[-1][:3],
                               [(476,551,44),(477,509,22),(501,488,23),(471,465,14),(611,465,14)][pos]):
            check('S13c '+target+' '+label+' '+desc,x,goal)
    _catalog_cells('13c',rows,2)
    for i,k in enumerate(['reference AUROC','augmented AUROC','reference AP','augmented AP']):
        check('S13c P90 new '+k,rows[3][i+3],[0.772,0.767,0.107,0.106][i],0.0005)


def numeric_sheet(code, values, positions, tol=1e-10, kind="Recalculated"):
    d=book(code)
    if d is None:
        return
    a=np.asarray(values,float)
    b=d.iloc[:,positions].to_numpy(float)
    if a.shape!=b.shape:
        check("Data S"+code+" shape",str(a.shape),str(b.shape),kind="Cross-check")
        return
    bad=~np.isclose(a,b,atol=tol,rtol=0,equal_nan=True)
    check(f"Data S{code} · differing numeric cells of {a.size}",int(bad.sum()),0,kind=kind)
    for i,j in np.argwhere(bad)[:5]:
        check(f"Data S{code} · data row {i+1}, {d.iloc[:,positions].columns[j]}",a[i,j],b[i,j],tol,kind)

def final_scores():
    first=saved("new_P90_ens")
    g,y,s=saved("pair_P90_ens")
    known=np.isin(g,q.loc[q.disc_date<cuts["P90"],"geneid"])
    return first,(g,y,s),(g[known],y[known],s[known])

def recalc_intervals(y,s):
    # Preserve the original 300 resamples and the seeded jitter before resampling.
    rng=np.random.RandomState(1)
    n=len(y)
    ss=s+rng.random_sample(n)*1e-9
    vals=[]
    for _ in range(300):
        ix=rng.randint(n,size=n)
        yt=y[ix].astype(int)
        v=ss[ix]
        p=yt.sum()
        d=yt[ordered(v)]
        auc=(stats.rankdata(v)[yt==1].sum()-p*(p+1)/2)/(p*(n-p))
        vals.append([auc,(d*d.cumsum()/np.arange(1,n+1)).sum()/p,
                     d[:100].mean(),d[:500].mean(),d[:1000].sum()/p,d[:2000].sum()/p])
    return np.quantile(vals,[.025,.975],axis=0).T

def check_primary():
    models=[saved("new_"+period+"_ens") for period in ("P60","P70","P80")]+list(final_scores())
    targets=[(16522,476,.788,.109,21,78,129,216),(16046,477,.792,.123,26,82,133,206),
             (15569,501,.808,.126,19,95,153,225),(15068,471,.772,.107,21,83,134,200),
             (19283,611,.745,.092,19,70,126,202),(4215,140,.669,.074,13,38,66,94)]
    labels=["2013–2015","2015–2018","2018–2020","First report","Any new pair","Additional phenotype"]
    cis=[(.751,.793,.091,.128),(.726,.761,.079,.110),(.628,.712,.053,.107)]
    pct=[(3.13,21.,16.6,28.5,42.5),(3.17,19.,14.,20.6,33.1),(3.32,13.,7.6,47.1,67.1)]
    rows=[]
    for i,((g,y,s),goal,name) in enumerate(zip(models,targets,labels)):
        m=metrics(y,s)
        rows.append(m)
        label=("Table 1 · " if i>=3 else "Data S6b · ")+name+" · "
        for j,metric in enumerate(["eligible","events","AUROC","AP","hits at 100","hits at 500","hits at 1,000","hits at 2,000"]):
            check(label+metric,m[j+(j>=2)],goal[j],.0005 if j in (2,3) else 0)
        code=("new_P60","new_P70","new_P80","new_P90","pair_P90","pair_P90")[i]
        ig,iy=inputs(code,"gy")
        if i==5:
            ix=np.isin(ig,g)
            ig,iy=ig[ix],iy[ix]
        check(label+"genes and labels match input",np.array_equal(g,ig) and np.array_equal(y,iy),True)
        check(label+"finite scores",np.isfinite(s).sum(),len(g))
        if i<3:
            continue
        v=[m[3],m[4],m[5]/100,m[6]/500,m[7]/m[1],m[8]/m[1]]
        for j,(term,a,b) in enumerate(zip(["prevalence","precision 100","precision 500","recall 1,000","recall 2,000"],
                                         [m[2]]+v[2:],pct[i-3])):
            check(label+term+" (%)",100*a,b,.005 if j==0 else .05)
        tab=book("6c")
        if tab is not None:
            tab=tab.iloc[(i-3)*6:(i-2)*6]
            check(label+"S6c point estimates differing",np.sum(np.abs(tab.iloc[:,2].to_numpy(float)-v)>1e-10),0)
        if FULL_CI:
            ci=recalc_intervals(y,s)
            for term,a,b in zip(["AUROC lower 95%","AUROC upper 95%","AP lower 95%","AP upper 95%"],
                                ci[:2].ravel(),cis[i-3]):
                check(label+term,a,b,.0005)
            if tab is not None:
                target=tab.iloc[:,3:5].to_numpy(float)
                keep_ci=np.isfinite(target)
                if keep_ci.any():
                    check(label+"S6c published CI bounds differing",np.sum(np.abs(target-ci)[keep_ci]>1e-10),0)
                if not keep_ci[:2].all():
                    note(label+"Data S6c leaves at least one AUROC or AP confidence limit blank. This audit compares each recalculated limit with Table 1.")
    numeric_sheet("6b",rows,slice(2,None))
    check("Table 1 · events partition",rows[3][1]+rows[5][1],rows[4][1])
    g,y,s=models[3]
    known=models[5][0]
    check("Table 1 · additional pairs",len(q[q.geneid.isin(known)&(q.disc_date>=cuts["P90"])]),148)
    t=q[q.geneid.isin(g[y==1])]
    first=t[t.disc_date==t.groupby("geneid").disc_date.transform("min")]
    only=first.groupby("geneid").provisional.all()
    use=~np.isin(g,only[only].index)
    m=metrics(y[use],s[use])
    check("Provisional only at earliest date",only.sum(),71)
    check("Provisional only (%)",100*only.mean(),15.1,.05)
    for lab,val,target,tol in zip(["eligible","events","AUROC","AP","top 500"],[m[0],m[1],m[3],m[4],m[6]],
                                  [14997,400,.775,.098,75],[0,0,.0005,.0005,0]):
        check("Full model after exclusion · "+lab,val,target,tol)

def check_enrichment():
    (g,y,s),_,(_,yk,sk)=final_scores()
    y=y[ordered(s)].astype(int)
    yk=yk[ordered(sk)].astype(int)
    bins=pd.qcut(np.arange(len(y)),10,labels=False)
    data=[]
    for i,h in enumerate([172,92,62,34,40,31,16,13,10,1]):
        r=np.flatnonzero(bins==i)
        k=y[r].sum()
        cum=y[:r[-1]+1].sum()
        check("Figure 1 · decile "+str(i+1)+" hits",k,h)
        data.append([i+1,r[0]+1,r[-1]+1,len(r),k,k/len(r),k/len(r)/y.mean(),cum,cum/y.sum()])
    numeric_sheet("8a",data,slice(None))
    rows=[]
    for a,k in [(y,100),(y,1000),(y,2000),(y,1507),(yk,100)]:
        u,v=a[:k],a[-k:] if k==1507 else a[k:]
        p=stats.fisher_exact([[u.sum(),len(u)-u.sum()],[v.sum(),len(v)-v.sum()]],alternative="two-sided")[1]
        rows.append([u.sum(),len(u),len(u)-u.sum(),v.sum(),len(v),len(v)-v.sum(),a.mean(),
                     np.nan if k==1507 else u.mean()/a.mean(),p])
    aa=np.array(rows)
    ix=np.argsort(aa[:,-1])
    adj=np.empty(5)
    adj[ix]=np.minimum(1,np.maximum.accumulate(aa[ix,-1]*np.arange(5,0,-1)))
    check("First reports · top 100 enrichment",aa[0,7],6.7,.05)
    check("Additional phenotypes · top 100 enrichment",aa[4,7],3.9,.05)
    for name,a,b in zip(["First 100","First 1,000","First 2,000","Deciles 1 vs 10","Allelic 100"],
                       adj,[6.63e-12,6.43e-50,1.49e-56,6.96e-52,2.04e-5]):
        check(name+" · Holm-adjusted Fisher P",a,b,b*.0035)
    if book("6g") is not None:
        numeric_sheet("6g",aa[:,:8],[2,3,4,6,7,8,9,10])
        for i in range(5):
            for col,a in [(11,aa[i,-1]),(12,adj[i])]:
                check(f"S6g · row {i+1} "+("raw" if col==11 else "adjusted")+" P",a,
                      float(book("6g").iloc[i,col]),abs(a)*1e-8)


def check_design():
    d=frame("features/feature_dictionary.tsv")
    check("Model columns in dictionary",len(cols),276)
    check("Predictor identities and order",cols==d.Feature.tolist(),True)
    d=d.set_index("Feature").loc[cols]
    dyn=d.iloc[:,-1].eq("yes").to_numpy()
    check("Dynamic predictors",dyn.sum(),112)
    check("Static predictors",(~dyn).sum(),164)
    check("Predictor categories",d.Group.nunique(),19)
    check("Matched predictors",keep.sum(),241)
    own=np.array([c.startswith("dis_") for c in cols])
    check("Own history removed",own.sum(),8)
    check("Indirect history removed",(~keep & ~own).sum(),27)
    attention=("lit_log_n lit_log_n_5y lit_frac_5y lit_has_pre1998 name_orf_placeholder "
               "name_domain_family go_log_n_exp go_log_n_terms ppi_log_deg ppi_log_deg_lt "
               "mouse_has mouse_log_n").split()
    att=np.isin(cols,attention)
    check("Attention predictors",att.sum(),12)
    groups0=groups(cols)
    check("Feature group discrepancies",sum(c not in groups0[k] for c,k in zip(cols,d.Group)),0)
    tab=book("5")
    if tab is not None:
        t=tab.set_index("Predictor ID").loc[cols]
        for label,val in [("Timing",np.where(dyn,"Dynamic","Static")),("In 241",np.where(keep,"Yes","No")),
                          ("In 268",np.where(~own,"Yes","No")),("Attention",np.where(att,"Yes","No")),
                          ("In 266",np.where(~own & ~np.array([c.startswith("ppi_rwr") for c in cols]),"Yes","No"))]:
            check("Data S5 · "+label+" differences",np.count_nonzero(t[label]!=val),0,kind="Cross-check")
        a=pd.DataFrame({"category":t.Group.to_numpy(),"n":1,"dynamic":dyn,"static":~dyn,"match":keep,"attention":att})
        numeric_sheet("5a",a.groupby("category").sum().loc[book("5a").iloc[:,0]],slice(1,None))
    first=q.groupby("geneid").disc_date.min()
    first=first.reindex(genes.index)
    snapshot=None
    for i,(lab,start) in enumerate(cuts.items()):
        period=lab if lab!="NOW" else "NOWpred"
        a,b,g=inputs("pair_"+period)
        x,y,h=inputs("new_"+period)
        known=first.index[first<start]
        check(lab+" · all genes in any-pair matrix",len(set(g)^set(genes.index))+len(g)-len(set(g)),0)
        check(lab+" · eligible first-report candidates",len(set(h)^set(genes.index.difference(known)))+len(h)-len(set(h)),0)
        check(lab+" · prior status disagreements",np.sum((a[:,cols.index("dis_known")]>0)!=np.isin(g,known)),0)
        check(lab+" · predictors in both matrices",a.shape[1]==x.shape[1]==276,True)
        index=pd.Index(g).get_indexer(h)
        check(lab+" · shared feature values agree",np.array_equal(a[index],x,equal_nan=True),True)
        check(lab+" · eight own-history predictors constant",pd.DataFrame(x[:,own]).nunique(dropna=False).le(1).sum(),8)
        static=a[pd.Index(g).get_indexer(genes.index)][:,~dyn]
        if snapshot is None:
            snapshot=static
        else:
            check(lab+" · static values identical to first cutoff",np.array_equal(snapshot,static,equal_nan=True),True)
        if lab!="NOW":
            events=q.loc[(q.disc_date>=start)&(q.disc_date<cuts.iloc[i+1]),"geneid"]
            for desc,ids,actual in [("first",h,y),("any pair",g,b)]:
                check(lab+" · "+desc+" catalog vs training label differences",np.sum(actual!=np.isin(ids,events)),0)

def check_ablation():
    g0,y0,s0=saved("new_P90_ens")
    ab=analysis("ablation")
    check("Ablation model variants",len(ab),39)
    auc={}
    rows=[]
    counts={k:len(v) for k,v in groups(cols).items()}
    counts.update({"-":0,"attention":12,"loci":8})
    for name in ab.variant:
        ids,y,s=saved("new_P90_abl_"+name)
        check(name+" · same candidates and outcomes",np.array_equal(ids,g0) and np.array_equal(y,y0),True)
        n=counts[name.split("_",1)[1]]
        m=metrics(y,s)
        row=[276-n if name.startswith("drop_") else n,m[3],m[4],m[5]/100,m[6]/500,m[7]/m[1]]
        check(name+" · AUROC",row[1],float(ab.loc[ab.variant==name,"auroc"].iloc[0]),1e-10)
        auc[name]=m[3]
        rows.append(row)
    check("Ablation matrix · differences against archived values",np.sum(~np.isclose(rows,ab.iloc[:,1:].to_numpy(float),rtol=0,atol=1e-10)),0)
    numeric_sheet("7c",rows,slice(2,None))
    alone={k:v for k,v in auc.items() if k.startswith("only_")}
    check("Figure 4A · strongest group alone",max(alone,key=alone.get)=="only_constraint",True)
    for name,want in [("drop_-",.769),("only_constraint",.680),("drop_constraint",.761)]:
        check("Figure 4A · "+name+" AUROC",auc[name],want,.0005)
    check("Figure 4A · attention decrease",auc["drop_-"]-auc["drop_attention"],.003,.0005)
    a=analysis("importance_features")
    b=analysis("importance_groups")
    check("Individual shuffles in archive",a.feature.nunique(),40,kind="Cross-check")
    check("Shuffled categories in archive",b.group.nunique(),19,kind="Cross-check")
    check("Largest individual decrease",a.auroc_drop.max(),.00679,.000005,kind="Cross-check")
    check("Largest decrease · paralog identity",a.loc[a.auroc_drop.idxmax(),"feature"]=="para_max_ident",True,kind="Cross-check")
    if book("7b") is not None:
        u=a.set_index("feature").loc[book("7b").iloc[:,0]]
        numeric_sheet("7b",u.iloc[:,[0,1,2,4,3]],slice(2,None),kind="Cross-check")
        numeric_sheet("7a",b.iloc[:,[1,2,3]],[1,5,6],kind="Cross-check")
    x,=inputs("new_P90","X")
    errors=0
    for row in a.itertuples():
        v=x[:,cols.index(row.feature)]
        ok=np.isfinite(v)
        ix=pd.qcut(pd.Series(v[ok]).rank(method="first"),5,labels=False).to_numpy()
        errors+=sum(abs(y0[ok][ix==i].mean()-goal)>1e-10 for i,goal in
                    [(0,row.discovery_rate_bottom_quintile),(4,row.discovery_rate_top_quintile)])
    check("S7b · differing quintile event rates out of 80",errors,0)


def matched_references():
    if verification is not None:
        return vt("results/cross_scores.tsv.gz"),vt("results/matched_temporal.tsv.gz")
    frames=[]
    for label,code in zip(["P60","P70","P80","P90"],"ijkl"):
        r=book("6"+code)
        ids=r["NCBI Gene ID"].to_numpy(int)
        g,y,s=saved("new_"+label+"_ens")
        frames.append(pd.DataFrame(dict(origin=label,geneid=ids,y=r["First report"].to_numpy(int),
                  fold=r["Static fold"].to_numpy(int),temporal=pd.Series(s,index=g).reindex(ids).to_numpy(),
                  matched_temporal=r["Temporal score"].to_numpy(),cross_clean=r["Static score"].to_numpy(),
                  cross_clean_pooled=r["Pooled static score"].to_numpy())))
    d=pd.concat(frames,ignore_index=True)
    return d.drop(columns="matched_temporal"),d[["origin","geneid","y","matched_temporal"]]

def matched_point_checks(label,y,s):
    for name,value,target in zip(["AUROC","AP","hits at 500"],
            [roc_auc_score(y,s),average_precision_score(y,s),int(y[ordered(s)[:500]].sum())],
            {"Matched temporal":[.764,.106,82],"Matched static, within folds":[.731,.072,46],
             "Matched static, pooled ranks":[.731,.072,49]}[label]):
        check(label+" · "+name,value,target,0 if name=="hits at 500" else .0005,kind="Refit")


def check_matched():
    """Recalculate matched performance from individual predictions, including paired tests."""
    def ranking(s):
        return np.argsort(-s,kind='stable')
    def performance(y,s):
        h=y[ranking(s)].cumsum()
        return np.array([roc_auc_score(y,s), average_precision_score(y,s), h[99],h[499],
                         h[999]/h[-1],h[1999]/h[-1]])
    def jackknife(y,s):
        # Group tied scores. Removing one observation alters precision at its threshold and below.
        j=np.unique(-s,return_inverse=True)[1].ravel()
        pos=np.bincount(j,weights=y)
        n=np.bincount(j).cumsum()
        h=pos.cumsum()
        before=np.r_[0.,(pos*h/n).cumsum()[:-1]]
        loo=np.empty(len(y))
        for e in (0,1):
            k=j[y==e]
            adj=(h-e)/np.maximum(1,n-1)
            after=(pos*adj)[::-1].cumsum()[::-1]
            loo[y==e]=(before[k]+after[k]-e*adj[k])/(h[-1]-e)
        return loo
    def tests(y,a,b,diff,u,v):
        # Paired DeLong placements, paired delete-one AP Wald test and exact McNemar test.
        def placement(s,c):
            ref=np.sort(s[y!=c])
            vals=s[y==c]
            return (ref.searchsorted(vals,'left')+ref.searchsorted(vals,'right'))/(2*len(ref))
        va=sum(np.var(placement(a,c)-placement(b,c),ddof=1)/(y==c).sum() for c in (0,1))
        vp=(len(y)-1)*np.var(jackknife(y,a)-jackknife(y,b))
        return [*(2*stats.norm.sf(abs(diff[:2])/np.sqrt([va,vp]))),
                stats.binomtest(int(u),int(u+v),0.5).pvalue if u+v else 1.]
    def resampler(y,s):
        # Evaluate bootstrap AUROC/AP at positive ranks only, preserving tied thresholds.
        ix=ranking(s)
        z=-s[ix]
        yy=y[ix]
        pos=np.flatnonzero(yy)
        lo=z.searchsorted(z[pos],'left')
        hi=z.searchsorted(z[pos],'right')
        def evaluate(weights):
            w=weights[ix]
            W=np.r_[0,w.cumsum()]
            H=np.r_[0,(w*yy).cumsum()]
            m=H[-1]
            auc=1-((W[lo]-H[lo]+W[hi]-H[hi])*w[pos]).sum()/(2*m*(W[-1]-m))
            ap=(w[pos]*H[hi]/np.maximum(W[hi],1)).sum()/m
            k=W.searchsorted(500)
            hits=H[k]-(W[k]-500)*yy[k-1]
            return np.array([auc,ap,hits/500])
        return evaluate
    def limits(y,a,b,units):
        if not FULL_CI:
            return np.full((4,2),np.nan)
        rng=np.random.default_rng(35495)
        U=int(units.max()+1)
        A,B=resampler(y,a),resampler(y,b)
        draws=np.empty((2000,4))
        for row in draws:
            weights=np.bincount(rng.integers(U,size=U),minlength=U)[units]
            t,s=A(weights),B(weights)
            row[:3]=t-s
            row[3]=t[2]/s[2]-1
        return np.quantile(draws,[.025,.975],axis=0).T
    def compare(label,computed,reported,tol=1e-10,relative=False):
        x,y=np.asarray(computed,float),np.asarray(reported,float)
        if x.shape!=y.shape:
            check(label+' shape matches',False,True)
            return
        err=abs(x-y)
        if relative:
            err=err/np.maximum(abs(y),1e-300)
        check(label+(' max relative error' if relative else ' max absolute error'),err.max(),0,tol)
    c,t=matched_references()
    d=c.merge(t,on=['origin','geneid','y'],sort=False,validate='one_to_one')
    for name,f in [('static',c),('temporal',t),('paired',d)]:
        check('Fig 2 '+name+' rows',len(f),63205)
        check('Fig 2 '+name+' duplicate candidate-interval rows',f.duplicated(['origin','geneid']).sum(),0)
    first=q.groupby('geneid').disc_date.min().reindex(genes.index)
    earliest=q[q.disc_date.eq(q.groupby('geneid').disc_date.transform('min'))]
    provisional=earliest.groupby('geneid').provisional.all()
    family=frame('features/source_tables/families.tsv').set_index('geneid').family
    cols=['static','cross_original','cross_no_rwr','cross_clean','cross_clean_pooled','matched_temporal']
    if verification is None:
        cols=cols[3:]
    check('Fig 2 nonfinite archived scores',int((~np.isfinite(d[cols+['temporal']].to_numpy())).sum()),0)
    # Published targets for AUROC, AP and precision@500. Top-500 entries use counts for
    # the two point estimates, proportions for differences and confidence intervals.
    targets=[
        [.775,.749,.026,.012,.040,.011,.040,.00215],[.101,.079,.022,.008,.037,.007,.037,.0122],[67,52,.030,.006,.060,.006,.060,.0581],
        [.785,.759,.027,.013,.040,.013,.040,.000818],[.112,.074,.038,.023,.058,.024,.058,.000068],[75,51,.048,.012,.076,.010,.076,.0126],
        [.804,.754,.050,.037,.063,.037,.063,5.06e-12],[.124,.087,.037,.023,.053,.023,.054,9.99e-6],[90,58,.064,.028,.096,.028,.098,.00444],
        [.764,.731,.034,.019,.048,.019,.048,5.03e-5],[.106,.072,.034,.022,.050,.022,.050,1.16e-5],[82,46,.072,.042,.100,.040,.100,1.34e-4]]
    rows,overlaps,variants,pvals=[],[],[],[]
    periods=['P60','P70','P80','P90']
    for i,w in enumerate(periods):
        h=d[d.origin.eq(w)]
        g=h.geneid.to_numpy()
        y=h.y.to_numpy(int)
        n,e=len(y),y.sum()
        a,b,pool=h.matched_temporal.to_numpy(),h.cross_clean.to_numpy(),h.cross_clean_pooled.to_numpy()
        check(w+' candidate count',n,[16522,16046,15569,15068][i])
        check(w+' events',e,[476,477,501,471][i])
        eligible=first[first.isna()|first.ge(cuts[w])]
        if w=='P90':
            check('Fig S2B previously implicated genes',int(first.lt(cuts[w]).sum()),4215)
        check(w+' candidate ID set mismatch',len(set(eligible.index)^set(g)),0)
        check(w+' outcome mismatches',(first.reindex(g).lt(cuts.iloc[cuts.index.get_loc(w)+1]).values!=y).sum(),0)
        fold=np.empty(n,int)
        fold[np.random.RandomState(20261219).permutation(n)]=np.arange(n)%4
        check(w+' static fold mismatches',(h.fold.to_numpy()!=fold).sum(),0)
        pub=book('6'+'ijkl'[i])
        if pub is not None:
            ids=pub['NCBI Gene ID'].astype(int)
            check(w+' Data S6'+'ijkl'[i]+' gene and symbol order',np.array_equal(ids,g) and
                  np.array_equal(pub['HGNC symbol'],genes.reindex(g).to_numpy()),True)
            scores=np.column_stack([a,b,pool])
            ranks=np.argsort(np.argsort(-scores,axis=0,kind='stable'),axis=0)+1
            if verification is not None:
                compare(w+' Data S6'+'ijkl'[i]+' folds, outcomes, ranks and scores',
                        np.column_stack([h.fold,y,ranks,scores]),pub.iloc[:,2:])
            else:
                compare(w+' ranks from released scores',ranks,pub.iloc[:,4:7],0)
        vals=[performance(y,h[x].to_numpy()) for x in cols]
        for k,v in zip([268,268,266,241,241,241][-len(vals):],vals):
            variants.append([k,*v])
        check(w+' pooled static top 500',vals[-2][3],[52,54,60,49][i])
        check(w+' temporal exceeds pooled static on AUROC and AP',bool(np.all(vals[-1][:2]>vals[-2][:2])),True)
        ta,st=[np.r_[v[:2],v[3]/500] for v in [vals[-1],vals[-3]]]
        both=y[np.intersect1d(ranking(a)[:500],ranking(b)[:500])].sum()
        taonly,stonly=vals[-1][3]-both,vals[-3][3]-both
        pvals.extend(tests(y,a,b,ta-st,taonly,stonly))
        fam=family.reindex(g)
        units=pd.factorize(fam.fillna(pd.Series(g.astype(str),index=g)))[0]
        ci=np.column_stack([limits(y,a,b,np.arange(n)),limits(y,a,b,units)])
        overlaps.append([e,both,taonly,stonly,e-both-taonly-stonly,vals[-1][3],vals[-3][3],
                         ta[2]/st[2]-1,*ci[3],units.max()+1])
        for j in range(3):
            rows.append([n,e,ta[j],st[j],ta[j]-st[j],*ci[j]])
    raw=np.array(pvals)
    order=np.argsort(raw)
    holm=np.empty_like(raw)
    holm[order]=np.minimum(1,np.maximum.accumulate(raw[order]*np.arange(12,0,-1)))
    check('Fig 2 temporal advantage in AUROC and AP with Holm P < 0.05',
          sum(v[4]>0 and p<.05 for j,(v,p) in enumerate(zip(rows,holm)) if j%3!=2),8)
    for i,row in enumerate(rows):
        desc='Fig 2 / Table S1 '+periods[i//3]+' '+['AUROC','AP','top 500'][i%3]
        v=np.array(row[2:])
        if i%3==2:
            v[:2]*=500
        for j,name in enumerate(['temporal','static','difference','gene lower','gene upper','family lower','family upper']):
            if j<3 or FULL_CI:
                check(desc+' '+name,v[j],targets[i][j],.0005)
        check(desc+' Holm P, 3 significant figures',float('%.3g'%holm[i]),targets[i][7])
    check('P90 relative top-500 gain (%)',100*overlaps[-1][7],78.3,.05)
    if FULL_CI:
        compare('P90 relative gain gene CI (%)',np.array(overlaps[-1][8:10])*100,[38.2,128.6],.05)
    compare('P90 pooled static AUROC and AP',vals[-2][:2],[.731,.072],.0005)
    r=book('6d')
    if r is not None:
        stop=9 if FULL_CI else 5
        compare('Data S6d matched performance'+(' and CIs' if FULL_CI else ''),np.array(rows)[:,:stop],r.iloc[:,2:2+stop])
        compare('Data S6d raw and Holm P',np.column_stack([raw,holm]),r[['Raw P','Holm P']],1e-8,True)
    r=book('6e')
    if r is not None:
        take=list(range(12 if FULL_CI else 8))+[12]
        compare('Data S6e overlap, gain, family units'+(' and CIs' if FULL_CI else ''),
                np.array(overlaps)[:,take],r.iloc[:,[j+1 for j in take]])
    r=book('6f')
    if r is not None:
        if verification is None:
            r=r.iloc[[i for i in range(len(r)) if i%6>=3]]
        compare('Data S6f model comparisons',variants,r.iloc[:,[2,4,5,6,7,8,9]])
    # Sensitivity analysis removes only events for which all first-date pairs are provisional.
    keep=~((y==1)&provisional.reindex(g,fill_value=False).to_numpy(bool))
    check('Table S2 excluded',(~keep).sum(),71)
    denoms=[[n,e,n-e],[keep.sum(),y[keep].sum(),keep.sum()-y[keep].sum()]]
    compare('Table S2 denominators',denoms,[[15068,471,14597],[14997,400,14597]],0)
    compare('Table S2 discovery rates (%)',[100*t/m for m,t,_ in denoms],[3.13,2.67],.005)
    check('Table S2 text provisional share (%)',100*(~keep).sum()/e,15.1,.05)
    r=book('9f')
    if r is not None:
        compare('Data S9f counts',denoms,r.iloc[:,1:],0)
    ci2=limits(y[keep],a[keep],b[keep],np.arange(keep.sum()))
    orig=[performance(y,s) for s in (h.temporal.to_numpy(),a,b)]
    after=[performance(y[keep],s[keep]) for s in (h.temporal.to_numpy(),a,b)]
    hits=[[k,o[3],l[3]] for k,o,l in zip([276,241,241],orig,after)]
    compare('Table S2 and text top-500 counts',np.array(hits)[:,1:],[[83,75],[82,73],[46,38]],0)
    compare('Table S2 matched top-500 precision (%)',np.array(hits)[1:,1:]/5,[[16.4,14.6],[9.2,7.6]],.05)
    compare('Table S2 matched count differences',np.array(hits[1][1:])-hits[2][1:],[36,35],0)
    compare('Table S2 text original full model AUROC and AP',orig[0][:2],[.772,.107],.0005)
    compare('Table S2 text full model AUROC and AP',after[0][:2],[.775,.098],.0005)
    r=book('9h')
    if r is not None:
        compare('Data S9h predictors and counts',hits,r.iloc[:,1:],0)
    s2=[]
    for j,m in enumerate(['AUROC','AP']):
        s2.append(rows[9+j][2:7])
        u,v=after[1][j],after[2][j]
        s2.append([u,v,u-v,*ci2[j]])
        ref=[[.768,.726,.042,.027,.058],[.097,.061,.037,.024,.054]][j]
        for k,key in enumerate(['temporal','static','difference','lower','upper']):
            if k<3 or FULL_CI:
                check('Table S2 excluded '+m+' '+key,s2[-1][k],ref[k],.0005)
    r=book('9g')
    if r is not None:
        stop=5 if FULL_CI else 3
        compare('Data S9g matched sensitivity analysis',np.array(s2)[:,:stop],r.iloc[:,2:2+stop],.0005)


def check_subgroups():
    """Figures 3 and S3. Rebuild subgroups from archived condition annotations."""
    g,y,s=saved('new_P90_ens')
    cases=g[y==1]
    ctr=g[y==0]
    check('Subgroups common controls',len(ctr),14597)
    check('Subgroups newly implicated genes',len(cases),471)
    allpairs=q[q.geneid.isin(cases)]
    early=allpairs[allpairs.disc_date.eq(allpairs.groupby('geneid').disc_date.transform('min'))]
    # The saved representative is necessary where distinct conditions share an earliest date.
    rep=frame('results/analysis/test_hits.tsv')[['geneid','pheno_mim']]
    check('Subgroups unique representative genes',rep.geneid.nunique(),len(cases))
    check('Subgroups one primary association per gene',len(rep),len(cases))
    check('Subgroups representative pairs on earliest date',
          len(rep.merge(early[['geneid','pheno_mim']],validate='one_to_one')),len(cases))
    tied=set(early.loc[early.geneid.duplicated(),'geneid'])
    multiple=set(allpairs.loc[allpairs.geneid.duplicated(),'geneid'])
    check('Supplement multiple associations at first discovery',len(tied),10)
    check('Supplement additional genes with subsequent allelic associations',len(multiple-tied),14)
    anno=frame('intermediate/omim_pheno_annot.tsv')
    hpo=frame('intermediate/hpo_systems.tsv')
    inh=['inh_AD','inh_AR','inh_XL']
    syscols=[k for k in anno if k.startswith('sys_')]
    check('HPO top-level categories',len(syscols),23)
    labels=['Autosomal dominant or typically de novo','Autosomal recessive','X-linked']+list(hpo.label.str.capitalize())
    def flags(df):
        f=df[['geneid','pheno_mim']].merge(anno,on='pheno_mim',how='left',validate='many_to_one')
        f=f.groupby('geneid')[inh+syscols].max().reindex(cases).fillna(0)
        f.columns=labels
        return f.eq(1)
    main,earliest,ever=map(flags,(rep,early,allpairs))
    coverage=main.iloc[:,3:].sum(axis=1)
    for k,n,percent in [(1,463,98.3),(2,404,85.8)]:
        check('Fig S3 genes in at least %d categories'%k,(coverage>=k).sum(),n)
        check('Fig S3 percent in at least %d categories'%k,100*(coverage>=k).mean(),percent,.05)
    # Each case contributes its fraction of fixed controls outranked, with half credit for ties.
    def placements(score):
        ref=np.sort(score[y==0])
        return (ref.searchsorted(score[y==1],'left')+ref.searchsorted(score[y==1],'right'))/(2*len(ref))
    def per_group(mask,values):
        return (mask.to_numpy()*values[:,None]).sum(axis=0)/mask.sum().to_numpy()
    rank=(np.argsort(np.argsort(-s,kind='stable'))+1)[y==1]
    full=placements(s)
    included=[name for name in labels[3:] if main[name].sum()>=5]
    check('HPO groups with at least five events',len(included),22)
    check('HPO thoracic cavity excluded',main['Thoracic cavity'].sum(),3)
    # Fixed Figure 3 order. Counts and AUROCs transcribed from printed labels.
    group=labels[:3]+['Nervous system','Musculoskeletal system','Head or neck','Eye','Digestive system',
        'Cardiovascular system','Genitourinary system','Ear','Growth abnormality','Integument','Limbs',
        'Metabolism/homeostasis','Immune system','Respiratory system','Blood and blood-forming tissues',
        'Prenatal development or birth','Endocrine system','Constitutional symptom','Cellular phenotype',
        'Neoplasm','Breast','Voice']
    check('Fig S3 categories retained',len(set(group[3:])^set(included)),0)
    events=main[group].sum().to_numpy()
    target_n=[136,305,20,324,319,289,225,225,215,207,197,191,191,184,177,149,144,104,101,81,55,51,42,20,13]
    full_auc=per_group(main[group],full)
    target_full=[.790,.773,.644,.810,.803,.799,.823,.799,.783,.788,.801,.805,.790,.800,
                 .778,.767,.777,.763,.811,.799,.783,.804,.756,.730,.711]
    for j,name in enumerate(group):
        check('Fig 3/S3 '+name+' events',events[j],target_n[j])
        check('Full model '+name+' AUROC',full_auc[j],target_full[j],.0005)
    check('Fig S3 all event AUROC',full.mean(),.772,.0005)
    auc=full_auc[3:]
    check('HPO minimum AUROC',auc.min(),.711,.0005)
    check('HPO maximum AUROC',auc.max(),.823,.0005)
    check('HPO AUROC at least 0.75',(auc>=.75).sum(),20)
    check('HPO AUROC at least 0.80',(auc>=.8).sum(),8)
    check('HPO size vs AUROC Pearson r',stats.pearsonr(events[3:],auc)[0],.633,.0005)
    check('HPO size vs AUROC Spearman rho',stats.spearmanr(events[3:],auc)[0],.560,.0005)
    blocks=[np.column_stack([m[group].sum(),per_group(m[group],full)]) for m in (main,earliest,ever)]
    shift=np.maximum(abs(blocks[1][:,1]-full_auc),abs(blocks[2][:,1]-full_auc))
    check('Allelic sensitivity maximum inheritance change',shift[:3].max(),.0029,.00005)
    check('Allelic sensitivity maximum HPO change',shift[3:].max(),.0048,.00005)
    def compare(key,index,order,columns,values,tol=1e-9):
        table=book(key)
        if table is None:
            return
        check('Data S'+key+' subgroup alignment',list(table[index])==list(order),True)
        delta=np.abs(np.asarray(values,float)-table.iloc[:,columns].to_numpy(float))
        check('Data S'+key+' largest absolute discrepancy',delta.max(),0,tol)
    def stats_row(mask):
        r=rank[mask]
        k=(r<=1000).sum()
        top=(r<=int(np.ceil(.10*len(y)))).sum()
        return [len(r),full[mask].mean(),k,k/len(r),top,top/len(r),np.median(r)]
    inherited=[]
    for mask in [np.ones(len(cases),bool)]+[main[k].to_numpy() for k in group[:3]]:
        n,au,*rest=stats_row(mask)
        rest[-1]/=len(y)
        inherited.append([n,len(ctr),au,*rest])
    compare('8b','Inheritance',['All first reports']+group[:3],list(range(1,9)),inherited)
    cats=[]
    for name in labels[3:]:
        cats.append([*stats_row(main[name].to_numpy()),*stats_row(earliest[name].to_numpy())[:2]])
    compare('8c','HPO ID',hpo.hpo,[2,3,5,6,7,8,9,10,11],cats)
    tab=book('8c')
    if tab is not None:
        check('Data S8c HPO labels and threshold decisions',list(tab['Phenotype category'])==labels[3:]
              and list(tab.Status.eq('Included'))==[r[0]>=5 for r in cats],True)
    compare('8d','Subgroup',group,list(range(1,8)),np.column_stack([*blocks,shift]))
    if verification is not None:
        temp=vt('results/matched_temporal.tsv.gz').query("origin=='P90'").set_index('geneid')
        static=vt('results/cross_scores.tsv.gz').query("origin=='P90'").set_index('geneid')
        at=temp.matched_temporal.reindex(g).to_numpy()
        bs=static.cross_clean.reindex(g).to_numpy()
    else:
        r=book('6l')
        if r is None:
            return
        r=r.set_index(r['NCBI Gene ID'].astype(int)).reindex(g)
        at,bs=r['Temporal score'].to_numpy(),r['Static score'].to_numpy()
    check('Fig 3 pairs of finite scores',(np.isfinite(at)&np.isfinite(bs)).sum(),len(g))
    ma=per_group(main[group],placements(at))
    mb=per_group(main[group],placements(bs))
    diff=ma-mb
    compare('8e','Subgroup',group,[2,3,4,5],np.column_stack([events,ma,mb,diff]))
    pooled=[placements(at).mean(),placements(bs).mean()]
    for name,estimate,target in zip(['temporal','static','difference'],pooled+[pooled[0]-pooled[1]],[.764,.731,.034]):
        check('Fig 3 all first reports '+name,estimate,target,.0005)
    check('Fig 3A inheritance groups favoring temporal',(diff[:3]>0).sum(),3)
    check('Fig 3B HPO groups favoring temporal',(diff[3:]>0).sum(),21)
    target=np.array([[.775,.752,.022],[.769,.731,.038],[.637,.632,.005],[.801,.745,.055],
        [.795,.742,.053],[.789,.740,.049],[.815,.751,.064],[.793,.755,.038],[.777,.739,.038],
        [.785,.729,.056],[.791,.741,.050],[.795,.740,.056],[.782,.730,.053],[.794,.733,.062],
        [.764,.749,.015],[.759,.744,.015],[.771,.745,.026],[.751,.740,.011],[.812,.756,.056],
        [.787,.758,.029],[.773,.768,.005],[.797,.790,.007],[.744,.754,-.010],[.737,.636,.101],
        [.693,.625,.068]])
    for j,name in enumerate(group):
        check('Fig 3 '+name+' maximum error in AUROCs and difference',
              np.abs(np.array([ma[j],mb[j],diff[j]])-target[j]).max(),0,.0005)
    if not FULL_CI:
        return
    # One draw per iteration shared by all subgroups, including controls and both models.
    def weighted(score):
        ix=np.flatnonzero(y==0)
        ix=ix[np.argsort(score[ix])]
        lo=score[ix].searchsorted(score[y==1],'left')
        hi=score[ix].searchsorted(score[y==1],'right')
        def contribution(w):
            cum=np.r_[0,w[ix].cumsum()]
            return (cum[lo]+cum[hi])/(2*cum[-1])
        return contribution
    A,B=weighted(at),weighted(bs)
    rng=np.random.default_rng(35495)
    membership=np.column_stack([np.ones(len(cases),int),main[group].to_numpy(dtype=int)])
    samples=np.empty((2000,1+len(group)))
    for j in range(2000):
        w=np.bincount(rng.integers(len(g),size=len(g)),minlength=len(g))
        wp=w[y==1]
        denom=wp@membership
        samples[j]=((wp*(A(w)-B(w)))@membership)/np.where(denom,denom,np.nan)
    ci=np.nanquantile(samples,[.025,.975],axis=0).T
    check('Fig 3 overall difference lower bound vs Table S1',ci[0,0],.019,.0005)
    check('Fig 3 overall difference upper bound vs Table S1',ci[0,1],.048,.0005)
    # Reference figure dimensions for the interval comparison.
    # The graph does not print numeric CI limits. Test visual agreement within
    # 1.5 pixels (~0.00082 AUROC), allowing for line thickness and rasterization.
    # Axis: zero at column 966.5, -0.05 at 875 and +0.15 at 1241.
    whiskers=np.array([[1001.5,1054.5],[961.5,1051],[1001.5,1069],[844.5,1102.5],
        [1039.5,1096.5],[1032,1090.5],[1025.5,1085.5],[1048.5,1118],[1000,1070.5],
        [999.5,1074.5],[1031.5,1106],[1020,1098.5],[1032,1103.5],[1022.5,1101],
        [1041,1115],[953,1034],[949,1037],[967.5,1059.5],[937.5,1039],[1021.5,1117],
        [966,1075.5],[897.5,1054.5],[914.5,1048],[870.5,1025],[1036.5,1267.5],[962,1257.5]])
    offset=np.abs(966.5+1830*ci-whiskers)
    check('Fig 3 graphic only, maximum CI endpoint offset (pixels)',offset.max(),0,1.5,
          kind='Graphical comparison')


def _t_sheet(sheet, rows, cols, rowidx=None, kind='Recalculated', tol=1e-8):
    """Compare all selected numeric cells, counting missing values on only one side as errors."""
    d = book(sheet)
    if d is None:
        return
    saved = d.iloc[slice(None) if rowidx is None else rowidx, cols].to_numpy(dtype=float)
    got = np.asarray(rows, dtype=float)
    label = 'Data S' + sheet
    if saved.shape != got.shape:
        check(label+' numeric table dimensions match', 0, 1, kind=kind)
        return
    bad = ~np.isclose(got, saved, rtol=0, atol=tol, equal_nan=True)
    check(f'{label} mismatched numeric cells of {got.size}', int(bad.sum()), 0, kind=kind)
    for i, j in np.argwhere(bad)[:5]:
        rid = i if rowidx is None else rowidx[i]
        check(f'{label} data row {rid+1}, {d.iloc[:,cols].columns[j]}', got[i,j], saved[i,j],tol,kind=kind)

def _t_metrics(y, s, stable_ap=False, horizon=False):
    z = y[np.argsort(-s, kind='stable')]
    hits = z.cumsum()
    ap = ((hits[z]/(np.flatnonzero(z)+1)).mean() if stable_ap else average_precision_score(y,s))
    auc = roc_auc_score(y,s)
    if horizon:
        return [len(z), hits[-1], z.mean(), auc, ap, hits[59], z[:60].mean()/z.mean(),
                hits[99], hits[499], hits[999]]
    return [len(z),hits[-1],auc,ap,hits[99],hits[499],hits[999]/hits[-1],hits[1999]/hits[-1]]

def _t_predictions(lab):
    with np.load(io.BytesIO(read('predictions/npz/new_'+lab+'_ens.npz')),allow_pickle=False) as z:
        return z['g'], z['s']

def _t_outcomes():
    from sklearn.isotonic import IsotonicRegression
    first = q.groupby('geneid').disc_date.min()
    lag = frame('results/analysis/omim_lag.tsv').iloc[:,1:5].to_numpy()
    meta = json.loads(read('results/analysis/pubtiming_summary.json'))
    ref = [meta['lag_ref_n']]+[meta['lag_quantiles'][k] for k in ('p50','p75','p90')]
    check('S9a archived reference count vs two subperiods', lag[2:4,0].sum(), ref[0],kind='Cross-check')
    _t_sheet('9a',[ref]+lag.tolist(),slice(1,5),kind='Cross-check')
    # Creation dates are unavailable. Use archived capture fractions as inputs only.
    annual = frame('results/analysis/omim_completeness.tsv')
    counts = []
    for year, frac in zip(annual.publication_year, annual.expected_share_catalogued):
        stop = min(year+1,cuts.NOW)
        pairs = ((q.disc_date>=year)&(q.disc_date<stop)).sum()
        new = ((first>=year)&(first<stop)).sum()
        counts.append([year,pairs,new,pairs/frac,new/frac])
    check('S9b annual counts and corrected totals, discrepancies using saved capture fractions',
          (~np.isclose(counts,annual.iloc[:,[0,1,2,4,5]].values,rtol=0,atol=1e-7)).sum(),0)
    _t_sheet('9b',counts,[0,1,2,4,5])
    _t_sheet('9b',annual[['expected_share_catalogued']],[3],kind='Cross-check')
    g, s = _t_predictions('P90')
    date = first.reindex(g).to_numpy()
    gen = frame('results/analysis/gencc_pubdated_genes.tsv').set_index('geneid').gencc_first_pub.reindex(g).to_numpy()
    miss = np.isnan(date)
    extra = miss & (gen>=cuts.P90) & (gen<cuts.NOW)
    pre = miss & (gen<cuts.P90)
    check('S9c GenCC additions',extra.sum(),180)
    check('S9c GenCC pre-cutoff exclusions',pre.sum(),436)
    y = date<cuts.NOW
    all_rows = np.ones(len(g),bool)
    cases = [(y,all_rows),(y,~(date>=2024)),(date<2024,all_rows),
             (y|extra,~pre),(y|extra,~(pre|(date>=2024)|(miss&(gen>=2024))))]
    tied = q[q.disc_date.eq(q.geneid.map(first))]
    for col in ('provisional','date_imputed'):
        flag = tied.groupby('geneid')[col].all()
        cases.append((y,~np.isin(g,flag.index[flag])))
    for gap in (.25,.5,1):
        cases.append((y,~(date<cuts.P90+gap)))
    rows = [_t_metrics(label[mask],s[mask],stable_ap=True) for label,mask in cases]
    _t_sheet('9c',rows,slice(1,None))
    for i, (n,auc) in enumerate(zip([471,379,379,651,495,400,471,428,384,312],
            [.771849,.774199,.772646,.778699,.777904,.775390,.771849,.764251,.762520,.758959])):
        check(f'S9c endpoint {i+1} events',rows[i][1],n)
        check(f'S9c endpoint {i+1} AUROC',rows[i][2],auc,5.01e-7)

    # Fit the rank calibration on earlier cutoffs, never on the test interval.
    frames = []
    for lab in ('P60','P70','P80','P90'):
        g, s = _t_predictions(lab)
        rank = frame('predictions/held_out_scores/new_'+lab+'_ens.tsv.gz',
                     usecols=['rank','geneid']).set_index('geneid')['rank']
        frames.append(pd.DataFrame(dict(pct=pd.Series(s).rank(ascending=False,pct=True),
            r=rank.reindex(g).to_numpy(),date=first.reindex(g).to_numpy(),start=cuts[lab])))
    rows = []
    for h,i,expected in [(2,1,458.691542),(2,2,443.268009),(2,3,414.305979),(6,3,1203.900971)]:
        tr = pd.concat(frames[:i if h==2 else 1],ignore_index=True)
        te = frames[i].sort_values('r')
        x = tr.pct.to_numpy()
        fit = IsotonicRegression(increasing=False).fit_transform(x,(tr.date<tr.start+h).astype(float))
        order = np.argsort(x)
        avg = pd.Series(fit[order]).rolling(301,center=True,min_periods=1).mean().values
        u, inv = np.unique(x[order],return_inverse=True)
        pred = np.interp(te.pct,u,np.bincount(inv,weights=avg)/np.bincount(inv))
        y = (te.date<te.start+h).to_numpy()
        check(f'S9d {h}-year transfer test {i}, expected events',pred.sum(),expected,1e-5)
        for k in (len(y),100,500,1000,2000):
            exp, obs = pred[:k].sum(), y[:k].sum()
            rows.append([k,exp,obs,obs/exp,np.mean((pred[:k]-y[:k])**2)])
    _t_sheet('9d',rows,slice(5,None),tol=1e-6)

def _pubdates():
    # Rebuild the decimal dates for PMIDs represented in the archived metadata.
    import re
    month = dict(zip('jan feb mar apr may jun jul aug sep oct nov dec'.split(),range(12)))
    def dec(s):
        try:
            y,m,d = map(int,str(s)[:10].split('/'))
            return y + (m-1)/12 + (d-1)/365
        except ValueError:
            return np.nan
    def epub(s):
        p = str(s).split()
        if not p or not p[0].isdigit():
            return np.nan
        m = month.get(p[1][:3].lower(),0) if len(p)>1 else 0
        d = int(p[2]) if len(p)>2 and p[2].isdigit() else 1
        return int(p[0]) + m/12 + (d-1)/365
    t = frame('intermediate/pubmed_pubdate.tsv')
    year_only = t.pmid[t.pubdate.astype(str).str.fullmatch(r'\d{4}(\s*-\s*\d{4})?')]
    issues = {}
    for pm,s in zip(t.pmid,t.pubdate):
        m = re.match(r'(\d{4})\s+([A-Za-z]{3})[a-z]*\s*(\d{1,2})?',str(s))
        if m and month.get(m[2].lower(),0)>0:
            issues[pm] = int(m[1])+month[m[2].lower()]/12+(int(m[3] or 1)-1)/365
    parts = [frame('intermediate/pubmed_meta'+n+'.tsv',usecols=['pmid','sortpubdate','epubdate','entrezdate']) for n in ('','3')]
    t = pd.concat(parts).drop_duplicates('pmid',keep='last').set_index('pmid')
    printed = t.sortpubdate.map(dec)
    y = np.floor(printed)
    alt = np.fmin(t.entrezdate.map(dec),t.epubdate.map(epub))
    ok = (alt>=y-1)&(alt<y+2)&((alt-y).abs()>1e-6)
    replace = t.sortpubdate.str[4:10].eq('/01/01') & t.index.isin(issues)
    printed = printed.mask(replace,t.index.map(issues))
    return np.fmin(printed,alt).mask(t.index.isin(year_only),alt.where(ok,y+.5)).dropna()

def _t_leakage():
    def src(n,fields):
        return frame('features/source_tables/'+n+'.tsv', usecols=fields.split())
    def nuniq(d):
        return d.geneid.nunique()
    def count(d,field=None):
        group = d.groupby('geneid',sort=False)
        v = group.size() if field is None else group[field].nunique()
        return v.reindex(genes.index,fill_value=0).values
    first = q.groupby('geneid').disc_date.min().reindex(genes.index)
    # Test all ties at the first qualifying date, including ties across phenotypes.
    tied = q[q.disc_date.eq(q.geneid.map(first))][['geneid','disc_pmid']].drop_duplicates()
    tied = tied.rename(columns={'disc_pmid':'pmid'})
    curve = frame('intermediate/pmid_date_curve.tsv')
    pubdate = _pubdates()
    mapped = q.disc_pmid.map(pubdate)
    check('S17 nuclear pairs covered by archived PubMed metadata',mapped.notna().sum(),6533)
    check('S17 date disagreements for covered pairs',((mapped-q.disc_date).abs()>1e-6).sum(),0)
    lit, edges = src('lit','geneid pmid'), src('ppi','a b pmid')
    mouse = src('mouse','geneid pmid mp')
    cohort = frame('curation/cohort/cohort_genes_all.tsv',usecols=['geneid','pmid','cohort_date','label'])
    cohort = cohort[cohort.geneid.isin(genes.index)]
    go = src('go_ann','geneid date pmid evidence go')
    go = go[~go.evidence.isin('IEA IBA ISS ISO ISA ISM IGC RCA IKR IRD'.split())]
    audit, coverage, dates, stamps = [],[],[],[]
    feature_errors = late_gene_count = 0
    strict_counts = []
    for lab,c in cuts.drop('NOW').items():
        threshold = np.interp(c,curve.date,curve.pmid)
        eligible = first.index[~(first<c)]
        new = first.index[(first>=c)&(first<cuts.shift(-1)[lab])]
        target = tied[tied.geneid.isin(new)]
        month = int(c)*100 + int(12*(c-int(c)))+1
        ec = edges[edges.pmid<threshold]
        mc = mouse[mouse.pmid<threshold]
        lc = lit[lit.pmid<threshold]
        cc = cohort[cohort.cohort_date<c]
        gc = go[(go.pmid>0)&(go.pmid<threshold)]
        uncited = go[(go.pmid==0)&(go.date<=month*100+1)]
        retained_dates = pd.concat([gc.date,uncited.date])
        strict_counts.append(((retained_dates>0)&(retained_dates//100<month)).sum())
        e = ec[['a','b']].drop_duplicates()
        degree = sum(e[col].value_counts(sort=False).reindex(genes.index,fill_value=0).values for col in ('a','b'))
        expected = np.column_stack([count(lc),degree,count(gc),count(pd.concat([gc,uncited]),'go'),count(mc,'mp')])
        cols = 'lit_log_n ppi_log_deg go_log_n_exp go_log_n_terms mouse_log_n'
        t = src('time_'+lab,'geneid dis_known '+cols).set_index('geneid').reindex(genes.index)
        t4 = src('time4_'+lab,'geneid coh_n_papers').set_index('geneid').reindex(genes.index)
        feature_errors += (~np.isclose(t[cols.split()],np.log1p(expected),atol=1e-8,rtol=0)).sum()
        feature_errors += (t4.coh_n_papers!=count(cc,'label')).sum() + (t.dis_known!=(first<c)).sum()
        ppi = pd.concat([ec[[x,'pmid']].rename(columns={x:'geneid'}) for x in ('a','b')],ignore_index=True)
        for d in (lc,ppi,gc,mc,cc):
            pairs = d[['geneid','pmid']].drop_duplicates()
            cand = pairs[pairs.geneid.isin(eligible)]
            ev = cand[cand.geneid.isin(new)]
            matches = nuniq(ev.merge(target,on=['geneid','pmid']))
            audit.append([len(eligible),len(new),len(pairs),nuniq(pairs),len(cand),nuniq(cand),len(ev),nuniq(ev),matches])
            ids = d.pmid[d.pmid>0].unique()
            known = pubdate.reindex(ids).dropna()
            late_ids = known.index[known>=c]
            if len(late_ids):
                late_gene_count += nuniq(cand[cand.pmid.isin(late_ids)])
            coverage.append([len(ids),len(known),len(known)/len(ids) if len(ids) else np.nan,(known>=c).sum(),matches])
        late = gc.date//100>month
        cand = gc.geneid.isin(eligible)
        dates.append([int(np.ceil(threshold)-1),len(gc),nuniq(gc),late.sum(),nuniq(gc[late]),len(eligible),
                      cand.sum(),nuniq(gc[cand]),(late&cand).sum(),nuniq(gc[late&cand])])
        stamps.append([len(gc),late.sum(),late.mean(),len(eligible),dates[-1][-1],len(new),new.isin(gc.geneid[late]).sum()])
    check('S17 date-restricted feature and eligibility discrepancies, seven cutoffs',feature_errors,0)
    check('S17d strict prior-month GO row counts, cutoff discrepancies',
          np.count_nonzero(np.array(strict_counts)!=[16353,34021,60762,84522,109994,132928,155372]),0)
    check('S17g same-gene first-report matches across 35 source windows',sum(v[-1] for v in audit),0)
    check('S17b dated retained PMID occurrences at or after cutoff',sum(v[-2] for v in coverage),1)
    check('S17b eligible genes linked to dated late PMIDs',late_gene_count,0)
    check('S17c Aug 2020 event genes with later GO rows',stamps[-1][-1],394)
    for j,name,ref in [(1,'all rows',257441),(3,'later rows',115516),(6,'eligible rows',160454),
                       (8,'later eligible rows',73057),(9,'eligible genes with later rows',10671)]:
        check('S17h Aug 2020 GO '+name,dates[-1][j],ref)
    for sheet,rows,start in [('17g',audit,3),('17h',dates,2),('17c',stamps,1),('17b',coverage,2)]:
        _t_sheet(sheet,rows,slice(start,None))

def _t_window(lab):
    g, s = _t_predictions(lab)
    first = q.groupby('geneid').disc_date.min().reindex(g)
    end = cuts.P70+10 if lab=='P70' else cuts.NOW
    return g, s, (first<end).to_numpy()

def _t_horizon():
    rows = []
    for lab in ('P70','P90'):
        g, s, y = _t_window(lab)
        rows.append(_t_metrics(y,s,horizon=True))
    _t_sheet('18b',rows,slice(3,None),[0,5])
    for name,j,ref in [('events',1,1433),('AUROC',3,.784554772015),('AP',4,.280932495505),
                       ('top 60 hits',5,35),('top 60 enrichment',6,6.53186787625)]:
        check('S18b ten-year reference '+name,rows[0][j],ref,1e-9)
    _, s, y = _t_window('P70')
    cases, controls = np.flatnonzero(y), np.flatnonzero(~y)
    count = round(len(cases)*4462/1584)
    check('S18c controls sampled per draw',count,4037)
    rng = np.random.default_rng(20152025)
    # Rank once. Compute AP at distinct thresholds and AUROC with half-credit for ties.
    order = np.argsort(-s,kind='stable')
    keep = y.copy()
    draws = []
    for _ in range(1000):
        pick = rng.choice(controls,size=count,replace=False)
        keep[pick] = True
        idx = order[keep[order]]
        keep[pick] = False
        z = y[idx]
        last = np.flatnonzero(np.r_[np.diff(s[idx])!=0,True])
        tp = z.cumsum()[last]
        fp = last+1-tp
        pos = np.diff(tp,prepend=0)
        neg = np.diff(fp,prepend=0)
        auc = ((tp-.5*pos)*neg).sum()/(float(len(cases))*count)
        ap = (pos*tp/(last+1)).sum()/len(cases)
        draws.append([auc,ap,z[:60].mean()/z.mean()])
    vals = np.array(draws)
    rows = np.vstack([np.array(rows[0])[[3,4,6]],vals.mean(axis=0),np.quantile(vals,[.5,.025,.975],axis=0)]).T
    _t_sheet('18c',rows,slice(1,None))
    for j,(name,expected) in enumerate([('AUROC',.784538897007),('AP',.559449902238),('enrichment',3.14598162363)]):
        check('S18c mean '+name+' across 1,000 draws',rows[j,1],expected,1e-9)

def check_timing():
    _t_outcomes()
    _t_horizon()
    _t_leakage()

def check_sensitivity():
    tiers = vt('results/feature_tiers.tsv')
    sizes = [(tiers.first_tier<=letter).sum() for letter in 'ABCD']
    features = read('features/model_inputs_npz/columns.txt').decode('utf-8-sig').splitlines()
    check('S17f predictor IDs and order agree',int(features==tiers.feature.tolist()),1,kind='Cross-check')
    check('S17f unique predictors',tiers.feature.nunique(),276)
    for letter,size,ref in zip('ABCD',sizes,[87,140,231,276]):
        check('S17f cumulative set '+letter,size,ref)
    d = book('17f')
    if d is not None:
        actual = d.iloc[:,0].map(tiers.set_index('feature').first_tier)
        errors = (actual!=d.iloc[:,1]).sum()
        for i,letter in enumerate('ABCD'):
            errors += (np.where(actual.fillna('Z')<=letter,'Yes','No')!=d.iloc[:,i+2]).sum()
        check('S17f unique workbook predictors',d.iloc[:,0].nunique(),276,kind='Cross-check')
        check('S17f tier and membership discrepancies',errors,0,kind='Cross-check')
    go = vt('results/time_go_scores.tsv.gz')
    first = q.groupby('geneid').disc_date.min().reindex(genes.index)
    go_rows, tier_rows = [], []
    for lab in ('P60','P70','P80','P90'):
        eligible = first.index[~(first<cuts[lab])]
        for name, tab, cols, dest in [('GO',go.loc[go.origin==lab],['as_archived','prior_month','no_GO'],go_rows),
                ('tier',vt('results/scores_'+lab+'.tsv.gz'),['tier_'+l for l in 'ABCD'],tier_rows)]:
            ids = pd.Index(tab.geneid)
            check(f'S17 {lab} {name} candidate differences or duplicates',
                  len(ids.symmetric_difference(eligible))+ids.duplicated().sum(),0)
            y = (first.reindex(ids)<cuts.shift(-1)[lab]).to_numpy()
            check(f'S17 {lab} {name} event discrepancies',(y!=tab['label' if name=='GO' else 'y'].values).sum(),0)
            for col in cols:
                dest.append(_t_metrics(y,tab[col].to_numpy()))
    n = len(features)
    ngo = sum(c.startswith('go_') for c in features)
    check('S17d GO predictors omitted',ngo,38)
    _t_sheet('17d',np.tile([n,n,n-ngo],4)[:,None],[2])
    _t_sheet('17e',np.tile(sizes,4)[:,None],[2])
    _t_sheet('17d',go_rows,slice(3,None))
    _t_sheet('17e',tier_rows,slice(3,None))
    for name,row,ref in zip(('archived','prior month','no GO','A','B','C','D'),go_rows[-3:]+tier_rows[-4:],
             [.767889077053,.767020737036,.761802260797,.701763675664,.744647527405,.761937529845,.767889077053]):
        check('S17 Aug 2020 AUROC '+name,row[2],ref,1e-9)
    rows = []
    for lab in ('P70','P90'):
        g,s,y = _t_window(lab)
        rows.append(_t_metrics(y,s,horizon=True))
        for name,cols in [('matched_temporal',['matched_temporal']),('cross_scores',['cross_clean']),
                          ('adapted_'+lab,['pass1','pass2'])]:
            t = vt('results/'+name+'.tsv.gz')
            t = t[t.origin==lab]
            if 'known' in t:
                t = t[t.known==0]
            ids = pd.Index(t.geneid)
            check(f'S18b {lab} {name} candidate differences or duplicates',
                  len(ids.symmetric_difference(pd.Index(g)))+ids.duplicated().sum(),0)
            for col in cols:
                rows.append(_t_metrics(y,t.set_index('geneid')[col].reindex(g).to_numpy(),horizon=True))
    saved = vt('results/horizon_comparison.tsv').iloc[:,2:].to_numpy(dtype=float)
    check('S18b all models, discrepancies vs archived horizon metrics',
          (~np.isclose(rows,saved,rtol=0,atol=1e-8)).sum(),0)
    nmatch = int(mask_for_match(tiers.feature).sum())
    _t_sheet('18b',np.tile([n]+[nmatch]*4,2)[:,None],[2])
    _t_sheet('18b',rows[1:5]+rows[6:],slice(3,None),[1,2,3,4,6,7,8,9])


def check_rankings():
    pairs=q.sort_values(["geneid","disc_date","disc_pmid","pheno_mim"]).copy()
    pairs["key"]=[f"P{i:04}" for i in range(1,len(pairs)+1)]
    pairs=pairs.set_index("key")
    refs=analysis("test_hits")
    for code,(ids,y,s) in zip("def",final_scores()):
        order=ordered(s)
        tab=book("10"+code)
        ix=ids[order]
        if tab is not None:
            numeric_sheet("10"+code,np.column_stack((np.arange(1,len(ix)+1),ix,s[order],y[order])),[0,2,3,4],1e-12)
            check("S10"+code+" differing gene symbols",(genes.reindex(ix).to_numpy()!=tab.iloc[:,1]).sum(),0,kind="Cross-check")
        if code=="e":
            continue
        pos=ids[y==1]
        u=pairs[pairs.geneid.isin(pos)&pairs.disc_date.ge(cuts.P90)]
        if code=="d":
            e=u[u.disc_date==u.groupby("geneid").disc_date.transform("min")]
            ties=e[e.geneid.duplicated(keep=False)]
            check("S10a · first genes versus event IDs",len(set(refs.geneid)^set(pos)),0)
            check("S10a · selected pairs outside earliest date",len(set(zip(refs.geneid,refs.pheno_mim))-set(zip(e.geneid,e.pheno_mim))),0)
            check("S10b · genes with multiple earliest pairs",ties.geneid.nunique(),10)
            check("S10b · all tied pairs",len(ties),21)
            tabs=[("a",e.merge(refs[["geneid","pheno_mim"]],on=["geneid","pheno_mim"])),("b",ties)]
        else:
            tabs=[("c",u)]
        for letter,subset in tabs:
            t=book("10"+letter)
            if t is None:
                continue
            label="S10"+letter
            truth=pairs.loc[t["Study pair"]]
            check(label+" · selected publication key differences",
                  len(set(zip(truth.geneid,truth.pheno_mim))^set(zip(subset.geneid,subset.pheno_mim))),0)
            rank=t.Rank.to_numpy(int)-1
            bad=(ix[rank]!=truth.geneid.to_numpy())|(t["NCBI Gene ID"].to_numpy(int)!=ix[rank])|(y[order][rank]!=1)
            bad|=(t.PMID.to_numpy(int)!=truth.disc_pmid.to_numpy(int))
            bad|=(t.Gene.to_numpy()!=genes.reindex(ix[rank]).to_numpy())
            if letter!="b":
                bad|=t["Genes at score"].to_numpy()!=pd.Series(s[order][rank]).map(pd.Series(s).value_counts()).to_numpy()
            if letter=="a":
                bad|=t["First-date pairs"].to_numpy()!=e.groupby("geneid").size().reindex(ix[rank]).to_numpy()
            if letter=="b":
                bad|=t["Used in S10a"].eq("Yes").to_numpy()!=t["Study pair"].isin(book("10a")["Study pair"]).to_numpy()
            check(label+" · mismatched event rows",bad.sum(),0)

def check_prospective():
    now=set(q.loc[q.geneid.isin(genes.index),"geneid"])
    candidates=set(genes.index)-now
    for arm,code,target,want in [("new","11a",candidates,14597),("known","12",now,4686)]:
        f=analysis("prospective_"+arm).sort_values("rank")
        ids=f.geneid.to_numpy()
        t=book(code)
        label="S"+code+" · "
        check(label+"genes",len(f),want)
        check(label+"gene set disagreements",len(set(ids)^target)+f.geneid.duplicated().sum(),0)
        check(label+"symbols differing",np.sum(f.symbol.to_numpy()!=genes.reindex(ids).to_numpy()),0)
        check(label+"ordered by decreasing score",f.score.is_monotonic_decreasing,True)
        check(label+"uninterrupted rank sequence",np.array_equal(f["rank"],np.arange(1,len(ids)+1)),True)
        if t is not None:
            ties=f.groupby("score").geneid.transform("size")
            numeric_sheet(code,np.column_stack((f["rank"],ids,f.score,ties)),[0,2,4,5],1e-12,"Cross-check")
            check(label+"public gene symbols differing",np.sum(f.symbol.to_numpy()!=t.iloc[:,1].to_numpy()),0,kind="Cross-check")
        if arm=="new":
            top=ids[:500]
    t=book("11a")
    if verification is not None:
        ev=vt("literature/evidence_500.tsv").sort_values("rank")
        check("S11 · screened genes and order",np.array_equal(top,ev.geneid),True)
        mapping={"human report":"Human report","lead":"Preliminary lead","no report located":"No report located"}
        status=ev.status.map(mapping).to_numpy()
        qa=vt("literature/qa.tsv").sort_values("rank")
        check("S11c · additionally reviewed genes",len(qa),12)
        check("S11c · validated categories",np.array_equal(status[qa["rank"].to_numpy(int)-1],qa.status.map(mapping)),True,kind="Cross-check")
        if t is not None:
            check("S11a · public labels differ",np.sum(status!=t.iloc[:500,-1].to_numpy()),0,kind="Cross-check")
    elif t is not None:
        status=t.iloc[:500,-1].to_numpy()
    else:
        skip("S11 literature classifications","Provide the private or released data ZIP.")
        return
    rows=[]
    for n,targets in [(100,[40,36,24]),(500,[204,152,144])]:
        for label,goal in zip(["Human report","Preliminary lead","No report located"],targets):
            k=np.sum(status[:n]==label)
            check(f"Literature review · top {n} · "+label,k,goal)
            rows.append([n,k,k/n])
    check("Evidence or lead among top 500",np.sum(status!="No report located"),356)
    check("Ranks 101–500 · human report (%)",100*np.mean(status[100:]=="Human report"),41,.5)
    check("Ranks 101–500 · any evidence (%)",100*np.mean(status[100:]!="No report located"),70,.5)
    if t is not None:
        numeric_sheet("11b",rows,[2,3,4])
        tt=book("11c")
        check("S11c · changed categories",(tt["Initial category"]!=tt["Final category"]).sum(),3,kind="Cross-check")
        check("S11c · final label discrepancies",np.sum(tt["Final category"].to_numpy()!=status[tt.Rank.to_numpy(int)-1]),0,kind="Cross-check")
        check("S11e · screened ID discrepancies",np.sum(book("11e").iloc[:,2].to_numpy(int)!=top),0,kind="Cross-check")
        check("S11a · beyond rank 500 marked unscreened",(t.iloc[500:,-1]=="Not screened").sum(),14097,kind="Cross-check")


def refit_model(x,y,d,seed,scalar):
    print(f"  Training depth {d}, seed {seed} ({len(x):,} rows, {x.shape[1]} predictors)",flush=True)
    model = HistGBM(n_estimators=300 if d==4 else 400,learning_rate=.05 if d==4 else .03,
                    max_depth=d,colsample=.5,neg_rate=.25,min_samples_leaf=20 if d==4 else 30,
                    random_state=seed)
    model.exp_function = scalar_exp if scalar else _reference_exp
    return model.fit(x,y)

def training():
    blocks = [inputs("new_"+p,"Xy") for p in ("P60","P70","P80")]
    return np.vstack([b[0] for b in blocks]),np.concatenate([b[1] for b in blocks])

def compare_scores(label,g,y,s,original,full=False):
    def test(name,got,want,tol=0):
        check(label+" · "+name,got,want,tol,kind="Refit")
    a,b=ordered(s),ordered(original)
    test("scores within 1e-12",int(np.sum(np.abs(s-original)<=1e-12)),len(g))
    test("identical rank positions",int(np.sum(a==b)),len(g))
    test("Spearman rank correlation",stats.spearmanr(s,original)[0],1.,1e-12)
    test("AUROC",roc_auc_score(y,s),roc_auc_score(y,original),1e-12)
    ap=lambda v: metrics(y,v)[4] if full else average_precision_score(y,v)
    test("average precision",ap(s),ap(original),1e-12)
    for k in (100,500,1000,2000):
        test(f"top {k} overlap",len(set(a[:k])&set(b[:k])),k)
        test(f"top {k} events",int(y[a[:k]].sum()),int(y[b[:k]].sum()))

def primary_refit():
    x,y=training()
    t,yt,g=inputs("new_P90")
    raw,models=[],[]
    for d,seeds in ((4,[0,1]),(5,[2,3])):
        tmp=[]
        for seed in seeds:
            m=refit_model(x,y,d,seed,True)
            if seed==seeds[0]:
                models.append(m)
            tmp.append(m.decision_function(t))
        raw.append(np.mean(tmp,axis=0))
    ids,labels,original=saved("new_P90_ens")
    check("Primary refit · gene and label alignment",np.array_equal(g,ids) and np.array_equal(yt,labels),True,kind="Refit")
    compare_scores("Full temporal",g,yt,compound_scores(raw),original,True)
    return models

def paired_refit():
    x,y=training()
    t,yt,g=inputs("new_P90")
    x=x[:,keep].astype(float)
    t=t[:,keep].astype(float)
    ref=None
    if verification is not None or release is not None:
        static_scores,temporal_scores=matched_references()
        ref=static_scores.merge(temporal_scores,on=["origin","geneid","y"],validate="one_to_one")
        ref=ref.loc[ref.origin=="P90"].set_index("geneid").loc[g]
        check("Matched refit · candidate labels",np.array_equal(yt,ref.y),True,kind="Refit")
    m=[refit_model(x,y,d,d-4,False).decision_function(t) for d in (4,5)]
    if ref is None:
        matched_point_checks("Matched temporal",yt,compound_scores(m))
    else:
        compare_scores("Matched temporal",g,yt,compound_scores(m),ref.matched_temporal.to_numpy())
    del x,t
    a,ids=inputs("pair_P90","Xg")
    known=np.isin(ids,q.loc[q.disc_date<cuts["P90"],"geneid"])
    check("Static refit · eligible order",np.array_equal(ids[~known],g),True,kind="Refit")
    a=a[:,keep].astype(float)
    fold=np.full(len(a),-1)
    fold[np.random.RandomState(20261219).permutation(np.flatnonzero(~known))]=np.arange(len(g))%4
    cf=fold[~known]
    if ref is not None:
        check("Static refit · fold assignments",np.count_nonzero(cf!=ref.fold.to_numpy()),0,kind="Refit")
    scores=np.zeros(len(g))
    raw=np.zeros((2,len(g)))
    for k in range(4):
        tr=fold!=k
        print("  Static fold",k+1,"of 4",flush=True)
        for d in (4,5):
            model=refit_model(a[tr],known[tr].astype(int),d,d-4,False)
            raw[d-4,cf==k]=model.decision_function(a[~tr])
        scores[cf==k]=compound_scores(raw[:,cf==k])
    if ref is None:
        matched_point_checks("Matched static, within folds",yt,scores)
        matched_point_checks("Matched static, pooled ranks",yt,compound_scores(raw))
        return
    compare_scores("Matched static, within folds",g,yt,scores,ref.cross_clean.to_numpy())
    compare_scores("Matched static, pooled ranks",g,yt,compound_scores(raw),ref.cross_clean_pooled.to_numpy())


def groups(cols):
    G = {
        'constraint': [c for c in cols if c.startswith('gnomad_')],
        'expression': [c for c in cols if c.startswith(('gtex_', 'hpa_spec_', 'hpa_tissue_', 'hpa_not_detected', 'hpa_cell_'))],
        'protein_class_location': [c for c in cols if c.startswith(('hpa_class_', 'hpa_loc_', 'hpa_secreted', 'up_', 'mitocarta'))],
        'gene_structure': [c for c in cols if c.startswith(('ens_', 'chrX', 'chrY'))],
        'orthology_essentiality': [c for c in cols if c.startswith(('orth_', 'core_essential', 'nonessential'))],
        'literature_naming': [c for c in cols if c.startswith(('lit_', 'name_'))],
        'gene_ontology': [c for c in cols if c.startswith('go_')],
        'protein_interactions': [c for c in cols if c.startswith('ppi_')],
        'mouse_phenotypes': [c for c in cols if c.startswith('mouse_')],
        'paralogs_families': [c for c in cols if c.startswith(('para_', 'fam_'))],
        'coexpression_neighbors': [c for c in cols if c.startswith('coexp_')],
        'category_neighbors': [c for c in cols if c.startswith(('cx_', 'cxr_', 'pp_', 'ppr_'))],
        'disease_status': [c for c in cols if c.startswith('dis_')],
        # version 2 additions
        'shet': [c for c in cols if c.startswith('shet_')],
        'depmap': [c for c in cols if c.startswith('depmap_')],
        'impc': [c for c in cols if c.startswith('impc_')],
        'brain_dev': [c for c in cols if c.startswith('bs_')],
        'systematic_interactomes': [c for c in cols if c.startswith(('huri_', 'bioplex_'))],
        'coessential_neighbors': [c for c in cols if c.startswith('coess_')],
        'cohort_reports': [c for c in cols if c.startswith('coh_')],
        # version 3 addition: mapped-but-unsolved disease loci (60_mapped_loci.py)
        'mapped_loci': [c for c in cols if c.startswith('loc_')],
    }
    return G
def check_shuffles(models):
    """Permute the already binned columns. Only trees using a shuffled predictor need rescoring."""
    x,y,g=inputs("new_P90")
    bins=models[0]._bin(x)
    if not np.array_equal(bins,models[1]._bin(x)):
        raise ValueError("Feature bins differed across the two fitted models")
    cache=[[(set(t[0][t[0]>=0]),m._tree_predict(t,bins)) for t in m.trees] for m in models]
    def score(idx=(),permutation=None):
        b=bins
        if len(idx):
            b=bins.copy()
            b[:,idx]=bins[permutation][:,idx]
        out=[]
        for m,prev in zip(models,cache):
            a=np.full(len(b),m.base)
            for t,(used,v) in zip(m.trees,prev):
                a+=v if used.isdisjoint(idx) else m._tree_predict(t,b)
            out.append(a)
        return compound_scores(out)
    def test(name,a,b,tol=1e-10):
        check(name,a,b,tol,kind="Refit")
    original=score()
    auc,ap=metrics(y,original)[3:5]
    test("Figure 4B · permutation baseline AUROC",auc,.768,.0005)
    imp=analysis("importance_features").set_index("feature")
    splits=sum(m.split_counts() for m in models)
    # Selection at a tied split-count boundary can depend on the NumPy build.
    test("Top 40 by split count · all at or above threshold",
         sum(splits[cols.index(c)]>=np.sort(splits)[-40] for c in imp.index),40,0)
    test("Selected predictors above the threshold omitted",sum(c not in imp.index for c,n in zip(cols,splits) if n>np.sort(splits)[-40]),0,0)
    drops={}
    for ix,(c,row) in enumerate(imp.iterrows()):
        if ix%10==0:
            print("  Permuting predictors",ix+1,"through",ix+10,flush=True)
        j=cols.index(c)
        test(c+" · split count",splits[j],row.splits,0)
        rng=np.random.RandomState(1000+j)
        drops[c]=np.mean([auc-roc_auc_score(y,score([j],rng.permutation(len(x)))) for _ in range(2)])
        test(c+" · mean AUROC decrease",drops[c],row.auroc_drop)
        ok=~np.isnan(x[:,j])
        test(c+" · Spearman correlation",stats.spearmanr(x[ok,j],original[ok])[0],row.spearman_with_score)
    test("Figure 4B · largest decrease from paralog identity",max(drops,key=drops.get)=="para_max_ident",True,0)
    test("Figure 4B · maximum decrease",max(drops.values()),.00679,.000005)
    rng=np.random.RandomState(0)
    gi=analysis("importance_groups").set_index("group")
    for name,names in groups(cols).items():
        if not names:
            continue
        print("  Permuting group",name,flush=True)
        ix=[cols.index(c) for c in names]
        v=np.array([metrics(y,score(ix,rng.permutation(len(x))))[3:5] for _ in range(3)])
        delta=[auc,ap]-v.mean(axis=0)
        test(name+" · mean AUROC decrease",delta[0],gi.loc[name,"auroc_drop"])
        test(name+" · mean AP decrease",delta[1],gi.loc[name,"auprc_drop"])


def extra_refit(task):
    """Secondary held-out model or one of the two prospective models."""
    prospective=task!="any"
    origin="NOWpred" if prospective else "P90"
    target="new" if task=="new" else "pair"
    periods=["P70","P80","P90"] if prospective else ["P60","P70","P80"]
    blocks=[inputs(target+"_"+p,"Xy") for p in periods]
    x,y=np.vstack([t[0] for t in blocks]),np.concatenate([t[1] for t in blocks])
    del blocks
    test,ids=inputs(target+"_"+origin,"Xg")
    raw=[]
    for d,seeds in ((4,(0,1)),(5,(2,3))):
        a=[refit_model(x,y,d,k,True).decision_function(test) for k in seeds]
        raw.append(np.mean(a,axis=0))
    pred=compound_scores(raw)
    if not prospective:
        g,y,s=saved("pair_P90_ens")
        check("Any-pair refit · gene order",np.array_equal(ids,g),True,kind="Refit")
        compare_scores("Any pair",g,y,pred,s,True)
        m=np.isin(g,q.loc[q.disc_date<cuts.P90,"geneid"])
        compare_scores("Additional phenotype",g[m],y[m],pred[m],s[m],True)
        return
    if task=="known":
        mask=np.isin(ids,q.geneid)
        ids,pred=ids[mask],pred[mask]
    ref=analysis("prospective_"+task).sort_values("rank")
    expect=ref.geneid.to_numpy()
    observed=ids[ordered(pred)]
    label="Prospective "+task+" · "
    check(label+"identical rank positions",np.sum(observed==expect),len(ids),kind="Refit")
    scores=ref.set_index("geneid").score.reindex(ids).to_numpy()
    check(label+"scores within 1e-12",np.sum(np.abs(scores-pred)<=1e-12),len(ids),kind="Refit")
    check(label+"Spearman rank correlation",stats.spearmanr(scores,pred)[0],1.,1e-12,kind="Refit")
    for k in [100,500,1000]:
        check(label+f"top {k} overlap",len(set(observed[:k])&set(expect[:k])),k,kind="Refit")


def audit():
    global section,records,notes,source,base,verification,release,genes,q,cuts,cols,keep,inputs_used
    workbook.cache_clear()
    records,notes=[],[]
    verification=release=None
    section="Input coverage"
    src,private,public = options.study,options.verification,options.supplement
    start=time.monotonic()
    inputs_used=[]
    print("Mendelian gene discovery | Authorized local study audit")
    for p in [src,private,public]:
        if p:
            print("Using",p,flush=True)
            sha=hashlib.sha256()
            with p.open("rb") as handle:
                for block in iter(lambda:handle.read(2**20),b""):
                    sha.update(block)
            inputs_used.append((p.name,sha.hexdigest()))
    print("Extra refits:",EXTRA_REFITS and REFIT,"| Bootstrap:",FULL_CI," | Final-interval refits:",REFIT," | Permutations:",PERMUTATIONS and REFIT)
    source=zipfile.ZipFile(src)
    try:
        base=prefix(source,"catalog/pairs_final.tsv")
        q=frame("catalog/pairs_final.tsv").query("geneid!=4508").copy()
        genes=frame("features/source_tables/genes.tsv").set_index("geneid").symbol
        cuts=frame("catalog/cutoffs.tsv").set_index("label").cutoff
        cols=read("features/model_inputs_npz/columns.txt").decode("utf-8-sig").splitlines()
        keep=mask_for_match(cols)
        if private:
            run("Private archive",lambda:open_private(private))
        if public:
            run("Data S1–S18 · workbook integrity",lambda:open_public(public))
        section="Input coverage"
        if release is None:
            skip("Workbook comparisons","AJHG_Supplementary_Data.zip unavailable.")
        if verification is None:
            skip("Earlier static variants, GO, feature tiers and alternative horizon models","Private verification archive unavailable.")
            if release is None:
                skip("Matched inference, reference rankings and Figure 3 subgroups","No matched scores available.")
            else:
                note("Matched inference uses the per-gene scores in Data S6i–S6l.")
        if not FULL_CI:
            skip("Bootstrap intervals","FULL_CI is False.")
        run("Catalog and eligibility · Figure S1",check_catalog)
        run("Curation decisions and reference years",check_reviews)
        run("Manual assignments · Data S16",check_manual)
        run("Discovery history · Data S13–S15",check_history)
        run("Predictor design and interval labels · Figures S1–S2",check_design)
        run("Full temporal performance · Table 1 and Data S6",check_primary)
        run("Enrichment and deciles · Figure 1",check_enrichment)
        if verification is not None or release is not None:
            run("Matched comparisons · Figure 2 and Tables S1–S2",check_matched)
        run("Inheritance and phenotype · Figures 3 and S3",check_subgroups)
        run("Ablation and predictor contributions · Figure 4",check_ablation)
        run("Publication timing, outcomes and leakage",check_timing)
        if verification is not None:
            run("Predictor availability and sensitivity analyses",check_sensitivity)
        run("Held-out rankings · Data S10",check_rankings)
        run("Prospective rankings and literature categories · Data S11–S12",check_prospective)
        run("Mapped loci · Data S13",check_locus_scores)
        workbook.cache_clear()
        if REFIT:
            models=run("Refit · full temporal model",primary_refit)
            run("Refit · matched temporal and static models",paired_refit)
            if PERMUTATIONS and models is not None:
                run("Refit · individual and group shuffles",lambda:check_shuffles(models))
            else:
                skip("Shuffles","Disabled or primary refit unavailable.")
            if EXTRA_REFITS:
                run("Refit · any new pair and additional phenotypes",lambda:extra_refit("any"))
                run("Refit · prospective first reports",lambda:extra_refit("new"))
                run("Refit · prospective additional phenotypes",lambda:extra_refit("known"))
            else:
                section="Run settings"
                skip("Secondary and prospective refits","EXTRA_REFITS is False.")
        else:
            section="Run settings"
            skip("Refits and shuffles","REFIT is False. Saved-score analyses still ran.")
    finally:
        for z in (source,verification,release):
            if z is not None:
                z.close()
    print(f"\nElapsed time {(time.monotonic()-start)/60:.1f} min")
    return report()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, required=True, help="Trusted local v2.6 study ZIP")
    ap.add_argument("--supplement", type=Path, help="AJHG supplementary data ZIP")
    ap.add_argument("--verification", type=Path, help="Optional restricted historical verification or private supplement ZIP")
    ap.add_argument("--out", type=Path, required=True, help="Private parent for the timestamped report, outside the repository")
    ap.add_argument("--bootstrap", action="store_true", help="Also recompute bootstrap intervals")
    ap.add_argument("--refit", action="store_true", help="Fit first-report temporal and static models")
    ap.add_argument("--extended", action="store_true", help="Include all refits, prospective scores and permutations")
    options = ap.parse_args()
    if options.out.resolve().is_relative_to(Path(__file__).resolve().parent):
        ap.error("Keep reports outside the repository")
    for f in (options.study, options.supplement, options.verification):
        if f is not None and not f.is_file():
            ap.error(f"Input file not found: {f}")
    FULL_CI = options.bootstrap
    REFIT = options.refit or options.extended
    PERMUTATIONS = EXTRA_REFITS = options.extended
    if REFIT:
        numeric_check()
    audit()
    sys.exit(int(any(row["Status"] in {"ERROR", "FAIL"} for row in records)))
