"""11_static_features.py - gene features that do not depend on the knowledge cutoff.

Constraint (gnomAD v2.1.1, released 2019/2020), expression (GTEx v8 median TPM; Human Protein Atlas
tissue/cell-type specificity, subcellular location, safe protein classes only), protein structure
(UniProt), mitochondrial localisation (MitoCarta3.0), CRISPR core-essential / non-essential lists,
gene structure (Ensembl), orthologs (Alliance), paralog counts (Ensembl).
Disease-derived annotations (HPA 'Disease involvement', 'Disease related genes', drug-target classes,
UniProt disease keywords, Collins pHaplo/pTriplo which were trained on known disease genes) are NOT used.
Output: feat/static.tsv
"""
import os, sys, re, zipfile, gzip
import numpy as np
import pandas as pd

DATA, WORK = sys.argv[1], sys.argv[2]
F = os.path.join(WORK, 'feat')
genes = pd.read_csv(os.path.join(F, 'genes.tsv'), sep='\t', dtype=str)
genes['geneid'] = genes.geneid.astype(int)
ens2g = dict(zip(genes.ensembl, genes.geneid))
sym2g = dict(zip(genes.symbol, genes.geneid))
X = pd.DataFrame({'geneid': genes.geneid})
X['chrX'] = (genes.chrom == 'X').astype(int).values
X['chrY'] = (genes.chrom == 'Y').astype(int).values

# ---------------- gnomAD v2.1.1 ----------------
gn = pd.read_csv(os.path.join(DATA, 'gnomad.v2.1.1.lof_metrics.by_gene.txt.bgz'), sep='\t', compression='gzip')
gn['geneid'] = gn.gene_id.map(ens2g)
gn.loc[gn.geneid.isna(), 'geneid'] = gn.loc[gn.geneid.isna(), 'gene'].map(sym2g)
gn = gn.dropna(subset=['geneid'])
gn['geneid'] = gn.geneid.astype(int)
cols = ['pLI', 'pRec', 'pNull', 'oe_lof', 'oe_lof_upper', 'oe_mis', 'oe_mis_upper', 'mis_z', 'syn_z', 'lof_z',
        'exp_lof', 'exp_mis', 'exp_syn', 'obs_lof', 'cds_length', 'num_coding_exons', 'gene_length', 'obs_hom_lof',
        'classic_caf', 'oe_syn']
gn = gn.sort_values('exp_syn', ascending=False).drop_duplicates('geneid')[['geneid'] + cols]
gn = gn.rename(columns={c: 'gnomad_' + c for c in cols})
gn['gnomad_log_exp_lof'] = np.log1p(gn.gnomad_exp_lof)
gn['gnomad_log_exp_mis'] = np.log1p(gn.gnomad_exp_mis)
gn['gnomad_log_cds'] = np.log1p(gn.gnomad_cds_length)
gn['gnomad_log_hom_lof'] = np.log1p(gn.gnomad_obs_hom_lof)
gn['gnomad_log_caf'] = np.log10(gn.gnomad_classic_caf.clip(lower=1e-6))
X = X.merge(gn, on='geneid', how='left')
print('gnomAD coverage:', X.gnomad_pLI.notna().mean().round(3))

# ---------------- GTEx v8 ----------------
gt = pd.read_csv(os.path.join(DATA, 'GTEx_v8_gene_median_tpm.gct.gz'), sep='\t', skiprows=2)
gt['ens'] = gt.Name.str.replace(r'\.\d+$', '', regex=True)
gt['geneid'] = gt.ens.map(ens2g)
gt = gt.dropna(subset=['geneid'])
gt['geneid'] = gt.geneid.astype(int)
tis = [c for c in gt.columns if c not in ('Name', 'Description', 'ens', 'geneid')]
L = np.log2(gt[tis].astype(float) + 1)
L['geneid'] = gt.geneid.values
L = L.groupby('geneid').max()
groups = {
    'brain': [c for c in tis if c.startswith('Brain')], 'cerebellum': ['Brain - Cerebellum', 'Brain - Cerebellar Hemisphere'],
    'heart': [c for c in tis if c.startswith('Heart')], 'muscle': ['Muscle - Skeletal'], 'testis': ['Testis'],
    'liver': ['Liver'], 'kidney': ['Kidney - Cortex', 'Kidney - Medulla'], 'skin': [c for c in tis if c.startswith('Skin')],
    'lung': ['Lung'], 'blood': ['Whole Blood'], 'nerve': ['Nerve - Tibial'], 'pituitary': ['Pituitary'],
    'adrenal': ['Adrenal Gland'], 'thyroid': ['Thyroid'], 'pancreas': ['Pancreas'],
    'gi': [c for c in tis if c.startswith(('Colon', 'Esophagus', 'Stomach', 'Small Intestine'))],
    'female_repro': ['Ovary', 'Uterus', 'Vagina', 'Cervix - Ectocervix', 'Cervix - Endocervix', 'Fallopian Tube'],
    'fibroblast': ['Cells - Cultured fibroblasts'], 'lymphocyte': ['Cells - EBV-transformed lymphocytes'],
    'artery': [c for c in tis if c.startswith('Artery')], 'adipose': [c for c in tis if c.startswith('Adipose')],
    'spleen': ['Spleen'], 'prostate': ['Prostate'],
}
E = pd.DataFrame(index=L.index)
for k, v in groups.items():
    v = [c for c in v if c in L.columns]
    E['gtex_' + k] = L[v].mean(axis=1)
E['gtex_max'] = L.max(axis=1)
E['gtex_mean'] = L.mean(axis=1)
mx = L.max(axis=1).replace(0, np.nan)
E['gtex_tau'] = ((1 - L.div(mx, axis=0)).sum(axis=1) / (L.shape[1] - 1)).fillna(1.0)
E['gtex_brain_rel'] = E.gtex_brain - E.gtex_mean
E['gtex_testis_rel'] = E.gtex_testis - E.gtex_mean
E['gtex_n_tissues_tpm1'] = (L > 1).sum(axis=1)
X = X.merge(E.reset_index(), on='geneid', how='left')
print('GTEx coverage:', X.gtex_max.notna().mean().round(3))

# ---------------- Human Protein Atlas ----------------
z = zipfile.ZipFile(os.path.join(DATA, 'proteinatlas.tsv.zip'))
hp = pd.read_csv(z.open('proteinatlas.tsv'), sep='\t', dtype=str)
hp['geneid'] = hp.Ensembl.map(ens2g)
hp = hp.dropna(subset=['geneid']).drop_duplicates('geneid')
hp['geneid'] = hp.geneid.astype(int)
H = pd.DataFrame({'geneid': hp.geneid.values})
safe_classes = ['Enzymes', 'Transporters', 'Transcription factors', 'G-protein coupled receptors',
                'Voltage-gated ion channels', 'Nuclear receptors', 'Ribosomal proteins', 'Metabolic proteins',
                'Plasma proteins', 'Predicted membrane proteins', 'Predicted secreted proteins',
                'Predicted intracellular proteins', 'Housekeeping proteins', 'Essential proteins',
                'Citric acid cycle related proteins', 'RNA polymerase related proteins', 'RAS pathway related proteins']
pc = hp['Protein class'].fillna('')
for c in safe_classes:
    H['hpa_class_' + re.sub(r'\W+', '_', c.lower())] = pc.apply(lambda s, c=c: int(c in s.split(', '))).values
loc = (hp['Subcellular main location'].fillna('') + ', ' + hp['Subcellular additional location'].fillna(''))
locmap = {'nucleus': ['Nucleoplasm', 'Nuclear speckles', 'Nuclear bodies', 'Nuclear membrane', 'Nucleoli',
                      'Nucleoli fibrillar center', 'Nucleoli rim', 'Mitotic chromosome'],
          'cytosol': ['Cytosol'], 'plasma_membrane': ['Plasma membrane', 'Cell Junctions', 'Focal adhesion sites'],
          'mitochondria': ['Mitochondria'], 'golgi': ['Golgi apparatus'], 'er': ['Endoplasmic reticulum'],
          'vesicles': ['Vesicles', 'Endosomes', 'Lysosomes', 'Peroxisomes', 'Lipid droplets'],
          'cilia_centrosome': ['Centrosome', 'Basal body', 'Primary cilium', 'Primary cilium transition zone',
                               'Centriolar satellite', 'Primary cilium tip', 'Cilium'],
          'sperm_parts': ['Mid piece', 'Principal piece', 'End piece', 'Connecting piece', 'Acrosome',
                          'Flagellar centriole', 'Equatorial segment', 'Annulus'],
          'cytoskeleton': ['Microtubules', 'Actin filaments', 'Intermediate filaments', 'Mitotic spindle']}
for k, v in locmap.items():
    H['hpa_loc_' + k] = loc.apply(lambda s, v=v: int(any(x.strip() in v for x in s.split(',')))).values
ts = hp['RNA tissue specificity'].fillna('')
H['hpa_tissue_enriched'] = ts.isin(['Tissue enriched', 'Group enriched']).astype(int).values
H['hpa_tissue_low_spec'] = (ts == 'Low tissue specificity').astype(int).values
H['hpa_not_detected'] = (ts == 'Not detected').astype(int).values
tsn = hp['RNA tissue specific nTPM'].fillna('')
for t in ['brain', 'testis', 'retina', 'skeletal muscle', 'heart muscle', 'liver', 'kidney', 'skin 1',
          'bone marrow', 'lymphoid tissue', 'choroid plexus', 'pituitary gland', 'intestine', 'placenta']:
    H['hpa_spec_' + re.sub(r'\W+', '_', t)] = tsn.apply(lambda s, t=t: int(any(x.split(':')[0].strip() == t for x in s.split(';')))).values
sc = hp['RNA single cell type specific nCPM'].fillna('')
cellgroups = {'ciliated': lambda n: 'ciliated' in n.lower() or 'deuterosomal' in n.lower(),
              'germ_male': lambda n: any(k in n for k in ['spermatid', 'spermatocyte', 'spermatogonia', 'Sertoli', 'Leydig']),
              'oocyte': lambda n: n in ('Oocytes', 'Granulosa cells'),
              'photoreceptor': lambda n: 'photoreceptor' in n or n.startswith('Retinal') or n == 'Müller glia',
              'neuron': lambda n: 'neurons' in n,
              'glia': lambda n: n in ('Oligodendrocytes', 'Oligodendrocyte progenitor cells', 'Astrocytes', 'Bergmann glia',
                                      'Microglia', 'Ependymal cells', 'Schwann cells'),
              'muscle_cell': lambda n: n in ('Cardiomyocytes', 'Myonuclei', 'Myosatellite cells', 'Smooth muscle cells',
                                             'Vascular smooth muscle cells', 'Thymic myoid cells'),
              'kidney_cell': lambda n: n in ('Proximal tubule cells', 'Podocytes', 'Loop of Henle epithelial cells',
                                             'Distal convoluted tubule cells') or n.startswith('Renal'),
              'hepatocyte': lambda n: n in ('Hepatocytes', 'Cholangiocytes'),
              'immune': lambda n: n in ('T-cells', 'B-cells', 'NK-cells', 'Plasma cells', 'monocytes', 'Macrophages',
                                        'Neutrophils', 'cDCs', 'pDCs', 'Thymocytes', 'Innate lymphoid cells', 'Kupffer cells',
                                        'Mast cells', 'Basophils', 'Neutrophil progenitors', 'Monocyte progenitors'),
              'erythroid_platelet': lambda n: n in ('Erythrocytes', 'Erythrocyte progenitors', 'Platelets',
                                                    'Megakaryocytes', 'Megakaryocyte progenitors', 'Megakaryocyte-Erythroid progenitors'),
              'keratinocyte_melanocyte': lambda n: 'keratinocytes' in n or n == 'Melanocytes',
              'endocrine': lambda n: n in ('Pancreatic islet cells', 'Somatotrophs', 'Corticotrophs', 'Lactotrophs',
                                           'Gonadotrophs', 'Thyrotrophs', 'Adrenal cortex cells', 'Adrenal medulla cells',
                                           'Enteroendocrine cells')}
for k, f in cellgroups.items():
    H['hpa_cell_' + k] = sc.apply(lambda s, f=f: int(any(f(x.split(':')[0].strip()) for x in s.split(';') if x))).values
H['hpa_cell_enriched'] = hp['RNA single cell type specificity'].fillna('').isin(['Cell type enriched', 'Group enriched']).astype(int).values
H['hpa_secreted'] = hp['Secretome location'].fillna('').ne('').astype(int).values
X = X.merge(H, on='geneid', how='left')
print('HPA coverage:', X.hpa_loc_nucleus.notna().mean().round(3))

# ---------------- UniProt structure ----------------
up = pd.read_csv(os.path.join(DATA, 'uniprot_human_swissprot.tsv.gz'), sep='\t', dtype=str)
up['geneid'] = up.GeneID.fillna('').str.split(';').str[0]
up = up[up.geneid.str.isdigit()].copy()
up['geneid'] = up.geneid.astype(int)
up['len'] = up.Length.astype(int)
cnt = lambda s, k: s.fillna('').str.count(k)
U = pd.DataFrame({'geneid': up.geneid, 'up_length': up.len,
                  'up_n_tm': cnt(up['Transmembrane'], 'TRANSMEM'), 'up_signal': up['Signal peptide'].notna().astype(int),
                  'up_n_domain': cnt(up['Domain [FT]'], 'DOMAIN'), 'up_n_repeat': cnt(up['Repeat'], 'REPEAT'),
                  'up_n_coiled': cnt(up['Coiled coil'], 'COILED'), 'up_n_znf': cnt(up['Zinc finger'], 'ZN_FING')})
U = U.sort_values('up_length', ascending=False).drop_duplicates('geneid')
U['up_log_length'] = np.log10(U.up_length)
X = X.merge(U, on='geneid', how='left')

# ---------------- MitoCarta, essential genes ----------------
mc = pd.read_excel(os.path.join(DATA, 'Human.MitoCarta3.0.xls'), sheet_name='A Human MitoCarta3.0')
X['mitocarta'] = X.geneid.isin(set(pd.to_numeric(mc.HumanGeneID, errors='coerce').dropna().astype(int)) |
                               set(genes.geneid[genes.symbol.isin(set(mc.Symbol.astype(str)))])).astype(int)
ceg = pd.read_csv(os.path.join(DATA, 'CEGv2.txt'), sep='\t')
neg = pd.read_csv(os.path.join(DATA, 'NEGv1.txt'), sep='\t')
X['core_essential'] = X.geneid.isin(set(ceg.ENTREZ_ID.dropna().astype(int))).astype(int)
negid = set(pd.to_numeric(neg.iloc[:, 2], errors='coerce').dropna().astype(int)) if neg.shape[1] >= 3 else set()
negsym = set(neg.iloc[:, 0].astype(str))
X['nonessential'] = (X.geneid.isin(negid) | X.geneid.map(dict(zip(genes.geneid, genes.symbol))).isin(negsym)).astype(int)

# ---------------- Ensembl gene structure ----------------
eg = pd.read_csv(os.path.join(DATA, 'ensembl_genes.tsv'), sep='\t')
eg = eg[eg.iloc[:, 0].astype(str).str.startswith('ENSG')]
eg.columns = ['ens', 'name', 'biotype', 'chr', 'start', 'end', 'gc', 'n_tx']
eg['geneid'] = eg.ens.map(ens2g)
eg = eg.dropna(subset=['geneid'])
eg['geneid'] = eg.geneid.astype(int)
eg['ens_log_gene_len'] = np.log10((eg.end.astype(float) - eg.start.astype(float)).abs() + 1)
eg['ens_gc'] = eg.gc.astype(float)
eg['ens_n_tx'] = np.log1p(eg.n_tx.astype(float))
X = X.merge(eg[['geneid', 'ens_log_gene_len', 'ens_gc', 'ens_n_tx']].drop_duplicates('geneid'), on='geneid', how='left')

# ---------------- Alliance orthologs ----------------
hg2g = dict(zip(genes.hgnc_id, genes.geneid))
oo = pd.read_csv(os.path.join(DATA, 'ORTHOLOGY-ALLIANCE_COMBINED.tsv.gz'), sep='\t', comment='#', dtype=str)
oo = oo[(oo.Gene1SpeciesTaxonID == 'NCBITaxon:9606') & ((oo.IsBestScore == 'Yes') | (oo.AlgorithmsMatch.astype(int) >= 3))]
oo['geneid'] = oo.Gene1ID.map(hg2g)
oo = oo.dropna(subset=['geneid'])
oo['geneid'] = oo.geneid.astype(int)
spmap = {'NCBITaxon:10090': 'mouse', 'NCBITaxon:7955': 'zebrafish', 'NCBITaxon:7227': 'fly',
         'NCBITaxon:6239': 'worm', 'NCBITaxon:559292': 'yeast', 'NCBITaxon:8364': 'frog', 'NCBITaxon:10116': 'rat'}
oo['sp'] = oo.Gene2SpeciesTaxonID.map(spmap)
O = oo.dropna(subset=['sp']).groupby(['geneid', 'sp']).size().unstack(fill_value=0)
O = (O > 0).astype(int)
O.columns = ['orth_' + c for c in O.columns]
O['orth_n_species'] = O.sum(axis=1)
X = X.merge(O.reset_index(), on='geneid', how='left')
for c in O.columns:
    X[c] = X[c].fillna(0)

# ---------------- Ensembl paralogs (counts only; disease status of paralogs is time-dependent) ----------------
pa = pd.read_csv(os.path.join(DATA, 'ensembl_paralogs.tsv'), sep='\t')
pa = pa[pa.iloc[:, 0].astype(str).str.startswith('ENSG')]
pa.columns = ['ens', 'para', 'type', 'pid', 'pid_r1']
pa = pa.dropna(subset=['para'])
pa['geneid'] = pa.ens.map(ens2g)
pa['para_geneid'] = pa.para.map(ens2g)
pa = pa.dropna(subset=['geneid', 'para_geneid'])
pa['geneid'] = pa.geneid.astype(int)
pa['para_geneid'] = pa.para_geneid.astype(int)
pa['ident'] = pa[['pid', 'pid_r1']].astype(float).min(axis=1)
pa[['geneid', 'para_geneid', 'ident']].to_csv(os.path.join(F, 'paralog_pairs.tsv'), sep='\t', index=False)
P = pa.groupby('geneid').agg(para_n=('para_geneid', 'nunique'), para_max_ident=('ident', 'max'))
P['para_n_ident50'] = pa[pa.ident >= 50].groupby('geneid').para_geneid.nunique()
P = P.fillna(0)
P['para_log_n'] = np.log1p(P.para_n)
X = X.merge(P.reset_index(), on='geneid', how='left')
for c in ['para_n', 'para_max_ident', 'para_n_ident50', 'para_log_n']:
    X[c] = X[c].fillna(0)

X.to_csv(os.path.join(F, 'static.tsv'), sep='\t', index=False)
print('static features:', X.shape)
print(X.isna().mean().sort_values(ascending=False).head(8).round(3).to_dict())
