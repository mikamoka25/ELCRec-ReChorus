"""Rebuild figures from ELCRec_phase1_review.zip. Usage: python build_figures.py INPUT.zip OUTPUT_DIR"""
import sys, re, json, csv, io, hashlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

src=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
figdir=out/"figures"; figdir.mkdir(exist_ok=True)
tabdir=out/"tables"; tabdir.mkdir(exist_ok=True)
z=zipfile.ZipFile(src)
assert z.testzip() is None
def frame(n): return pd.read_csv(io.BytesIO(z.read(n)))
def read(n):
    raw=z.read(n)
    return raw.decode('utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig')
def csvout(df,name): df.to_csv(tabdir/name,index=False,encoding='utf-8-sig',float_format='%.10g')
man=frame('manifests/experiment_manifest.csv').set_index('path')
included=[n for n in z.namelist() if n.startswith('results/')]
for n in included:
    assert hashlib.sha256(z.read(n)).hexdigest()==man.loc[n[8:],'sha256'],n
t=frame('summary/training_runs.csv').set_index('run')
e=frame('summary/epoch_metrics.csv')
a=frame('summary/intent_metrics.csv')
r=frame('summary/representation_metrics.csv')
metrics=['HR@5','HR@20','NDCG@5','NDCG@20']
def parse_metrics(s):return {k:float(v) for k,v in re.findall(r'((?:HR|NDCG)@\d+):\s*([0-9.]+)',s)}
for run,row in t.iterrows():
    log=read(row.source)
    for sp in ['Dev','Test']:
        mm=re.findall(rf'{sp}\s+After Training:\s*\(([^)]+)\)',log)
        assert mm,(run,sp)
        for k,v in parse_metrics(mm[-1]).items():
            assert row[f'{sp.lower()}_{k}']==v,(run,k)
    logs=list(re.finditer(r'Epoch\s+(\d+)\s+loss=\s*(-?[\d.]+(?:[eE][-+]?\d+)?)\s+\[([\d.]+)\s*s\]\s+dev=\(([^)]+)\)',log))
    ee=e[e.run==run].sort_values('epoch')
    assert len(logs)==len(ee)==row.epochs_logged
    assert int(re.search(r'Best Iter\(dev\)=\s*(\d+)',log)[1])==row.best_epoch
    for m,(_,rr) in zip(logs,ee.iterrows()):
        assert (int(m[1]),float(m[2]),float(m[3]))==(rr.epoch,rr.loss,rr.training_seconds)
        for k,v in parse_metrics(m[4]).items(): assert rr['dev_'+k]==v
    assert np.isclose(ee['dev_NDCG@20'].max(),row['dev_NDCG@20']),run

# Use exact JSON files for diagnosis. Select by explicit source/run, never average repeats.
def diag(run,variant,view='original'):
    f='results/'+run+'/intent_analysis.json'
    arr=json.loads(read(f)); obj=next(o for o in arr if o.get('variant')==variant)
    hard=obj['actual_'+view+'_assignment']; soft=obj['soft_assignment_diagnostics'][view+'_behavior']
    row={'source':f,'dataset':obj['dataset'],'checkpoint':obj['checkpoint'],'variant':variant,'view':view,'n_clusters':obj['n_clusters'],'samples':hard['samples'],'assignment_metric':obj['actual_assignment_metric']}
    row.update(hard); row.update(soft)
    row['mean_behavior_pairwise_cosine']=obj['assignment_diagnostics'][view+'_behavior']['mean_behavior_pairwise_cosine']
    # Match the CSV extraction by checkpoint and diagnostic source root.
    c=a[(a.checkpoint==obj['checkpoint'])&(a['view']==view)&(a.analysis_run==run.split('/')[0])&(a.variant==variant)]
    assert len(c)>=1,(run,variant,view)
    for k in ['active_clusters','effective_clusters','largest_cluster_share','normalized_mutual_information','conditional_entropy','marginal_entropy','mean_behavior_pairwise_cosine']:
        assert any(np.isclose(c[k].dropna(),row[k])),(run,k)
    return row

formal_G='formal_grocery_baselines_20261218_231307/'
formal_M='formal_ml1m_20261219_001109/'
formal={'Grocery':{'GRU4Rec':formal_G+'GRU4Rec','SASRec':formal_G+'SASRec','ELCRec':'formal_grocery_elcrec_20261218_230000'},'MovieLens 1M':{m:formal_M+('ELCRecFull' if m=='ELCRec' else m) for m in ['GRU4Rec','SASRec','ELCRec']}}
variants={'Mean':'grocery_mean_pooling10_20261218_222917','Cosine':'exploratory_cosine_grocery10_20261219_114031','Balanced':'exploratory_balanced_grocery10_20261219_144944','Info':'exploratory_info_grocery10_20261219_151311'}
pair={'Grocery':{1:{'Cosine':variants['Cosine'],'Info':variants['Info']},2:{m:'grocery_info_seed2_20261219_152619/ELCRec'+m for m in ['Cosine','Info']},3:{m:'grocery_info_seed3_20261219_153928/ELCRec'+m for m in ['Cosine','Info']}},'MovieLens 1M':{1:{m:'ml1m_info_seed1_20261219_155532/ELCRec'+m for m in ['Cosine','Info']}}}
rows=[]
for ds,models in formal.items():
    for m,p in models.items(): rows.append(dict(dataset=ds,model=m,run=p,**t.loc[p].to_dict()))
fd=pd.DataFrame(rows); csvout(fd,'formal_reproduction.csv')
rows=[]
for ds,seeds in pair.items():
    for seed,models in seeds.items():
        for m,p in models.items(): rows.append(dict(dataset=ds,seed=seed,model=m,run=p,**t.loc[p].to_dict()))
pd_pair=pd.DataFrame(rows); csvout(pd_pair,'paired_performance.csv')
stats=pd_pair.groupby(['dataset','model'])[['dev_'+m for m in metrics]].agg(['mean','std','count'])
stats.columns=['_'.join(c) for c in stats.columns]; csvout(stats.reset_index(),'paired_performance_statistics.csv')
diags=[]
for ds,seeds in pair.items():
    for seed,models in seeds.items():
        if ds=='MovieLens 1M': ar='ml1m_information_analysis_20261219_174559'
        elif seed==1: ar='information_comparison10_20261219_152244'
        else: ar=f'multiseed_intent_analysis_20261219_155134/seed{seed}'
        for m in models:
            for v in ['original','augmented']:
                diags.append(dict(dataset_label=ds,seed=seed,model=m,**diag(ar,m.lower()+'_mean',v)))
dd=pd.DataFrame(diags);csvout(dd,'paired_intent_diagnostics.csv')
vrows=[]
for m,run in variants.items():
    ar='balance_comparison10_20261219_145747' if m=='Balanced' else 'information_comparison10_20261219_152244'
    for v in ['original','augmented']:
        vrows.append(dict(model=m,**diag(ar,('raw' if m=='Mean' else m.lower())+'_mean',v)))
vd=pd.DataFrame(vrows);csvout(vd,'grocery_variant_diagnostics.csv')
csvout(pd.DataFrame([dict(model=m,run=p,**t.loc[p].to_dict()) for m,p in variants.items()]),'grocery_variant_performance.csv')
icl={'ICL 0':'grocery_icl_weight_20261218_214728/icl_0.0','ICL 0.01':'grocery_icl_weight_20261218_214728/icl_0.01','ICL 0.1':'grocery_convergence10_20261218_213404/ELCRecFull'}
csvout(pd.DataFrame([dict(setting=m,run=p,**t.loc[p].to_dict()) for m,p in {**icl,'Mean, ICL 0.1':variants['Mean']}.items()]),'pooling_and_icl.csv')
csvout(r,'representation_metrics.csv')
for name in ['training_runs','epoch_metrics','intent_metrics']:
    csvout(frame('summary/'+name+'.csv'),name+'.csv')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#243444','axes.edgecolor':'#98a5ae','xtick.color':'#243444','ytick.color':'#243444','figure.dpi':130,'savefig.dpi':300,'pdf.fonttype':42,'axes.grid':True,'axes.grid.axis':'y','grid.alpha':.2,'legend.frameon':False})
colors={'GRU4Rec':'#64748b','SASRec':'#4e79a7','ELCRec':'#d07a31','Mean':'#64748b','Concat':'#d07a31','Cosine':'#4e79a7','Balanced':'#d07a31','Info':'#16836b'}
def save(fig,name,subtitle=None):
    if subtitle: fig.text(.5,.012,subtitle,ha='center',fontsize=9,color='#475569')
    fig.tight_layout(rect=(0,.055,1,.94))
    for ext in ['png','pdf']: fig.savefig(figdir/(name+'.'+ext),bbox_inches='tight',facecolor='white')
    plt.close(fig)
def lines(ax,models):
    for i,(m,p) in enumerate(models.items()):
        q=e[e.run==p].sort_values('epoch')
        col=colors.get(m,['#64748b','#4e79a7','#d07a31','#16836b'][i%4])
        ax.plot(q.epoch,q['dev_NDCG@20'],label=m,color=col,lw=2)
        best=q[q.epoch==t.loc[p,'best_epoch']]
        ax.scatter(best.epoch,best['dev_NDCG@20'],color=col,s=32,zorder=3)
    ax.set(xlabel='Epoch',ylabel='Validation NDCG@20')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.legend(loc='lower right',fontsize=9)
def bars(ax,labels,series,ylim=None,fmt=None):
    x=np.arange(len(labels)); w=.78/len(series)
    for i,(m,vals) in enumerate(series.items()):
        b=ax.bar(x+(i-(len(series)-1)/2)*w,vals,w*.92,label=m,color=colors.get(m))
        if fmt: ax.bar_label(b,labels=[fmt(v) for v in vals],fontsize=8,padding=2)
    ax.set_xticks(x,labels)
    if ylim:ax.set_ylim(*ylim)
    ax.legend(fontsize=9,loc='upper left')
fig,axs=plt.subplots(1,2,figsize=(12.5,4.9),sharey=True)
fig.suptitle('Formal reproduction: held-out test ranking metrics',fontsize=15,fontweight='bold')
for ax,(ds,models) in zip(axs,formal.items()):
    bars(ax,metrics,{m:[t.loc[p,'test_'+k] for k in metrics] for m,p in models.items()},(0,1.08))
    ax.set_title(ds);ax.set_ylabel('Score')
save(fig,'01_formal_test','Seed 1; budget 30 epochs, best checkpoint selected by validation NDCG@20. Not the paper’s original benchmark.')
fig,axs=plt.subplots(1,2,figsize=(12,4.8))
fig.suptitle('Formal reproduction: optimization trajectories',fontsize=15,fontweight='bold')
for ax,(ds,models) in zip(axs,formal.items()):lines(ax,models);ax.set_title(ds)
save(fig,'02_formal_convergence','Dots identify the selected validation checkpoints; training ended by early stopping or epoch cap.')
fig,axs=plt.subplots(1,2,figsize=(12,4.8))
fig.suptitle('Exploratory tuning: ICL weight and pooling',fontsize=15,fontweight='bold')
lines(axs[0],icl);axs[0].set_title('Concatenation pooling; vary ICL weight')
lines(axs[1],{'Concat':icl['ICL 0.1'],'Mean':variants['Mean']});axs[1].set_title('ICL weight 0.1; vary pooling')
save(fig,'03_icl_pooling','Grocery validation, seed 1, 10 epochs. Pooling changes representation and parameter count.')
# Evidence of original collapse, formal checkpoint raw assignment.
base=json.loads(read('results/intent_analysis_20261219_113149/intent_analysis.json'))
fig,axs=plt.subplots(1,2,figsize=(10,4.6))
fig.suptitle('Observed intent collapse in the formal ELCRec adaptation',fontsize=14,fontweight='bold')
labels=['Grocery','MovieLens 1M']
vals=[next(o for o in base if o['dataset']==ds) for ds in ['Grocery_and_Gourmet_Food','MovieLens_1M']]
for ax,field,title,lim,form in [(axs[0],'active_clusters','Active centers (out of 256)',(0,270),lambda v:f'{v:.0f}'),(axs[1],'largest_cluster_share','Largest-cluster share',(0,1.15),lambda v:f'{v:.0%}')]:
    b=ax.bar(labels,[o[field] for o in vals],color=['#4e79a7','#d07a31'],width=.55); ax.bar_label(b,labels=[form(o[field]) for o in vals],padding=3);ax.set_title(title);ax.set_ylim(*lim)
axs[1].yaxis.set_major_formatter(PercentFormatter(1))
save(fig,'04_formal_intent_collapse','Validation original behavior; raw Euclidean nearest center; 14,681 and 2,562 samples, respectively.')
fig,axs=plt.subplots(1,3,figsize=(13,4.8))
fig.suptitle('Behavior representation diagnostics: SASRec vs ELCRec',fontsize=15,fontweight='bold')
for ax,k,ttl,lim in zip(axs,['mean_pairwise_cosine','centered_variance_ratio','effective_dimension'],['Mean pairwise cosine','Centered variance ratio','Centered effective dimension'],[(0,1.15),(0,1.15),(0,45)]):
    bars(ax,labels,{m:[r[(r.dataset==ds)&(r.model==m)][k].iloc[0] for ds in ['Grocery_and_Gourmet_Food','MovieLens_1M']] for m in ['SASRec','ELCRec']},lim,lambda x:f'{x:.2f}')
    ax.set_title(ttl)
save(fig,'05_representation','Same mean-pooling diagnostic of formal checkpoints; directional concentration is not the same as centered rank collapse.')
fig,axs=plt.subplots(1,2,figsize=(12,4.8));fig.suptitle('Four exploratory variants: recommendation and intent concentration',fontsize=14,fontweight='bold')
lines(axs[0],variants);axs[0].set_title('Recommendation')
v=vd[vd.view=='original'].set_index('model').loc[list(variants)]
bb=axs[1].bar(v.index,v.largest_cluster_share,color=[colors[m] for m in v.index],width=.58)
axs[1].bar_label(bb,labels=[f'{x:.1%}' for x in v.largest_cluster_share],padding=3);axs[1].set_ylim(0,1.15);axs[1].yaxis.set_major_formatter(PercentFormatter(1));axs[1].set_title('Largest cluster share')
save(fig,'06_variant_comparison','Grocery validation, seed 1, 10 epochs; actual assignment metric used for each variant.')
fig,axs=plt.subplots(2,2,figsize=(11,7.2))
fig.suptitle('Grocery: paired recommendation metrics across three seeds',fontsize=15,fontweight='bold')
pg=pd_pair[pd_pair.dataset=='Grocery']
for ax,k in zip(axs.ravel(),metrics):
    for seed in [1,2,3]:
        v=pg[pg.seed==seed].set_index('model').loc[['Cosine','Info'],'dev_'+k]
        ax.plot([0,1],v,marker='o',label=f'Seed {seed}',alpha=.85,lw=1.7)
    ax.set_xticks([0,1],['Cosine','Info']);ax.set_xlim(-.28,1.28);ax.set_title(k);ax.set_ylabel('Validation score')
axs[0,0].legend(fontsize=9)
save(fig,'07_multiseed_performance','Each line connects the same seed; y-axis zoomed to show paired differences. 3 seeds, 10 epochs each.')
fig,axs=plt.subplots(2,2,figsize=(11,7.3))
fig.suptitle('Grocery: paired intent diagnostics across three seeds',fontsize=15,fontweight='bold')
dg=dd[(dd.dataset_label=='Grocery')&(dd.view=='original')]
for ax,k,title,lim,fmt in zip(axs.ravel(),['largest_cluster_share','effective_clusters','normalized_mutual_information','mean_behavior_pairwise_cosine'],['Largest cluster share','Hard effective clusters','I(X; C) / log K','Mean behavior cosine'],[(0,1.35),(0,3.8),(0,.10),(0,1.28)],[lambda x:f'{x:.1%}',lambda x:f'{x:.2f}',lambda x:f'{x:.3f}',lambda x:f'{x:.2f}']):
    bars(ax,['Seed 1','Seed 2','Seed 3'],{m:dg[dg.model==m].sort_values('seed')[k].to_list() for m in ['Cosine','Info']},lim,None)
    ax.set_title(title)
    if k=='largest_cluster_share':ax.yaxis.set_major_formatter(PercentFormatter(1))
save(fig,'08_multiseed_intent','Validation, original behavior; cosine hard assignment, soft temperature 0.1; lower concentration is not semantic validation.')
fig,axs=plt.subplots(1,2,figsize=(12,4.8))
fig.suptitle('Cross-dataset validation: Info versus Cosine',fontsize=15,fontweight='bold')
rel={}
for ds in pair:
    q=pd_pair[pd_pair.dataset==ds].groupby('model')[['dev_'+k for k in metrics]].mean()
    rel[ds]=(q.loc['Info']/q.loc['Cosine']-1).values*100
bars(axs[0],metrics,{'Grocery':rel['Grocery'],'MovieLens 1M':rel['MovieLens 1M']},(0,5.7),lambda x:f'{x:.2f}%');axs[0].set_title('Relative recommendation improvement');axs[0].set_ylabel('Relative improvement (%)')
q=dd[dd.view=='original'].groupby(['dataset_label','model']).normalized_mutual_information.mean()
bars(axs[1],labels,{m:[q.loc[(ds,m)] for ds in labels] for m in ['Cosine','Info']},(0,.085),lambda x:f'{x:.3f}');axs[1].set_title('Normalized mutual information')
save(fig,'09_cross_dataset','Grocery: 3-seed mean; MovieLens 1M: seed 1 only. Validation metrics; no claim of statistical significance.')
# Mechanism graph, separate from all data charts.
fig,ax=plt.subplots(figsize=(11,3.7));ax.axis('off');fig.suptitle('Conceptual adaptation: learned intents and information regularization',fontsize=14,fontweight='bold')
style=dict(boxstyle='round,pad=.5',facecolor='#eef4f7',edgecolor='#64748b')
def txt(x,y,s,fc=None):ax.text(x,y,s,ha='center',va='center',fontsize=10,bbox={**style,**({'facecolor':fc} if fc else {})},transform=ax.transAxes)
def arrow(x,y,u,v):ax.annotate('',xy=(u,v),xytext=(x,y),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='#64748b',lw=1.4))
txt(.10,.63,'Original sequence\n+ two views');txt(.30,.63,'Shared SASRec\nencoder');txt(.50,.63,'Mean pooled\nrepresentations');txt(.72,.63,'Cosine to learned\ncenters');txt(.91,.63,'Intent\nassignment')
for x,u in [(.17,.22),(.38,.42),(.58,.63),(.81,.85)]:arrow(x,.63,u,.63)
txt(.30,.19,'Recommendation\nBPR loss');txt(.52,.19,'ELCM (original)\nalignment - separation');txt(.77,.19,'ICL + Info (views)\nlog K - I(X; C)','#e2f4ec')
arrow(.3,.51,.3,.30);arrow(.50,.50,.52,.30);arrow(.72,.50,.77,.30)
save(fig,'10_conceptual_model','Schematic of the ReChorus adaptation, not a literal copy of the paper architecture; Info is an exploratory extension.')
# Directly visualize the soft-vs-hard discrepancy in the regularizer ablation.
fig,axs=plt.subplots(1,3,figsize=(13,4.7))
fig.suptitle('Why marginal balance alone is insufficient',fontsize=15,fontweight='bold')
v=vd[vd.view=='original'].set_index('model').loc[list(variants)]
for ax,k,title,lim,fmt in [(axs[0],'soft_effective_clusters','Soft effective clusters',(0,285),lambda x:f'{x:.0f}'),(axs[1],'conditional_entropy','Conditional entropy',(0,6.1),lambda x:f'{x:.2f}'),(axs[2],'normalized_mutual_information','Normalized mutual information',(0,.08),lambda x:f'{x:.3f}')]:
    b=ax.bar(v.index,v[k],color=[colors[m] for m in v.index],width=.65)
    ax.bar_label(b,labels=[fmt(x) for x in v[k]],padding=3,fontsize=9)
    ax.set_title(title);ax.set_ylim(*lim)
    ax.tick_params(axis='x',labelrotation=15)
save(fig,'11_entropy_diagnostics','Grocery validation, seed 1; common cosine soft distribution at temperature 0.1. Compare with hard assignment in Fig. 06.')
audit={'archive_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'archive_entries':len(z.namelist()),'included_result_files_verified':len(included),'training_runs':len(t),'epoch_rows':len(e),'intent_summary_rows':len(a),'representation_rows':len(r),'formal_runs':len(fd),'paired_performance_runs':len(pd_pair),'paired_intent_rows':len(dd),'figures':11,'status':'PASS','scope':'Included review records only; weights, source snapshot and raw dataset bytes not present in review bundle.'}
(out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print(json.dumps(audit,indent=2))
