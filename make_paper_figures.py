from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'outputs' / 'aws_final'
OUT = ROOT / 'outputs' / 'paper_figures'
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style='whitegrid', context='paper')

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f'{name}.png', dpi=220, bbox_inches='tight')
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)


    

metrics = pd.read_csv(DATA / 'loso_results_complete.csv')
summary = pd.read_csv(DATA / 'final_model_summary_CI95.csv')
frames = []
for f in sorted(DATA.glob('loso_*_predictions.csv')):
    m = re.match(r'loso_(P\d+)_(.+)_seed(\d+)_predictions\.csv', f.name)
    if m:
        try:
            d = pd.read_csv(f, nrows=1500)
        except PermissionError:
            continue
        d['subject'], d['model'], d['seed'] = m.group(1), m.group(2), int(m.group(3))
        d['error'] = d.hr_pred - d.hr_true
        d['abs_error'] = d.error.abs()
        frames.append(d)
pred = pd.concat(frames, ignore_index=True)
prop = pred[pred.model == 'sitemamba_mamba3'].copy()

# 1-3 aggregate performance
s = summary.sort_values('participant_mean_MAE')
fig, ax = plt.subplots(figsize=(7,4.5)); ax.errorbar(s.participant_mean_MAE, s.model, xerr=[s.participant_mean_MAE-s.CI95_low, s.CI95_high-s.participant_mean_MAE], fmt='o', capsize=4); ax.set(xlabel='Participant-level MAE (BPM)', title='LOSO performance with 95% bootstrap CI'); save(fig,'fig01_mae_ci')
q = metrics.groupby('model').RMSE.agg(['mean','std']).sort_values('mean')
fig, ax = plt.subplots(figsize=(7,4.5)); ax.barh(q.index,q['mean'],xerr=q['std'],color='#3977b7'); ax.set(xlabel='RMSE (BPM)',title='LOSO RMSE across participants'); save(fig,'fig02_rmse')
q = metrics.groupby('model').Pearson_r.agg(['mean','std']).sort_values('mean')
fig, ax = plt.subplots(figsize=(7,4.5)); ax.barh(q.index,q['mean'],xerr=q['std'],color='#4c9f70'); ax.set(xlabel='Pearson correlation',xlim=(0,1.05)); save(fig,'fig03_pearson')

# 4-6 fold, participant and error views
piv = metrics.pivot_table(index='model',columns='fold',values='MAE')
fig, ax = plt.subplots(figsize=(10,4.8)); sns.heatmap(piv,annot=True,fmt='.2f',cmap='viridis_r',ax=ax); ax.set(title='Fold-wise participant MAE'); save(fig,'fig04_fold_heatmap')
pm = metrics.pivot_table(index='test_subject',columns='model',values='MAE')
fig, ax = plt.subplots(figsize=(11,4.5)); pm.plot(marker='o',ax=ax); ax.set(ylabel='MAE (BPM)',title='Participant-level MAE profiles'); ax.legend(ncol=3,fontsize=8); save(fig,'fig05_participant_profiles')
fig, ax = plt.subplots(figsize=(7,4.5))
for name, group in pred.groupby('model'):
    x=np.sort(group.abs_error); ax.plot(x,np.arange(1,len(x)+1)/len(x),label=name)
ax.set(xlabel='Absolute error (BPM)',ylabel='Cumulative fraction',title='Absolute-error CDF'); ax.legend(fontsize=8); save(fig,'fig06_error_cdf')

# 7-10 predictions and uncertainty
g = prop.sample(min(len(prop),10000),random_state=2026); lo=min(g.hr_true.min(),g.hr_pred.min()); hi=max(g.hr_true.max(),g.hr_pred.max())
fig, ax = plt.subplots(figsize=(5.5,5)); ax.scatter(g.hr_true,g.hr_pred,s=4,alpha=.18); ax.plot([lo,hi],[lo,hi],'k--'); ax.set(xlabel='True HR (BPM)',ylabel='Predicted HR (BPM)',title='SiteMamba predictions'); save(fig,'fig07_true_pred')
mu=(g.hr_true+g.hr_pred)/2; diff=g.hr_pred-g.hr_true; bias=diff.mean(); sd=diff.std()
fig, ax = plt.subplots(figsize=(6,4.5)); ax.scatter(mu,diff,s=4,alpha=.2); ax.axhline(bias,color='C1'); ax.axhline(bias+1.96*sd,color='k',ls='--'); ax.axhline(bias-1.96*sd,color='k',ls='--'); ax.set(xlabel='Mean HR (BPM)',ylabel='Prediction - truth (BPM)',title='Bland-Altman analysis'); save(fig,'fig08_bland_altman')
fig, ax = plt.subplots(figsize=(7,4)); sns.histplot(prop.error,bins=60,kde=True,ax=ax,color='#3977b7'); ax.axvline(0,color='k',ls='--'); ax.set(xlabel='Residual (BPM)',title='SiteMamba residual distribution'); save(fig,'fig09_residuals')
u=prop.assign(bin=pd.qcut(prop.uncertainty,10,duplicates='drop')).groupby('bin',observed=True).agg(mean_unc=('uncertainty','mean'),mae=('abs_error','mean'))
fig, ax = plt.subplots(figsize=(6,4.5)); ax.plot(u.mean_unc,u.mae,'o-'); ax.set(xlabel='Predicted uncertainty',ylabel='Observed MAE (BPM)',title='Uncertainty calibration'); save(fig,'fig10_uncertainty_calibration')

# 11-18 coverage, gating, motion, stability and ablation
thr=[1,2,3,5,10]; cov=[(prop.abs_error<=t).mean() for t in thr]
fig, ax = plt.subplots(figsize=(6,4)); ax.bar([str(t) for t in thr],cov,color='#4c9f70'); ax.set(xlabel='Absolute-error threshold (BPM)',ylabel='Coverage',ylim=(0,1)); save(fig,'fig11_error_coverage')
wc=[c for c in prop if c.startswith('weight_')]; mc=[c for c in prop if c.startswith('motion_') and c!='motion_mean']; means=prop[wc].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(6,4)); ax.bar([c.replace('weight_','') for c in means.index],means.values,color='#e08e0b'); ax.set(ylabel='Mean gate weight',title='Dynamic site contribution'); save(fig,'fig12_site_weights')
fig, ax = plt.subplots(figsize=(8,4)); sns.violinplot(data=prop[wc].rename(columns=lambda x:x.replace('weight_','')),cut=0,inner='quartile',ax=ax); ax.set(ylabel='Gate weight',title='Dynamic site-weight distributions'); save(fig,'fig13_weight_distributions')
parts=[]
for site in [c.replace('motion_','') for c in mc]: parts.append(pd.DataFrame({'motion':prop[f'motion_{site}'],'weight':prop[f'weight_{site}'],'site':site}))
long=pd.concat(parts,ignore_index=True).sample(min(sum(len(x) for x in parts),10000),random_state=1)
fig, ax = plt.subplots(figsize=(6,4.5)); sns.scatterplot(data=long,x='motion',y='weight',hue='site',s=8,alpha=.25,ax=ax); ax.set(title='Motion-aware gating'); save(fig,'fig14_motion_gate')
fig, ax = plt.subplots(figsize=(5.5,4.5)); sns.heatmap(prop[wc+mc].corr().loc[wc,mc],annot=True,fmt='.2f',cmap='coolwarm',center=0,ax=ax); ax.set(title='Gate-motion correlation'); save(fig,'fig15_gate_motion_corr')
prop['motion_bin']=pd.qcut(prop.motion_mean,5,labels=['Q1','Q2','Q3','Q4','Q5'],duplicates='drop'); mb=prop.groupby('motion_bin',observed=True).abs_error.mean()
fig, ax = plt.subplots(figsize=(6,4)); ax.plot(mb.index.astype(str),mb.values,'o-',color='#b23a48'); ax.set(xlabel='Motion quintile',ylabel='MAE (BPM)',title='Performance across motion levels'); save(fig,'fig16_motion_bins')
fig, ax = plt.subplots(figsize=(8,4.5)); sns.boxplot(data=metrics,x='model',y='MAE',ax=ax); ax.tick_params(axis='x',rotation=25); ax.set(title='Fold-level stability'); save(fig,'fig17_fold_stability')
ab=DATA/'ablation_results.csv'; fig, ax = plt.subplots(figsize=(7,4))
if ab.exists():
    a=pd.read_csv(ab); sns.barplot(data=a,x='MAE',y='model',color='#3977b7',ax=ax); ax.set(title='Matched ablation study',xlabel='MAE (BPM)')
else:
    ax.text(.5,.5,'Ablation output unavailable',ha='center',va='center'); ax.axis('off')
save(fig,'fig18_ablation')

# 19-20: transparent gate-level surrogate SHAP/LIME explanations.
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import shap
from lime.lime_tabular import LimeTabularExplainer
features=wc+mc+['motion_mean']; X=prop[features].replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(); y=prop.hr_pred.to_numpy()
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=2026)
rf=RandomForestRegressor(n_estimators=50,min_samples_leaf=5,random_state=2026,n_jobs=-1).fit(Xtr,ytr)
Xte, yte = Xte[:500], yte[:500]
sv=shap.TreeExplainer(rf).shap_values(Xte); imp=np.abs(sv).mean(axis=0); order=np.argsort(imp)
fig, ax = plt.subplots(figsize=(7,4.5)); ax.barh(np.array(features)[order],imp[order],color='#6a4c93'); ax.set(xlabel='Mean |SHAP value| (BPM)',title='SHAP: gate-level surrogate explanation'); save(fig,'fig19_shap_gate_surrogate')
pd.DataFrame({'feature':features,'mean_abs_shap':imp}).sort_values('mean_abs_shap',ascending=False).to_csv(OUT/'shap_gate_surrogate.csv',index=False)
lime=LimeTabularExplainer(Xtr,feature_names=features,mode='regression',random_state=2026)
exp=lime.explain_instance(Xte[0],rf.predict,num_features=min(10,len(features))); vals=pd.DataFrame(exp.as_list(),columns=['feature','weight']).sort_values('weight')
fig, ax = plt.subplots(figsize=(8,4.5)); ax.barh(vals.feature,vals.weight,color=np.where(vals.weight>=0,'#4c9f70','#b23a48')); ax.axvline(0,color='k',lw=.8); ax.set(xlabel='LIME local contribution (BPM)',title='LIME: gate-level surrogate explanation'); save(fig,'fig20_lime_gate_surrogate'); vals.to_csv(OUT/'lime_gate_surrogate.csv',index=False)
print('Generated 20 figures in',OUT)
