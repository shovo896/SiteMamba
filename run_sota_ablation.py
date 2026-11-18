"""Run the budgeted subject-wise SOTA reimplementations and matched ablations.

All methods use the existing SiteMamba loaders, training-only target statistics,
15 epochs, and fixed seeds 11/22/33. Results are checkpointed separately.
"""
import os, runpy, gc, builtins
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn as nn
import torch.nn.functional as F

os.environ['SITEMAMBA_RUN_MODE'] = 'publication'
builtins.display = lambda *args, **kwargs: None
ns = runpy.run_path(str(Path(__file__).with_name('research.py')))
cfg = ns['cfg']
cfg = ns['replace'](cfg, output_root=cfg.output_root / 'sota_ablation')
cfg.output_root.mkdir(parents=True, exist_ok=True)
ns['cfg'] = cfg
DEVICE = ns['DEVICE']; LocalSignalEncoder = ns['LocalSignalEncoder']; SiteMamba = ns['SiteMamba']
fit_model = ns['fit_model']; evaluate_model = ns['evaluate_model']; regression_metrics = ns['regression_metrics']
make_loaders = ns['make_loaders']; training_hr_statistics = ns['training_hr_statistics']; participants = ns['participants']
seed_everything = ns['seed_everything']; sites = cfg.sites

class OutputHead(nn.Module):
    def __init__(self, d, mean, std):
        super().__init__(); self.hr = nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,1)); self.lv=nn.Sequential(nn.Linear(d,32),nn.SiLU(),nn.Linear(32,1)); self.register_buffer('mean',torch.tensor(float(mean))); self.register_buffer('std',torch.tensor(float(max(std,1.0))))
    def out(self,h,w):
        return {'hr':self.mean+self.std*self.hr(h).squeeze(-1),'logvar':self.lv(h).squeeze(-1).clamp(-6,6),'weights':w}
    def forward(self,h,w):
        return self.out(h,w)

class ETCN(nn.Module):
    def __init__(self, mean, std):
        super().__init__(); d=cfg.d_model; self.enc=LocalSignalEncoder(len(cfg.channels),cfg.d_site); self.site=nn.Parameter(torch.randn(len(sites),cfg.d_site)*.02); self.proj=nn.Linear(len(sites)*cfg.d_site,d); self.blocks=nn.ModuleList([nn.Conv1d(d,d,5,padding=2,dilation=1),nn.Conv1d(d,d,5,padding=4,dilation=2),nn.Conv1d(d,d,5,padding=8,dilation=4)]); self.norm=nn.LayerNorm(d); self.head=OutputHead(d,mean,std)
    def forward(self,x,motion,availability_mask=None):
        b,l,s,c,t=x.shape; z=self.enc(x.reshape(b*l*s,c,t)).reshape(b,l,s,cfg.d_site)+self.site[None,None]
        mask=torch.ones((b,l,s),device=x.device,dtype=torch.bool) if availability_mask is None else availability_mask; w=mask.float()/mask.sum(-1,keepdim=True).clamp_min(1); h=self.proj((z*w.unsqueeze(-1)).reshape(b,l,-1)).transpose(1,2)
        for block in self.blocks: h=F.gelu(block(h)+h)
        return self.head(self.norm(h.transpose(1,2)),w)

class CrossAttentionPPG(nn.Module):
    def __init__(self, mean, std):
        super().__init__(); d=cfg.d_site; self.ppg=LocalSignalEncoder(1,d); self.acc=LocalSignalEncoder(3,d); self.q=nn.Linear(d,cfg.d_model); self.kv=nn.Linear(d,cfg.d_model); self.attn=nn.MultiheadAttention(cfg.d_model,4,batch_first=True); self.norm=nn.LayerNorm(cfg.d_model); self.head=OutputHead(cfg.d_model,mean,std)
    def forward(self,x,motion,availability_mask=None):
        b,l,s,c,t=x.shape; p=self.ppg(x[:,:,:,0:1,:].reshape(b*l*s,1,t)).reshape(b,l,s,-1); a=self.acc(x[:,:,:,1:,:].reshape(b*l*s,3,t)).reshape(b,l,s,-1); mask=torch.ones((b,l,s),device=x.device,dtype=torch.bool) if availability_mask is None else availability_mask; w=mask.float()/mask.sum(-1,keepdim=True).clamp_min(1); q=self.q((p*w.unsqueeze(-1)).sum(2)); kv=self.kv((a*w.unsqueeze(-1)).sum(2)); h,_=self.attn(q,kv,kv); h=self.norm(q+h); return self.head(h,w)

class KIDPPG(nn.Module):
    def __init__(self, mean, std):
        super().__init__(); d=cfg.d_site; self.ppg=LocalSignalEncoder(1,d); self.acc=LocalSignalEncoder(3,d); self.quality=nn.Sequential(nn.Linear(2*d+1,64),nn.SiLU(),nn.Linear(64,1)); self.proj=nn.Linear(len(sites)*d,cfg.d_model); self.temporal=nn.GRU(cfg.d_model,cfg.d_model//2,2,batch_first=True,bidirectional=True); self.norm=nn.LayerNorm(cfg.d_model); self.head=OutputHead(cfg.d_model,mean,std)
    def forward(self,x,motion,availability_mask=None):
        b,l,s,c,t=x.shape; p=self.ppg(x[:,:,:,0:1,:].reshape(b*l*s,1,t)).reshape(b,l,s,-1); a=self.acc(x[:,:,:,1:,:].reshape(b*l*s,3,t)).reshape(b,l,s,-1); m=motion.unsqueeze(-1); logits=self.quality(torch.cat([p,a,m],-1)).squeeze(-1); mask=torch.ones((b,l,s),device=x.device,dtype=torch.bool) if availability_mask is None else availability_mask; logits=logits.masked_fill(~mask,-1e4); w=torch.softmax(logits,-1); z=p+a; h=self.proj((z*w.unsqueeze(-1)).reshape(b,l,-1)); h,_=self.temporal(h); return self.head(self.norm(h),w)

METHODS={'etcn':ETCN,'cross_attention':CrossAttentionPPG,'kid_ppg':KIDPPG}
ABLATIONS={'full_sitemamba':dict(use_gate=True,use_accel=True,is_mimo=True,site_dropout=cfg.site_dropout),'no_quality_gate':dict(use_gate=False,use_accel=True,is_mimo=True,site_dropout=cfg.site_dropout),'no_accelerometer':dict(use_gate=True,use_accel=False,is_mimo=True,site_dropout=cfg.site_dropout),'siso_mamba3':dict(use_gate=True,use_accel=True,is_mimo=False,site_dropout=cfg.site_dropout),'no_site_dropout':dict(use_gate=True,use_accel=True,is_mimo=True,site_dropout=0.0)}
FOLDS=[0,4,8,12,16]; SEEDS=(11,22,33); out_csv=cfg.output_root/'sota_ablation_results.csv'; rows=[]
if out_csv.exists(): rows=pd.read_csv(out_csv).to_dict('records')
done={(r['study'],int(r['fold']),str(r['method']),int(r['seed'])) for r in rows}
for fold in FOLDS:
    test_pid=participants[fold]; val_pid=participants[(fold+1)%len(participants)]; train=[p for p in participants if p not in {test_pid,val_pid}]; tr,va,te=make_loaders(train,val_pid,test_pid); mean,std=training_hr_statistics(train)
    for method,ctor in METHODS.items():
        for seed in SEEDS:
            key=('sota',fold,method,seed)
            if key in done: continue
            seed_everything(seed); model=ctor(mean,std).to(DEVICE); name=f'sota_f{fold}_{method}_s{seed}'; model,_=fit_model(name,model,tr,va,cfg.epochs,seed=seed); pred=evaluate_model(model,te); row={'study':'sota','fold':fold,'test_subject':test_pid,'val_subject':val_pid,'method':method,'seed':seed,**regression_metrics(pred)}; rows.append(row); done.add(key); pd.DataFrame(rows).to_csv(out_csv,index=False); del model; gc.collect(); torch.cuda.empty_cache()
    for method,kw in ABLATIONS.items():
        for seed in SEEDS:
            key=('ablation',fold,method,seed)
            if key in done: continue
            seed_everything(seed); model=SiteMamba(target_mean=mean,target_std=std,**kw).to(DEVICE); name=f'ablation_f{fold}_{method}_s{seed}'; model,_=fit_model(name,model,tr,va,cfg.epochs,seed=seed); pred=evaluate_model(model,te); row={'study':'ablation','fold':fold,'test_subject':test_pid,'val_subject':val_pid,'method':method,'seed':seed,**regression_metrics(pred)}; rows.append(row); done.add(key); pd.DataFrame(rows).to_csv(out_csv,index=False); del model; gc.collect(); torch.cuda.empty_cache()
print('SOTA/ablation complete:',len(rows),'rows',out_csv)
