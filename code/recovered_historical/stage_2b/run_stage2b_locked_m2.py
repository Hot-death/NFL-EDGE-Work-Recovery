import importlib.util, json, math, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

ROOT=Path('/mnt/data')
DEV=ROOT/'fit01a/stage2a_fit01a_development_master_v1.0.csv'
HOLD=ROOT/'STAGE2B_Holdout_Run/stage2b_holdout_master_reconstructed_v1.0.csv'
OUT=ROOT/'STAGE2B_Holdout_Run';OUT.mkdir(exist_ok=True)
SEED=20260920;B=1000
# import frozen support implementation
spec=importlib.util.spec_from_file_location('gam','/mnt/data/run_canonical_gam_support.py');gam=importlib.util.module_from_spec(spec);spec.loader.exec_module(gam)
KEY=['gameId','current_playId','nflId']

def norm(df):
 z=df.copy()
 for c in ['gameId','nflId']:
  z[c]=pd.to_numeric(z[c],errors='coerce').astype('Int64').astype('string')
 z['current_playId']=pd.to_numeric(z.current_playId,errors='coerce').astype('Int64')
 z['current_week']=pd.to_numeric(z.current_week,errors='coerce').astype(int)
 return z

def cal(y,p):
 vp=np.var(p)
 if vp<=1e-14:return float(np.mean(y)),np.nan
 s=float(np.cov(p,y,ddof=0)[0,1]/vp);return float(np.mean(y)-s*np.mean(p)),s

def metr(y,p,base):
 y=np.asarray(y,float);p=np.asarray(p,float);base=np.asarray(base,float)
 e=y-p;sse=float(np.sum(e*e));den=float(np.sum((y-base)**2));i,s=cal(y,p)
 return {'n':len(y),'rmse':math.sqrt(sse/len(y)),'mae':float(np.mean(np.abs(e))),'oos_r2':float(1-sse/den) if den>0 else np.nan,'calibration_intercept':i,'calibration_slope':s,'mean_error':float(np.mean(p-y)),'observed_mean':float(np.mean(y)),'predicted_mean':float(np.mean(p))}

def boot(z,devmean,B=1000):
 players=np.array(sorted(z.nflId.astype(str).unique())); rows={q:np.where(z.nflId.astype(str).to_numpy()==q)[0] for q in players};rng=np.random.default_rng(SEED)
 y=z.observed.to_numpy(float);p=z.predicted.to_numpy(float);base=np.full(len(z),devmean,float);arr=[]
 for _ in range(B):
  w=np.zeros(len(z),float)
  for q in rng.choice(players,size=len(players),replace=True):w[rows[q]]+=1
  n=w.sum();e=y-p;sse=np.sum(w*e*e);den=np.sum(w*(y-base)**2);rm=math.sqrt(sse/n);ma=np.sum(w*np.abs(e))/n;r2=1-sse/den if den>0 else np.nan
  # weighted calibration
  sw=w.sum();mp=np.sum(w*p)/sw;my=np.sum(w*y)/sw;vp=np.sum(w*(p-mp)**2)/sw;cov=np.sum(w*(p-mp)*(y-my))/sw;sl=cov/vp if vp>1e-14 else np.nan;it=my-sl*mp if np.isfinite(sl) else my
  arr.append((rm,ma,r2,it,sl))
 a=np.asarray(arr,float);names=['rmse','mae','oos_r2','calibration_intercept','calibration_slope'];out=[]
 for j,nm in enumerate(names):out.append({'metric':nm,'median':float(np.nanmedian(a[:,j])),'ci_low':float(np.nanpercentile(a[:,j],2.5)),'ci_high':float(np.nanpercentile(a[:,j],97.5)),'replicates':B})
 return pd.DataFrame(out)

def main():
 dev=norm(pd.read_csv(DEV,low_memory=False,dtype={'gameId':'string','nflId':'string','gsis_id':'string'}));h=norm(pd.read_csv(HOLD,low_memory=False,dtype={'gameId':'string','nflId':'string','gsis_id':'string'}))
 assert len(dev)==7890 and set(dev.current_week)=={1,2,3,4,5}
 assert len(h)==4196 and set(h.current_week)=={6,7,8}
 # final refit parameters are unanimous across all three pre-holdout M2 outer folds: n_knots=4, alpha=100
 pp=gam.PP(2,4).fit(dev)
 Xtr=pp.X;Xh=pp.transform(h)
 model=Ridge(alpha=100.0,solver='lsqr');model.fit(Xtr,dev.target_delta_v_0_1s.to_numpy(float));pred=model.predict(Xh)
 devmean=float(dev.target_delta_v_0_1s.mean())
 o=h[KEY+['gsis_id','officialPosition','current_week','target_delta_v_0_1s']].copy();o=o.rename(columns={'target_delta_v_0_1s':'observed'});o['predicted']=pred;o['baseline_dev_mean']=devmean
 devplayers=set(dev.nflId.astype(str));o['player_status']=np.where(o.nflId.astype(str).isin(devplayers),'seen','unseen')
 o.to_csv(OUT/'stage2b_gam_m2_locked_predictions_v1.0.csv',index=False)
 metrics=[]
 for layer,z in [('overall',o),('seen',o[o.player_status=='seen']),('unseen',o[o.player_status=='unseen'])]:
  m=metr(z.observed,z.predicted,np.full(len(z),devmean));m.update(layer=layer,players=int(z.nflId.nunique()));metrics.append(m)
  boot(z,devmean,B).assign(layer=layer).to_csv(OUT/f'stage2b_gam_m2_{layer}_player_bootstrap_v1.0.csv',index=False)
 # weeks secondary
 for w,z in o.groupby('current_week'):
  m=metr(z.observed,z.predicted,np.full(len(z),devmean));m.update(layer=f'week{w}',players=int(z.nflId.nunique()));metrics.append(m)
 M=pd.DataFrame(metrics);M.to_csv(OUT/'stage2b_gam_m2_locked_metrics_v1.0.csv',index=False)
 # frozen generalization classification
 primary=M[M.layer=='overall'].iloc[0]
 upper=0.75335426
 classification='WITHIN_DEVELOPMENT_RMSE_UNCERTAINTY' if primary.rmse<=upper else 'OUTSIDE_DEVELOPMENT_RMSE_UNCERTAINTY'
 res={'stage':'STAGE-2B-LOCKED-HOLDOUT','version':'v1.0','date':'2026-09-21','holdout_opened':True,'rescue_tuning':False,'primary_predictive_core':'GAM-style M2','frozen_final_refit_parameters':{'n_knots':4,'ridge_alpha':100.0,'basis':'cubic spline as frozen PP implementation','selection_basis':'unanimous values in all three pre-holdout outer folds'},'development_reference':{'rmse':0.7311310350933382,'rmse_bootstrap_95_ci':[0.70604393,0.75335426]},'holdout_overall':primary.to_dict(),'generalization_classification':classification,'seen':M[M.layer=='seen'].iloc[0].to_dict(),'unseen':M[M.layer=='unseen'].iloc[0].to_dict(),'week_metrics':M[M.layer.str.startswith('week')].to_dict('records'),'w6_w8_no_rescue_tuning_confirmed':True}
 (OUT/'stage2b_locked_holdout_summary_v1.0.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
 print(json.dumps(res,indent=2))

if __name__=='__main__':main()
