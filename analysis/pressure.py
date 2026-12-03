'Same-play pressure associations. The estimates are not causal or prospective predictions.'
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import argparse,hashlib,zipfile,json,sys
from pathlib import Path
import numpy as np,pandas as pd,statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from scipy.linalg import qr
from scipy.special import expit
from scipy.stats import norm
import statsmodels
K=['gameId','current_playId','nflId']; SI=.9144

def req(x,m):
 if not x: raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def read(z,n):return pd.read_csv(z.open(n),low_memory=False)
def binary(s):
 v=s.astype(str).str.strip().str.lower().map({'true':1,'false':0,'1':1,'0':0,'1.0':1,'0.0':0});req(v.notna().all(),'Invalid binary values: '+str(s.name));return v.astype(int)
def load(base):
 p=base/'Phase1K_Data_Freeze.zip';req(sha(p.read_bytes())=='0641fff6135e9e5d222d3c3bdeba9289aa40f08a5805af3a74c4d0e7cd9a4e49','Frozen input mismatch')
 with zipfile.ZipFile(p) as z:
  for r in read(z,'Output_SHA256.csv').itertuples():req(sha(z.read(r.file))==r.sha256,'Member hash mismatch')
  b=read(z,'Primary_2022_native.csv');a=read(z,'Primary_2021_native.csv')
 for d,n in [(a,12086),(b,13705)]:req(len(d)==n and not d.duplicated(K).any(),'Invalid sample')
 b['pressure']=binary(b.causedPressure)
 b['hit_or_sack_proxy']=((binary(b.quarterbackHit)==1)|(b.sackYardsAsDefense!=0)|(b.halfSackYardsAsDefense!=0)).astype(int)
 req(b[['sackYardsAsDefense','halfSackYardsAsDefense']].notna().all().all(),'Missing sack yardage')
 with zipfile.ZipFile(base/'Phase1G_2022_Play_Order_Audit.zip') as z:
  t=read(z,'All_Play_Order_Audit.csv')[['gameId','playId','timeToThrow','timeToSack']].rename(columns={'playId':'current_playId'})
 b=b.merge(t,on=K[:2],how='left',validate='many_to_one',indicator=True);req(b._merge.eq('both').all(),'Missing play timing');b=b.drop(columns='_merge');b['known_end_s']=b[['timeToThrow','timeToSack']].min(axis=1)
 pff=base/'Phase2C_2021_PFF.zip'
 if not pff.exists(): return None,b
 with zipfile.ZipFile(pff) as z: f=read(z,'pffScoutingData.csv')
 f=f.rename(columns={'playId':'current_playId'}); req(not f.duplicated(K).any(),'Duplicate PFF keys')
 a=a.merge(f[K+['pff_hurry','pff_hit','pff_sack']],on=K,how='left',validate='one_to_one',indicator=True);req(a._merge.eq('both').all(),'Missing PFF match');a=a.drop(columns='_merge')
 for c in ['pff_hurry','pff_hit','pff_sack']:a[c]=binary(a[c])
 a['pressure']=a[['pff_hurry','pff_hit','pff_sack']].max(axis=1);a['hit_or_sack_proxy']=a[['pff_hit','pff_sack']].max(axis=1)
 bp=base/'Phase2B2_Full_Association(1).zip'
 if not bp.exists():bp=base/'Phase2B2_Full_Association.zip'
 with zipfile.ZipFile(bp) as z:
  for r in read(z,'Output_SHA256.csv').itertuples():req(sha(z.read(r.file))==r.sha256,'Phase2B2 member hash mismatch')
  c=read(z,'Reconstructed_2021_Controls_raw.csv')[K+['defense_score_diff']]
 a=a.merge(c,on=K,how='left',validate='one_to_one');req(a.defense_score_diff.notna().all(),'Missing score differential')
 return a,b

def prepare(d):
 d=d.copy();d['dv_m_s']=d.target_delta_v_0_1s*SI
 dev=d.current_week.le(5); means=d.loc[dev].groupby('nflId').dv_m_s.mean();d['mean_dev']=d.nflId.map(means);d['within']=d.dv_m_s-d.mean_dev
 sd=d.loc[dev,'within'].std(ddof=0);d['dv_std']=d.within/sd;d['between_std']=(d.mean_dev-means.mean())/means.std(ddof=0)
 q25,q75=d.loc[dev,'dv_std'].quantile([.25,.75]);return d,dict(sd=float(sd),q25=float(q25),q75=float(q75),n_unseen=int(d.mean_dev.isna().sum()),players_unseen=int(d.loc[d.mean_dev.isna(),'nflId'].nunique()))

def fit(d,outcome,label,anchor,fe,extra_controls=()):
 d=d.reset_index(drop=True);y=d[outcome].to_numpy(float);req(len(d)>0 and 0<y.sum()<len(y),'Degenerate outcome')
 X=pd.DataFrame({'intercept':1.,'dv_std':d.dv_std,'between_std':d.between_std,'yards_to_go':d.context_yardsToGo,'score_diff':d.defense_score_diff})
 for c in extra_controls:
  X[c]=d[c].to_numpy(float)
 for c in ['officialPosition','context_down','context_quarter',fe]:
  X=pd.concat([X,pd.get_dummies(d[c].astype(str),prefix=c,drop_first=True,dtype=float)],axis=1)
 A=X.to_numpy(float);req(np.isfinite(A).all(),'Missing design values');_,r,piv=qr(A,mode='economic',pivoting=True);rank=int((abs(r.diagonal())>max(A.shape)*np.finfo(float).eps*abs(r[0,0])).sum());keep=np.sort(piv[:rank]);names=X.columns[keep];A=A[:,keep];j=names.get_loc('dv_std');m=sm.GLM(y,A,family=sm.families.Binomial()).fit(maxiter=200,tol=1e-10);req(m.converged and np.isfinite(m.params).all(),'GLM failure');p=m.predict();req(np.max(np.abs(m.params))<20,'Possible separation, stop')
 pid=pd.factorize(d.nflId)[0];gid=pd.factorize(d.gameId)[0];cov,*_=cov_cluster_2groups(m,pid,gid);req(cov[j,j]>0,'Invalid exposure variance');se=np.sqrt(cov[j,j]);b=m.params[j]
 # independent covariance via score sums and finite sample correction
 H=A.T@(A*(p*(1-p))[:,None]);inv=np.linalg.inv(H);score=A*(y-p)[:,None]
 def variance(v):
  s=score@(inv@v)
  def meat(g):
   f=pd.factorize(g)[0];G=len(np.unique(f));return G/(G-1)*(len(y)-1)/(len(y)-rank)*np.square(np.bincount(f,weights=s)).sum()
  return meat(pid)+meat(gid)-meat(pd.MultiIndex.from_arrays([pid,gid]))
 v=np.eye(rank)[j];req(np.isclose(variance(v),cov[j,j],rtol=1e-6,atol=1e-10),'Independent exposure covariance discrepancy')
 probs=[];grad=[]
 for val in [anchor['q25'],0.,anchor['q75']]:
  B=A.copy();B[:,j]=val;pr=expit(B@m.params);g=np.mean(B*(pr*(1-pr))[:,None],axis=0);probs.append(float(pr.mean()));grad.append(g)
 delta=probs[2]-probs[0];g=grad[2]-grad[0];var=float(g@cov@g);req(var>0 and np.isclose(var,variance(g),rtol=1e-6,atol=1e-10),'Invalid probability difference covariance');sd=np.sqrt(var)
 return dict(sample=label,outcome=outcome,fixed_effect=fe,n=len(y),events=int(y.sum()),players=d.nflId.nunique(),games=d.gameId.nunique(),rate=y.mean(),within_dev_sd_m_s=anchor['sd'],OR=np.exp(b),ci_low=np.exp(b-1.96*se),ci_high=np.exp(b+1.96*se),p=2*norm.sf(abs(b/se)),OR_per_1_m_s=np.exp(b/anchor['sd']),q25_m_s=anchor['q25']*anchor['sd'],q75_m_s=anchor['q75']*anchor['sd'],prob_q25=probs[0],prob_mean=probs[1],prob_q75=probs[2],prob_diff=delta,prob_diff_low=delta-1.96*sd,prob_diff_high=delta+1.96*sd,rank=rank,score_max=float(np.max(np.abs(A.T@(y-p))))),pd.DataFrame(dict(sample=label,outcome=outcome,fixed_effect=fe,term=names,estimate=m.params))

def main(base,out):
 req(not out.exists(),'Output exists');a,b=load(base);out.mkdir();rows=[];coef=[];qa={};descr=[]
 for season,d in [(2021,a),(2022,b)]:
  if d is None:continue
  d,anchor=prepare(d);qa[str(season)]=anchor
  for pos,g in d.groupby('officialPosition'):descr.append(dict(season=season,position=pos,n=len(g),pressure_events=int(g.pressure.sum()),pressure_rate=g.pressure.mean(),hit_sack_events=int(g.hit_or_sack_proxy.sum())))
  for period,mask in [('dev',d.current_week.le(5)),('temporal_seen',d.current_week.gt(5)),('all_seen',d.mean_dev.notna())]:
   g=d[mask & d.mean_dev.notna()].copy()
   # historical common-model game FE; alternate endpoint model uses week FE to reduce separation
   for outcome,fe in [('pressure','gameId'),('pressure','current_week'),('hit_or_sack_proxy','current_week')]:
    print(season,period,outcome,fe,flush=True);r,c=fit(g,outcome,f'{season}_{period}',anchor,fe);rows.append(r);coef.append(c)
  if season==2022:
   qa['2022_timing']={'known_throw_or_sack_time':int(d.known_end_s.notna().sum()),'known_lt_1s':int(d.known_end_s.lt(1).sum()),'unknown':int(d.known_end_s.isna().sum()),'pressure_true_with_time_lt_1':int((d.pressure.eq(1)&d.timeToPressureAsPassRusher.lt(1)).sum()),'pressure_false_with_time':int((d.pressure.eq(0)&d.timeToPressureAsPassRusher.notna()).sum())}
   g=d[d.mean_dev.notna()&d.known_end_s.ge(1)].copy();r,c=fit(g,'pressure','2022_seen_known_throw_or_sack_ge1s',anchor,'current_week');rows.append(r);coef.append(c)
 pd.DataFrame(rows).to_csv(out/'Effects.csv',index=False);pd.concat(coef).to_csv(out/'Coefficients.csv',index=False);pd.DataFrame(descr).to_csv(out/'Position_Descriptive.csv',index=False)
 qa.update(status='PARTIAL_2022_ONLY' if a is None else 'TWO_SEASONS_POSTHOC',limits='Association with concurrent outcome, not causal/presnap pressure prediction. 2022 causedPressure differs from 2021 PFF; no pooled OR. Hit or nonzero sack yardage is a proxy, may miss zero-yard sacks. Known throw/sack timing restriction is selected subset, not verified end of every rush. Within-player anchor W1-5; unseen excluded from anchored models. Delta-method intervals condition on anchor and observed covariates. Week FE sensitivity is not same adjustment as game FE.',versions={'python':sys.version,'pandas':pd.__version__,'statsmodels':statsmodels.__version__});(out/'QA.json').write_text(json.dumps(qa,indent=2),encoding='utf8')
 (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes());pd.DataFrame([dict(file=p.name,sha256=sha(p.read_bytes())) for p in sorted(out.iterdir())]).to_csv(out/'Output_SHA256.csv',index=False)
 with zipfile.ZipFile(out.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(out.iterdir()):z.write(p,p.name)
 print('DONE',out,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.base,a.out)
