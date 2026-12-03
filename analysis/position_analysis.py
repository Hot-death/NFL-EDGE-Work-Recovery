'Descriptive position comparisons and interaction analyses.'
import os
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[v]='1'
import argparse,hashlib,zipfile,json,sys
from pathlib import Path
import numpy as np,pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from scipy.linalg import qr
from scipy.stats import norm
K=['season','gameId','current_playId','nflId']; SI=.9144
BASE=['context_down','context_yardsToGo','context_absoluteYardlineNumber','clock_s','previous_delta_v_0_1s','recent3_mean_delta_v_0_1s','prior_observed_rush_count_game','n_intervening_defensive_snaps_same_drive']
EXTRA=['defense_score_diff','days_since_previous_game','previous_team_game_defensive_snaps','defensive_snaps_7d','defensive_snaps_14d','m5_kin_tau1200_mean_dv','m5_active_lambda32_state']
FILES=['Phase1K_Data_Freeze.zip','Phase2B2_Full_Association(1).zip','Phase2C_2021_PFF.zip','Phase2A_Predictive_Reanalysis.zip']
def sha(b):return hashlib.sha256(b).hexdigest()
def req(b,msg):
 if not b:raise RuntimeError(msg)
def read(z,name):return pd.read_csv(z.open(name),low_memory=False)
def verified(z):
 req(z.testzip() is None,'Corrupt ZIP');m=read(z,'Output_SHA256.csv');req(m.file.is_unique,'Duplicate manifest');req(all(sha(z.read(r.file))==r.sha256.lower() for r in m.itertuples()),'Manifest mismatch');return len(m)
def binary(s):
 v=s.astype(str).str.lower().map({'true':1,'false':0,'1':1,'0':0,'1.0':1,'0.0':0});req(v.notna().all(),'Invalid binary');return v.astype(int)
def summarize(v):return dict(mean=v.mean(),sd=v.std(),p10=v.quantile(.1),p25=v.quantile(.25),p50=v.median(),p75=v.quantile(.75),p90=v.quantile(.9))
def fit(d,kind):
 d=d.reset_index(drop=True); pos=d.officialPosition.eq('OLB').astype(float)
 if kind=='interval':
  x=(d.elapsed_opportunity_s-d.groupby('nflId').elapsed_opportunity_s.transform('mean'))/60
  y=d.target_delta_v_0_1s.to_numpy()*SI; controls=BASE+EXTRA; factors=['nflId','gameId']
 else:
  x=d.dv_std; y=d.pressure.to_numpy();controls=['between_std','context_yardsToGo','defense_score_diff'];factors=['context_down','context_quarter','gameId']
 X=pd.DataFrame({'intercept':1.,'exposure':x,'OLB':pos,'exposure_x_OLB':x*pos})
 for c in controls:
  v=d[c].astype(float);sd=v.std(ddof=0);X[c]=(v-v.mean())/sd if sd>0 else 0.
 for c in factors:X=pd.concat([X,pd.get_dummies(d[c].astype(str),prefix=c,drop_first=True,dtype=float)],axis=1)
 A=X.to_numpy(float);req(np.isfinite(A).all(),'Nonfinite design');_,r,piv=qr(A,mode='economic',pivoting=True);rank=int((abs(r.diagonal())>max(A.shape)*np.finfo(float).eps*abs(r[0,0])).sum());keep=np.sort(piv[:rank]);names=X.columns[keep];A=A[:,keep];req(set(['exposure','exposure_x_OLB']).issubset(names),'Aliased target');
 m=sm.OLS(y,A).fit(method='qr') if kind=='interval' else sm.GLM(y,A,family=sm.families.Binomial()).fit(maxiter=200,tol=1e-10)
 if kind=='pressure':req(m.converged and np.max(np.abs(m.params))<20,'GLM convergence/separation')
 pid=pd.factorize(d.nflId)[0];gid=pd.factorize(d.gameId)[0];cov,*_=cov_cluster_2groups(m,pid,gid)
 p=m.predict();w=np.ones(len(y)) if kind=='interval' else p*(1-p);H=A.T@(A*w[:,None]);inv=np.linalg.inv(H);score=A*(y-p)[:,None];rows=[]
 e=np.eye(rank)[names.get_loc('exposure')];i=np.eye(rank)[names.get_loc('exposure_x_OLB')]
 for label,v in [('DE',e),('OLB',e+i),('OLB_minus_DE',i)]:
  est=v@m.params;var=v@cov@v;req(var>0,'Nonpositive variance');infl=score@(inv@v)
  def meat(g):
   f=pd.factorize(g)[0];G=len(np.unique(f));return G/(G-1)*(len(y)-1)/(len(y)-rank)*np.square(np.bincount(f,weights=infl)).sum()
  var2=meat(pid)+meat(gid)-meat(pd.MultiIndex.from_arrays([pid,gid]));req(np.isclose(var,var2,rtol=1e-6,atol=1e-10),'Cluster variance mismatch');se=np.sqrt(var);lo=est-1.96*se;hi=est+1.96*se
  rows.append(dict(term=label,estimate=est,lo=lo,hi=hi,p=2*norm.sf(abs(est/se)),ratio_or=np.exp(est) if kind=='pressure' else np.nan,ratio_lo=np.exp(lo) if kind=='pressure' else np.nan,ratio_hi=np.exp(hi) if kind=='pressure' else np.nan,n=len(d),rank=rank,variance_check=abs(var-var2)))
 return rows,pd.DataFrame(dict(term=names,estimate=m.params))
def main(base,out):
 req(not out.exists(),'Output exists'); out.mkdir(); checks={};cohort=[]
 with zipfile.ZipFile(base/FILES[0]) as z:
  req(sha((base/FILES[0]).read_bytes())=='0641fff6135e9e5d222d3c3bdeba9289aa40f08a5805af3a74c4d0e7cd9a4e49','Wrong freeze');checks[FILES[0]]=verified(z)
  for s,n in [(2021,12086),(2022,13705)]:
   d=read(z,f'Primary_{s}_native.csv');d['season']=s;req(len(d)==n and not d.duplicated(K).any() and set(d.officialPosition)=={'DE','OLB'},'Invalid cohort');cohort.append(d)
 with zipfile.ZipFile(base/FILES[1]) as z:checks[FILES[1]]=verified(z);c=read(z,'Reconstructed_2021_Controls_raw.csv')
 a,b=cohort;a=a.merge(c[K[1:]+EXTRA],on=K[1:],how='left',validate='one_to_one',suffixes=('','_verified'),indicator=True);req(a._merge.eq('both').all(),'Missing controls');a=a.drop(columns='_merge')
 for col in EXTRA:
  if col+'_verified' in a:a[col]=a.pop(col+'_verified')
 with zipfile.ZipFile(base/FILES[2]) as z:
  req(z.testzip() is None,'Corrupt PFF');f=read(z,'pffScoutingData.csv').rename(columns={'playId':'current_playId'})
 a=a.merge(f[K[1:]+['pff_hurry','pff_hit','pff_sack']],on=K[1:],how='left',validate='one_to_one',indicator=True);req(a._merge.eq('both').all(),'Missing pressure');a=a.drop(columns='_merge');a['pressure']=pd.concat([binary(a[c]) for c in ['pff_hurry','pff_hit','pff_sack']],axis=1).max(axis=1);b['pressure']=binary(b.causedPressure)
 des=[];effects=[];coefs=[]
 for s,d in [(2021,a),(2022,b)]:
  for pos,g in d.groupby('officialPosition'):
   for name,v in [('delta_v_m_s',g.target_delta_v_0_1s*SI),('interval_s',g.elapsed_opportunity_s),('intervening_snaps',g.n_intervening_defensive_snaps_same_drive),('eligible_pairs_per_player_game',g.groupby(['nflId','gameId']).size())]:
    des.append(dict(season=s,position=pos,metric=name,n=len(v),players=g.nflId.nunique(),games=g.gameId.nunique(),**summarize(v)))
  clock=d.context_gameClock.astype(str).str.extract(r'^(\d+):(\d{1,2})$').astype(float);d['clock_s']=60*clock[0]+clock[1]
  for c in EXTRA:d[c]=pd.to_numeric(d[c],errors='raise').fillna(d[c].median())
  dev=d.current_week.le(5);means=d.loc[dev].groupby('nflId').target_delta_v_0_1s.mean()*SI;d['mean_dev']=d.nflId.map(means);within=d.target_delta_v_0_1s*SI-d.mean_dev;sd=within[dev].std(ddof=0);d['dv_std']=within/sd;d['between_std']=(d.mean_dev-means.mean())/means.std(ddof=0)
  for kind,g in [('interval',d),('pressure',d[d.mean_dev.notna()])]:
   print(s,kind,flush=True);r,c=fit(g,kind);effects.extend([dict(season=s,model=kind,sd_m_s=sd if kind=='pressure' else np.nan,**x) for x in r]);coefs.append(c.assign(season=s,model=kind))
 with zipfile.ZipFile(base/FILES[3]) as z: checks[FILES[3]]=verified(z);p=read(z,'Predictions_native.csv')
 p=p.merge(pd.concat([a,b])[K+['officialPosition','target_delta_v_0_1s']],on=K,validate='many_to_one',suffixes=('','_frozen'),indicator=True);req(p._merge.eq('both').all() and np.allclose(p.target_delta_v_0_1s,p.target_delta_v_0_1s_frozen),'Prediction mismatch');rows=[]
 for (ev,pos),g in p.groupby(['evaluation','officialPosition']):
  err=pd.DataFrame({'e1':(g.M1-g.target_delta_v_0_1s)**2,'e2':(g.M2-g.target_delta_v_0_1s)**2,'n':1,'id':g.nflId});agg=err.groupby('id').sum();k=len(agg);w=np.random.default_rng(20260921).multinomial(k,np.full(k,1/k),size=2000);r=np.sqrt((w@agg[['e1','e2']].to_numpy())/(w@agg.n.to_numpy())[:,None])*SI;rm=np.sqrt(err[['e1','e2']].mean())*SI;lo,hi=np.quantile(r[:,1]-r[:,0],[.025,.975]);rows.append(dict(evaluation=ev,position=pos,n=len(g),players=k,M1=rm.iloc[0],M2=rm.iloc[1],relative_improvement_pct=100*(1-rm.iloc[1]/rm.iloc[0]),delta_ci_low=lo,delta_ci_high=hi))
 for name,t in [('Descriptive',pd.DataFrame(des)),('Interaction_Effects',pd.DataFrame(effects)),('Coefficients',pd.concat(coefs,ignore_index=True)),('Prediction_Subgroups',pd.DataFrame(rows))]:t.to_csv(out/(name+'.csv'),index=False)
 (out/'QA.json').write_text(json.dumps(dict(status='POSTHOC_POSITION_ANALYSIS',manifest_checks=checks,source_sha256={f:sha((base/f).read_bytes()) for f in FILES},versions=dict(python=sys.version,pandas=pd.__version__,statsmodels=sm.__version__ if hasattr(sm,'__version__') else __import__('statsmodels').__version__),limits='Official roster labels not alignment. Eligible pair counts are not total rush counts. Conditional fixed prediction bootstrap clusters players only. Interval is elapsed snap-to-snap time, not passive rest. Separate season pressure definitions. Interaction Wald tests exploratory, unadjusted, no causal claims. Cluster variance independently recomputed; coefficients not independently refit.'),indent=2));(out/Path(__file__).name).write_bytes(Path(__file__).read_bytes());pd.DataFrame([dict(file=p.name,sha256=sha(p.read_bytes())) for p in sorted(out.iterdir())]).to_csv(out/'Output_SHA256.csv',index=False)
 with zipfile.ZipFile(out.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(out.iterdir()):z.write(p,p.name)
 print('DONE',out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.base,a.out)
