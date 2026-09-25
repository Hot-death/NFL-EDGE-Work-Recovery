import sys,time,importlib.util,json,argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import SplineTransformer
sys.path.insert(0,'/mnt/data/legacy_arviz')
import pymc as pm, arviz_stats
DEV=Path('/mnt/data/m6_inputs/stage2a_fit01a_development_master_v1.0.csv')
HOLD=Path('/mnt/data/STAGE2B_Holdout_Run/stage2b_holdout_master_reconstructed_v1.0.csv')
spec=importlib.util.spec_from_file_location('fit','/mnt/data/fit01a/NFL_EDGE_STAGE-2A_FIT01A_ElasticNet_v1.0.py'); fit=importlib.util.module_from_spec(spec); spec.loader.exec_module(fit)
BASE=['context_down','context_yardsToGo','context_absoluteYardlineNumber','context_gameClock_seconds','defense_score_diff','context_defendersInBox','years_exp','previous_delta_v_0_1s','recent3_mean_delta_v_0_1s','prior_observed_rush_count_game']
ADD=['elapsed_between_s','n_intervening_defensive_snaps_same_drive','days_since_previous_game','previous_team_game_defensive_snaps','defensive_snaps_7d','defensive_snaps_14d','m5_kin_tau1200_mean_dv','m5_active_lambda32_state']

def diag(x):
 x=np.asarray(x,float)
 try: rh=float(np.asarray(arviz_stats.rhat(x,chain_axis=0,draw_axis=1)))
 except: rh=np.nan
 try: eb=float(np.asarray(arviz_stats.ess(x,chain_axis=0,draw_axis=1,method='bulk')))
 except: eb=np.nan
 return rh,eb

def load():
 d1=pd.read_csv(DEV,low_memory=False,dtype={'gameId':'string','nflId':'string'}); d2=pd.read_csv(HOLD,low_memory=False,dtype={'gameId':'string','nflId':'string'})
 common=[c for c in d1.columns if c in d2.columns]; d=pd.concat([d1[common],d2[common]],ignore_index=True); d,_=fit.add_elapsed_decomp(d,d.copy()); return d

def prep(wlo,whi):
 d=load(); d=d[pd.to_numeric(d.current_week,errors='coerce').between(wlo,whi)].copy()
 y=d.target_delta_v_0_1s.to_numpy(float); ym=y.mean(); ys=y.std(ddof=1); yz=(y-ym)/ys
 rw=d.elapsed_within_s.to_numpy(float); rw=np.where(np.isfinite(rw),rw,np.nanmedian(rw)); rm=rw.mean(); rs=rw.std(ddof=1); rz=(rw-rm)/rs
 st=SplineTransformer(n_knots=4,degree=3,knots='quantile',extrapolation='linear',include_bias=False); B=st.fit_transform(rw[:,None]); Q=np.column_stack([np.ones(len(rw)),rz]); coef=np.linalg.lstsq(Q,B,rcond=None)[0]; Br=B-Q@coef; u,s,vt=np.linalg.svd(Br,full_matrices=False); rank=(s>1e-8*s[0]).sum(); V=vt[:rank]; Br=Br@V.T
 mats=[]; names=[]
 for c in BASE+ADD:
  a=pd.to_numeric(d[c],errors='coerce'); fill=float(a.mean()) if c in ['previous_delta_v_0_1s','recent3_mean_delta_v_0_1s'] and a.notna().any() else float(a.median()) if a.notna().any() else 0.; x=a.fillna(fill).to_numpy(float); mu=x.mean(); sd=x.std(ddof=1); sd=sd if np.isfinite(sd) and sd>0 else 1.; mats.append(((x-mu)/sd)[:,None]); names.append(c)
 mats.append(d.officialPosition.astype(str).eq('OLB').to_numpy(float)[:,None]); names.append('position_OLB')
 mats.append(rz[:,None]); names.append('recovery_within_z_linear'); mats.append(Br); names += [f'recovery_nonlin_{i+1}' for i in range(rank)]
 X=np.hstack(mats); pi,players=pd.factorize(d.nflId.astype(str),sort=True); gi,games=pd.factorize(d.gameId.astype(str),sort=True)
 counts=d.groupby(d.nflId.astype(str)).size().reindex(players).to_numpy()
 return d,X,yz,rz,pi,gi,players,counts,ys,names

def run(wlo,whi,draws=500,tune=500,chains=2,outdir='/mnt/data/STAGE2E_Reliability'):
 out=Path(outdir); out.mkdir(exist_ok=True); t=time.time(); d,X,y,rz,pi,gi,players,counts,ys,names=prep(wlo,whi); p=X.shape[1]
 with pm.Model() as model:
  xd=pm.Data('X',X); r=pm.Data('rec',rz); pp=pm.Data('pi',pi); gg=pm.Data('gi',gi)
  a=pm.Normal('intercept',0,.5); beta=pm.Normal('beta',0,.35,shape=p)
  sp=pm.HalfNormal('sd_player',.5); up=pm.Normal('z_player',0,1,shape=len(players))*sp
  sg=pm.HalfNormal('sd_game',.35); ug=pm.Normal('z_game',0,1,shape=len(np.unique(gi)))*sg
  ss=pm.HalfNormal('sd_recovery_slope',.2); zs=pm.Normal('z_slope',0,1,shape=len(players)); bs=zs*ss
  sigma=pm.HalfNormal('sigma',1); nu=pm.Exponential('nu_minus2',.1)+2
  mu=a+pm.math.dot(xd,beta)+up[pp]+ug[gg]+bs[pp]*r
  pm.StudentT('y',nu=nu,mu=mu,sigma=sigma,observed=y)
  tr=pm.sample(draws=draws,tune=tune,chains=chains,cores=chains,target_accept=.9,random_seed=20260925+wlo,progressbar=False,return_inferencedata=False,compute_convergence_checks=False,compile_kwargs={'mode':'NUMBA'})
 zs=np.stack(tr.get_values('z_slope',combine=False),0); ss=np.stack(tr.get_values('sd_recovery_slope',combine=False),0)
 slope=zs*ss[:,:,None]*ys
 div=np.stack(tr.get_sampler_stats('diverging',combine=False),0)
 rows=[]
 for j,pid in enumerate(players):
  x=slope[:,:,j].ravel(); rows.append({'nflId':str(pid),'n_obs':int(counts[j]),'posterior_mean':float(x.mean()),'posterior_sd':float(x.std(ddof=1)),'ci_low':float(np.quantile(x,.025)),'ci_high':float(np.quantile(x,.975)),'pr_gt0':float(np.mean(x>0))})
 pd.DataFrame(rows).to_csv(out/f'player_slopes_W{wlo}-{whi}_v1.0.csv',index=False)
 rh,ess=diag(ss*ys)
 meta={'weeks':f'W{wlo}-{whi}','n':len(d),'players':len(players),'games':len(np.unique(gi)),'draws':draws,'tune':tune,'chains':chains,'divergences':int(div.sum()),'slope_sd_rhat':rh,'slope_sd_ess_bulk':ess,'runtime_seconds':time.time()-t}
 json.dump(meta,open(out/f'meta_W{wlo}-{whi}_v1.0.json','w'),indent=2)
 print(json.dumps(meta,indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--wlo',type=int,required=True); ap.add_argument('--whi',type=int,required=True); ap.add_argument('--draws',type=int,default=500); ap.add_argument('--tune',type=int,default=500); ap.add_argument('--chains',type=int,default=2); a=ap.parse_args(); run(a.wlo,a.whi,a.draws,a.tune,a.chains)
