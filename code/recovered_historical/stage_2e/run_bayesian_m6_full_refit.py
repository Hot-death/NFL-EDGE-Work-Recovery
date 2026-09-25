import sys,time,importlib.util,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import SplineTransformer
sys.path.insert(0,'/mnt/data/legacy_arviz')
import pymc as pm, arviz_stats
OUT=Path('/mnt/data/NFL_EDGE_STAGE-2D_Quality_Uplift_20260921_v1.0'); OUT.mkdir(exist_ok=True)
DEV=Path('/mnt/data/m6_inputs/stage2a_fit01a_development_master_v1.0.csv')
HOLD=Path('/mnt/data/STAGE2B_Holdout_Run/stage2b_holdout_master_reconstructed_v1.0.csv')
spec=importlib.util.spec_from_file_location('fit','/mnt/data/fit01a/NFL_EDGE_STAGE-2A_FIT01A_ElasticNet_v1.0.py'); fit=importlib.util.module_from_spec(spec); spec.loader.exec_module(fit)
SEED=20260924
BASE=['context_down','context_yardsToGo','context_absoluteYardlineNumber','context_gameClock_seconds','defense_score_diff','context_defendersInBox','years_exp','previous_delta_v_0_1s','recent3_mean_delta_v_0_1s','prior_observed_rush_count_game']
ADD=['elapsed_between_s','n_intervening_defensive_snaps_same_drive','days_since_previous_game','previous_team_game_defensive_snaps','defensive_snaps_7d','defensive_snaps_14d','m5_kin_tau1200_mean_dv','m5_active_lambda32_state']
def diag(x):
 x=np.asarray(x,float)
 try: rh=float(np.asarray(arviz_stats.rhat(x,chain_axis=0,draw_axis=1)))
 except: rh=np.nan
 try: eb=float(np.asarray(arviz_stats.ess(x,chain_axis=0,draw_axis=1,method='bulk')))
 except: eb=np.nan
 return rh,eb

def load_full():
 d1=pd.read_csv(DEV,low_memory=False,dtype={'gameId':'string','nflId':'string'})
 d2=pd.read_csv(HOLD,low_memory=False,dtype={'gameId':'string','nflId':'string'})
 common=[c for c in d1.columns if c in d2.columns]
 d=pd.concat([d1[common],d2[common]],ignore_index=True)
 d,_=fit.add_elapsed_decomp(d,d.copy())
 return d

def prep():
 d=load_full(); y=d.target_delta_v_0_1s.to_numpy(float); ym=y.mean(); ys=y.std(ddof=1); yz=(y-ym)/ys
 rw=d.elapsed_within_s.to_numpy(float); rw=np.where(np.isfinite(rw),rw,np.nanmedian(rw)); rm=rw.mean(); rs=rw.std(ddof=1); rz=(rw-rm)/rs
 st=SplineTransformer(n_knots=4,degree=3,knots='quantile',extrapolation='linear',include_bias=False); B=st.fit_transform(rw[:,None]); Q=np.column_stack([np.ones(len(rw)),rz]); coef=np.linalg.lstsq(Q,B,rcond=None)[0]; Br=B-Q@coef; u,s,vt=np.linalg.svd(Br,full_matrices=False); rank=(s>1e-8*s[0]).sum(); V=vt[:rank]; Br=Br@V.T
 cols=BASE+ADD; mats=[]; names=[]
 for c in cols:
  a=pd.to_numeric(d[c],errors='coerce'); fill=float(a.mean()) if c in ['previous_delta_v_0_1s','recent3_mean_delta_v_0_1s'] and a.notna().any() else float(a.median()) if a.notna().any() else 0.; x=a.fillna(fill).to_numpy(float); mu=x.mean(); sd=x.std(ddof=1); sd=sd if np.isfinite(sd) and sd>0 else 1.; mats.append(((x-mu)/sd)[:,None]); names.append(c)
 mats.append((d.officialPosition.astype(str).eq('OLB').to_numpy(float))[:,None]); names.append('position_OLB')
 mats.append(rz[:,None]); names.append('recovery_within_z_linear'); mats.append(Br); names += [f'recovery_nonlin_{i+1}' for i in range(rank)]
 X=np.hstack(mats); pi,players=pd.factorize(d.nflId.astype(str),sort=True); gi,games=pd.factorize(d.gameId.astype(str),sort=True)
 meta={'n':len(d),'p':X.shape[1],'players':len(players),'games':len(games),'feature_names':names,'y_mean':float(ym),'y_sd':float(ys),'recovery_mean':float(rm),'recovery_sd':float(rs),'recovery_p25':float(np.quantile(rw,.25)),'recovery_p75':float(np.quantile(rw,.75)),'spline_rank':int(rank),'weeks':sorted(pd.to_numeric(d.current_week,errors='coerce').dropna().astype(int).unique().tolist())}
 return d,X,yz,rz,pi,gi,players,meta,rw,st,coef,V

def run(draws=1000,tune=1000,chains=4):
 t=time.time(); d,X,y,rz,pi,gi,players,meta,rw,st,coef,V=prep(); p=X.shape[1]
 with pm.Model() as model:
  xd=pm.Data('X',X); r=pm.Data('rec',rz); pp=pm.Data('pi',pi); gg=pm.Data('gi',gi)
  a=pm.Normal('intercept',0,.5); beta=pm.Normal('beta',0,.35,shape=p)
  sp=pm.HalfNormal('sd_player',.5); up=pm.Normal('z_player',0,1,shape=meta['players'])*sp
  sg=pm.HalfNormal('sd_game',.35); ug=pm.Normal('z_game',0,1,shape=meta['games'])*sg
  ss=pm.HalfNormal('sd_recovery_slope',.2); zs=pm.Normal('z_slope',0,1,shape=meta['players']); bs=zs*ss
  sigma=pm.HalfNormal('sigma',1); nu=pm.Exponential('nu_minus2',.1)+2
  mu=a+pm.math.dot(xd,beta)+up[pp]+ug[gg]+bs[pp]*r
  pm.StudentT('y',nu=nu,mu=mu,sigma=sigma,observed=y)
  tr=pm.sample(draws=draws,tune=tune,chains=chains,cores=chains,target_accept=.9,random_seed=SEED,progressbar=False,return_inferencedata=False,compute_convergence_checks=False,compile_kwargs={'mode':'NUMBA'})
 vals={v:np.stack(tr.get_values(v,combine=False),0) for v in ['beta','sd_player','sd_game','sd_recovery_slope','z_slope','sigma','nu_minus2']}
 idx=meta['feature_names'].index('recovery_within_z_linear')
 def rv(raw):
  z=(raw-rw.mean())/rw.std(ddof=1); bb=st.transform(np.array([[raw]])); br=bb-np.array([[1.,z]])@coef; return z,(br@V.T).ravel()
 z25,n25=rv(meta['recovery_p25']); z75,n75=rv(meta['recovery_p75']); qq=vals['beta'][:,:,idx]*(z75-z25)
 for k in range(meta['spline_rank']): qq += vals['beta'][:,:,meta['feature_names'].index(f'recovery_nonlin_{k+1}')]*(n75[k]-n25[k])
 qq=qq*meta['y_sd']; f=qq.ravel(); rh,eb=diag(qq)
 ss=vals['sd_recovery_slope']*meta['y_sd']; fs=ss.ravel(); rhs,ebs=diag(ss)
 nu=vals['nu_minus2']+2; fn=nu.ravel(); rhn,ebn=diag(nu)
 div=np.stack(tr.get_sampler_stats('diverging',combine=False),0)
 row={'analysis':'Full W1-W8 final inferential refit','n':meta['n'],'p':meta['p'],'players':meta['players'],'games':meta['games'],'recovery_P75_minus_P25_mean_mps':float(f.mean()),'recovery_P75_minus_P25_median_mps':float(np.median(f)),'recovery_P75_minus_P25_ci_low':float(np.quantile(f,.025)),'recovery_P75_minus_P25_ci_high':float(np.quantile(f,.975)),'pr_recovery_contrast_gt0':float(np.mean(f>0)),'contrast_rhat':rh,'contrast_ess_bulk':eb,'player_slope_sd_mean_mps_per1SD':float(fs.mean()),'player_slope_sd_ci_low':float(np.quantile(fs,.025)),'player_slope_sd_ci_high':float(np.quantile(fs,.975)),'slope_sd_rhat':rhs,'slope_sd_ess_bulk':ebs,'student_t_nu_median':float(np.median(fn)),'nu_ci_low':float(np.quantile(fn,.025)),'nu_ci_high':float(np.quantile(fn,.975)),'nu_rhat':rhn,'nu_ess_bulk':ebn,'divergences':int(div.sum()),'runtime_seconds':float(time.time()-t)}
 pd.DataFrame([row]).to_csv(OUT/'bayesian_M6_full_W1W8_final_refit_4ch_1000_v1.0.csv',index=False)
 json.dump(meta,open(OUT/'bayesian_M6_full_W1W8_design_manifest_v1.0.json','w'),indent=2)
 # Save player slope posterior summaries for reliability/individualization work
 slope_draws=(vals['z_slope']*vals['sd_recovery_slope'][:,:,None]*meta['y_sd'])
 ps=[]
 for j,pid in enumerate(players):
  x=slope_draws[:,:,j].ravel(); ps.append({'nflId':str(pid),'posterior_mean':float(x.mean()),'posterior_sd':float(x.std(ddof=1)),'ci_low':float(np.quantile(x,.025)),'ci_high':float(np.quantile(x,.975)),'pr_gt0':float(np.mean(x>0))})
 pd.DataFrame(ps).to_csv(OUT/'bayesian_M6_full_W1W8_player_recovery_slopes_v1.0.csv',index=False)
 print(json.dumps(row,indent=2)); return row
if __name__=='__main__': run()
