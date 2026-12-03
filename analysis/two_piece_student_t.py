'Two-piece Student-t likelihood sensitivity analysis with the same mean structure.'
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import argparse, hashlib, json, zipfile, sys, platform, importlib.metadata as im
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer
KEY=['gameId','current_playId','nflId']
SI=.9144
BASE=['context_down','context_yardsToGo','context_absoluteYardlineNumber','clock_s','previous_delta_v_0_1s','recent3_mean_delta_v_0_1s','prior_observed_rush_count_game','n_intervening_defensive_snaps_same_drive']
EXTRA=['defense_score_diff','days_since_previous_game','previous_team_game_defensive_snaps','defensive_snaps_7d','defensive_snaps_14d','m5_kin_tau1200_mean_dv','m5_active_lambda32_state']
CONTROLS=BASE+EXTRA+['elapsed_between_s']
JOBS=[(s,k,lo,hi) for s,end in [(2021,8),(2022,9)] for k,lo,hi in [('full',1,end),('early',1,4),('late',5,8)]]
SEED=20261201
PRODUCTION_DRAWS=2000
PRODUCTION_TUNE=2000

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def write_json(p,o):p.write_text(json.dumps(o,indent=2,allow_nan=False,default=lambda v: v.item() if isinstance(v,np.generic) else str(v)),encoding='utf-8')
def check_zip(p):
    with zipfile.ZipFile(p) as z:
        require(z.testzip() is None,'Corrupt ZIP '+p.name)
        m=pd.read_csv(z.open('Output_SHA256.csv'))
        require(all(sha(z.read(r.file))==r.sha256 for r in m.itertuples()),'Member SHA mismatch '+p.name)
        return len(m)

def load(base):
    paths=[base/'Phase1K_Data_Freeze.zip',base/'Phase2B2_Local_Verified.zip']
    manifest=json.loads((base/'Input_SHA256.json').read_text(encoding='utf-8'))
    for p in paths: require(sha(p.read_bytes())==manifest[p.name],'Source ZIP SHA mismatch '+p.name)
    checks=sum(check_zip(p) for p in paths)
    with zipfile.ZipFile(paths[1]) as z:
        src=pd.read_csv(z.open('Source_SHA256.csv'));require(src.set_index('file').loc[paths[0].name,'sha256']==manifest[paths[0].name],'B2 source mismatch')
        c=pd.read_csv(z.open('Reconstructed_2021_Controls_raw.csv')); parity=pd.read_csv(z.open('Development_Parity.csv'));require(len(parity)==9 and parity.mismatch.eq(0).all(),'Prior parity not passed')
    out={}
    with zipfile.ZipFile(paths[0]) as z:
        for s,n in [(2021,12086),(2022,13705)]:
            d=pd.read_csv(z.open(f'Primary_{s}_native.csv'),low_memory=False)
            require(len(d)==n and not d.duplicated(KEY).any() and d[KEY].notna().all().all(),'Invalid cohort')
            if s==2021:
                require(len(c)==n and not c.duplicated(KEY).any(),'Invalid 2021 controls')
                d=d.merge(c[KEY+EXTRA],on=KEY,how='left',validate='one_to_one',indicator=True); require(d._merge.eq('both').all(),'Unmatched controls');d=d.drop(columns='_merge')
            clock=d.context_gameClock.astype(str).str.extract(r'^(\d+):(\d{1,2})$').astype(float)
            d['clock_s']=clock[0]*60+clock[1]
            for col in BASE+EXTRA+['elapsed_opportunity_s','target_delta_v_0_1s']:d[col]=pd.to_numeric(d[col],errors='raise')
            require(np.isfinite(d[BASE+['elapsed_opportunity_s','target_delta_v_0_1s']]).all().all(),'Nonfinite core values')
            require(d.elapsed_opportunity_s.gt(0).all() and d.officialPosition.isin(['DE','OLB']).all(),'Invalid interval or position')
            require(not np.isinf(d[EXTRA]).any().any(),'Infinite control')
            out[s]=d
    return out,checks

def prep(d,lo,hi):
    # Full model: season centering; split model: independently center within each half.
    a=d.loc[d.current_week.between(lo,hi)].copy().sort_values(KEY).reset_index(drop=True)
    a['elapsed_between_s']=a.groupby('nflId').elapsed_opportunity_s.transform('mean')
    rw=a.elapsed_opportunity_s.to_numpy()-a.elapsed_between_s.to_numpy()
    # A constant physical scale across fits, rather than comparing sample-specific SD slopes.
    # Scale by 60s; prior SD is specified in physical m/s per 60s. Spline basis is residualized against linear term.
    x=rw/60.;Q=np.column_stack([np.ones(len(a)),x]);st=SplineTransformer(n_knots=4,degree=3,knots='quantile',extrapolation='linear',include_bias=False)
    B=st.fit_transform(rw[:,None]);coef=np.linalg.lstsq(Q,B,rcond=None)[0];Br=B-Q@coef;_,sv,vt=np.linalg.svd(Br,full_matrices=False);rank=int((sv>sv[0]*1e-8).sum()); V=vt[:rank].T
    mats=[];names=[];imp=[]
    for col in CONTROLS:
        v=a[col]; med=float(v.median());require(np.isfinite(med),'No observed control '+col)
        u=v.fillna(med).to_numpy(float);mu=u.mean();sd=u.std(ddof=1)
        require(np.isfinite(sd) and sd>0,'Constant control '+col);mats.append((u-mu)/sd);names.append(col);imp.append(dict(feature=col,missing=int(v.isna().sum()),median=med,mean=float(mu),sd=float(sd)))
    mats.extend([a.officialPosition.eq('OLB').to_numpy(float),x]);names.extend(['position_OLB','within_60s'])
    mats.extend((Br@V).T);names.extend([f'nonlinear_{j+1}' for j in range(rank)])
    X=np.column_stack(mats); y=a.target_delta_v_0_1s.to_numpy()*SI; ym=float(y.mean());ys=float(y.std(ddof=1)); yz=(y-ym)/ys
    pi,players=pd.factorize(a.nflId,sort=True);gi,games=pd.factorize(a.gameId,sort=True);counts=np.bincount(pi)
    require(np.isfinite(X).all() and np.linalg.matrix_rank(X)==X.shape[1],'Design nonfinite or rank deficient')
    def contrast(l,h):
        rr=np.array([l,h]);q=np.column_stack([np.ones(2),rr/60]);br=(st.transform(rr[:,None])-q@coef)@V
        v=np.zeros(len(names));v[names.index('within_60s')]=(h-l)/60
        v[-rank:]=br[1]-br[0];return v
    p25,p75=np.quantile(rw,[.25,.75]);require(rw.min()<=-30 and rw.max()>=30,'Common contrast outside observed range')
    meta=dict(n=len(a),players=len(players),games=len(games),weeks=[lo,hi],p=X.shape[1],rank=int(np.linalg.matrix_rank(X)),y_mean_m_s=ym,y_sd_m_s=ys,within_mean_s=float(rw.mean()),within_p25=float(p25),within_p75=float(p75),within_min=float(rw.min()),within_max=float(rw.max()),fraction_below_minus30=float((rw<=-30).mean()),fraction_above_plus30=float((rw>=30).mean()),spline_rank=rank,imputation=imp,feature_names=names)
    return dict(X=X,y=yz,x=x,pi=pi,gi=gi,players=np.asarray(players),games=np.asarray(games),counts=counts,contrast=contrast(-30,30),iqr_contrast=contrast(p25,p75),meta=meta)

def preflight(base,out):
    data,checks=load(base); rows=[]; metadata={}; designs={}
    for s,k,lo,hi in JOBS:
        name=f'{s}_{k}'; v=prep(data[s],lo,hi);designs[name]=v;metadata[name]=v['meta'];rows.append(dict(model=name,**{k:v['meta'][k] for k in ['n','players','games','p','rank','within_p25','within_p75','fraction_below_minus30','fraction_above_plus30']}))
    elig=[]
    for s in data:
        a,b=designs[f'{s}_early'],designs[f'{s}_late'];n1=dict(zip(a['players'],a['counts']));n2=dict(zip(b['players'],b['counts']));ids=sorted(p for p in set(n1)&set(n2) if n1[p]>=20 and n2[p]>=20);elig.append(dict(season=s,eligible_players=len(ids),n_early=sum(n1[p] for p in ids),n_late=sum(n2[p] for p in ids)))
    pd.DataFrame(rows).to_csv(out/'Design_Preflight.csv',index=False);pd.DataFrame(elig).to_csv(out/'Reliability_Eligibility.csv',index=False);write_json(out/'Design_Metadata.json',metadata)
    write_json(out/'Preflight_QA.json',dict(status='PASS_DESIGN_ONLY',source_member_hash_checks=checks,models=len(rows),eligible=elig,versions={k:im.version(k) for k in ['numpy','pandas','scikit-learn','scipy']},limits='No posterior sampling or convergence certification at preflight. Harmonized post-hoc model; 2021 and 2022 workload sources differ.'))
    return designs

def summarize(x):
    a=np.asarray(x).ravel();return dict(mean=float(a.mean()),median=float(np.median(a)),sd=float(a.std(ddof=1)),lo=float(np.quantile(a,.025)),hi=float(np.quantile(a,.975)),pr_gt0=float((a>0).mean()))
def fit(v,name,out,draws,tune,chains,prior,seed):
    import pymc as pm
    import arviz as az
    import pytensor.tensor as pt
    X,y,x,pi,gi=[v[k] for k in ['X','y','x','pi','gi']];m=v['meta'];ys=m['y_sd_m_s'];ym=m['y_mean_m_s'];n=len(y);coords={'feature':m['feature_names'],'player':v['players'].astype(str),'game':v['games'].astype(str)}
    with pm.Model(coords=coords) as model:
        a=pm.Normal('intercept',0,.5); beta=pm.Normal('beta',0,.35,dims='feature');sp=pm.HalfNormal('sd_player',.5);zp=pm.Normal('z_player',0,1,dims='player');sg=pm.HalfNormal('sd_game',.35);zg=pm.Normal('z_game',0,1,dims='game');ss=pm.HalfNormal('sd_slope',prior/ys);zs=pm.Normal('z_slope',0,1,dims='player');sig=pm.HalfNormal('sigma',1);nu=pm.Deterministic('nu',pm.Exponential('nu_minus2',.1)+2)
        mu=a+pm.math.dot(X,beta)+sp*zp[pi]+sg*zg[gi]+ss*zs[pi]*x
        # Mean-centered two-piece t. Position-specific geometric scale and log right/left asymmetry.
        pos=X[:,m['feature_names'].index('position_OLB')]
        ls=pm.Normal('log_sigma_olb',0,.35)
        kd=pm.Normal('skew_de',0,.35); ko=pm.Normal('skew_olb',0,.35)
        base_scale=sig*pt.exp(ls*pos); k=kd*(1-pos)+ko*pos
        left=base_scale*pt.exp(-k); right=base_scale*pt.exp(k)
        log_c=pt.gammaln((nu+1)/2)-pt.gammaln(nu/2)-.5*pt.log(nu*np.pi)
        abs_t=2*pt.exp(log_c)*nu/(nu-1)
        mode=mu-abs_t*(right-left)
        r=y-mode; scale=pt.switch(pt.lt(r,0),left,right)
        log_density=np.log(2.)-pt.log(left+right)+log_c-((nu+1)/2)*pt.log1p((r/scale)**2/nu)
        pm.Potential('obs_log_density',pt.sum(log_density))
        trace=pm.sample(draws=draws,tune=tune,chains=chains,cores=2,nuts_sampler="nutpie",nuts_sampler_kwargs={"backend":"numba","cores":2},target_accept=.95,random_seed=seed,return_inferencedata=True,progressbar=True)
    p=trace.posterior; b=p.beta.values; dev=p.z_slope.values*p.sd_slope.values[:,:,None]*ys
    fixed=(b@v['contrast'])*ys; total=dev+fixed[:,:,None]; iqr=(b@v['iqr_contrast'])*ys
    effects=pd.DataFrame([dict(model=name,prior_sd=prior,term=t,**summarize(w)) for t,w in [('common_minus30_to_plus30_m_s',fixed),('sample_IQR_m_s',iqr),('random_slope_sd_per60_m_s',p.sd_slope.values*ys)]])
    effects.to_csv(out/f'{name}_Effects.csv',index=False)
    diag=az.summary(trace,var_names=['intercept','beta','sd_player','sd_game','sd_slope','sigma','nu','log_sigma_olb','skew_de','skew_olb','z_player','z_game','z_slope'],kind='diagnostics',round_to='none');diag.to_csv(out/f'{name}_Diagnostics.csv')
    az.summary(trace,var_names=['intercept','beta','sd_player','sd_game','sd_slope','sigma','nu','log_sigma_olb','skew_de','skew_olb'],kind='all',round_to='none').to_csv(out/f'{name}_Parameters.csv')
    # Derived contrast diagnostic, not only component parameter diagnostics.
    der=az.from_dict(posterior={'common_contrast':fixed,'iqr_contrast':iqr,'slope_sd_si':p.sd_slope.values*ys});dd=az.summary(der,kind='diagnostics',round_to='none');dd.to_csv(out/f'{name}_Derived_Diagnostics.csv')
    all_diag=pd.concat([diag,dd]);div=int(trace.sample_stats.diverging.values.sum());rh=float(all_diag.r_hat.max());ess=float(all_diag.ess_bulk.min());tail=float(all_diag.ess_tail.min());ok=bool(np.isfinite(all_diag[['r_hat','ess_bulk','ess_tail']]).all().all() and rh<=1.01 and ess>=400 and tail>=400 and div==0)
    pd.DataFrame([dict(nflId=int(pid),n_obs=int(v['counts'][i]),**{f'deviation_{k}':val for k,val in summarize(dev[:,:,i]).items()},**{f'total_{k}':val for k,val in summarize(total[:,:,i]).items()}) for i,pid in enumerate(v['players'])]).to_csv(out/f'{name}_Player_Slopes.csv',index=False)
    np.savez_compressed(out/f'{name}_Slope_Draws.npz',nflId=v['players'],deviation=dev,total=total,fixed=fixed,iqr=iqr)
    # Posterior predictive checks on full cohort: 400 evenly spaced posterior draws.
    rng=np.random.default_rng(seed+77); flat=lambda k:p[k].values.reshape((-1,)+p[k].values.shape[2:]);idx=np.linspace(0,chains*draws-1,min(400,chains*draws),dtype=int);pp=[]
    def stats(a):return [float(a.mean()),float(a.std(ddof=1)),*np.quantile(a,[.025,.5,.975]).tolist()]
    from scipy.stats import skew
    from scipy.special import gammaln
    observed=y*ys+ym
    masks={'all':np.ones(n,dtype=bool),'DE':X[:,m['feature_names'].index('position_OLB')]==0,'OLB':X[:,m['feature_names'].index('position_OLB')]==1}
    def shape(a):return np.array([*stats(a),float(skew(a,bias=False)),float(a.mean()-np.median(a))])
    def shape_res(a):return np.array([float(a.mean()),float(np.std(a,ddof=1)),float(skew(a,bias=False)),*np.quantile(a,[.025,.5,.975]).tolist()])
    obs_by={g:shape(observed[mask]) for g,mask in masks.items()}
    rep_by={g:[] for g in masks}; residual_obs={g:[] for g in masks};residual_rep={g:[] for g in masks}
    for j in idx:
        mu=flat('intercept')[j]+X@flat('beta')[j]+flat('sd_player')[j]*flat('z_player')[j,pi]+flat('sd_game')[j]*flat('z_game')[j,gi]+flat('sd_slope')[j]*flat('z_slope')[j,pi]*x
        pos=masks['OLB'].astype(float);nu_j=flat('nu')[j]
        sigma_j=flat('sigma')[j]*np.exp(flat('log_sigma_olb')[j]*pos)
        k=flat('skew_de')[j]*(1-pos)+flat('skew_olb')[j]*pos
        left=np.exp(-k);right=np.exp(k)
        abs_t=2*np.exp(gammaln((nu_j+1)/2)-gammaln(nu_j/2)-.5*np.log(nu_j*np.pi))*nu_j/(nu_j-1)
        magnitude=np.abs(rng.standard_t(nu_j,n))
        rep_res=np.where(rng.random(n)<left/(left+right),-left*magnitude,right*magnitude)-abs_t*(right-left)
        yy=(mu+sigma_j*rep_res)*ys+ym;pp.append(stats(yy))
        obs_res=(y-mu)/sigma_j
        for g,mask in masks.items():
            rep_by[g].append(shape(yy[mask]));residual_obs[g].append(shape_res(obs_res[mask]));residual_rep[g].append(shape_res(rep_res[mask]))
    rows=[]; residual_rows=[]
    for g,mask in masks.items():
        r=np.asarray(rep_by[g]);o=obs_by[g]
        for i,stat in enumerate(['mean','sd','q025','median','q975','skewness','mean_minus_median']):
            vv=r[:,i];q=np.quantile(vv,[.025,.975]);rows.append(dict(group=g,n=int(mask.sum()),statistic=stat,observed=o[i],rep_mean=vv.mean(),rep_lo=q[0],rep_hi=q[1],p_rep_ge_obs=(vv>=o[i]).mean(),outside_95=bool(o[i]<q[0] or o[i]>q[1])))
        a=np.asarray(residual_obs[g]);b=np.asarray(residual_rep[g]);diff=b-a
        for i,stat in enumerate(['mean','sd','skewness','q025','median','q975']):
            vv=diff[:,i];q=np.quantile(vv,[.025,.975]);residual_rows.append(dict(group=g,n=int(mask.sum()),statistic=stat,obs_mean=a[:,i].mean(),rep_mean=b[:,i].mean(),rep_minus_obs_mean=vv.mean(),diff_lo=q[0],diff_hi=q[1],p_rep_ge_obs=(vv>=0).mean()))
    pd.DataFrame(rows).to_csv(out/f'{name}_PPC_by_Position.csv',index=False)
    pd.DataFrame(residual_rows).to_csv(out/f'{name}_PPC_Residuals.csv',index=False)
    pd.DataFrame([dict(statistic=k,observed=o,**summarize(np.array(pp)[:,i])) for i,(k,o) in enumerate(zip(['mean','sd','q025','median','q975'],stats(y*ys+ym))) ]).to_csv(out/f'{name}_PPC.csv',index=False)
    write_json(out/f'{name}_QA.json',dict(model=name,chains=chains,draws=draws,tune=tune,prior_sd=prior,divergences=div,max_rhat=rh if np.isfinite(rh) else None,min_bulk_ess=ess if np.isfinite(ess) else None,min_tail_ess=tail if np.isfinite(tail) else None,convergence_pass=ok,versions={k:im.version(k) for k in ['pymc','arviz','numpy','pandas','scikit-learn','scipy']}))
    trace.to_netcdf(out/f'{name}_Posterior.nc')
    return ok

def reliability(out,s):
    a=pd.read_csv(out/f'{s}_early_Player_Slopes.csv');b=pd.read_csv(out/f'{s}_late_Player_Slopes.csv');j=a.merge(b,on='nflId',suffixes=('_early','_late'),validate='one_to_one');j=j[(j.n_obs_early>=20)&(j.n_obs_late>=20)].copy();j.to_csv(out/f'{s}_Reliability_Pairs.csv',index=False)
    def measures(x,y):
        n=len(x); z=np.column_stack([x,y]); r=np.corrcoef(x,y)[0,1]; row=z.mean(1); col=z.mean(0); msr=2*np.var(row,ddof=1); mse=np.square(z-row[:,None]-col[None,:]+z.mean()).sum()/(n-1); icc=(msr-mse)/(msr+mse); sign=(np.sign(x)==np.sign(y)).mean();return np.array([r,icc,sign])
    rng=np.random.default_rng(SEED+s);rows=[]
    for typ in ['deviation','total']:
        x=j[f'{typ}_mean_early'].to_numpy();y=j[f'{typ}_mean_late'].to_numpy();n=len(x);m=measures(x,y);bt=[]
        for i in range(2000):
            ii=rng.integers(0,n,n);bt.append(measures(x[ii],y[ii]))
        bt=np.array(bt);require(np.isfinite(bt).all(),'Undefined bootstrap reliability');
        for i,k in enumerate(['Pearson_r','ICC3_1_consistency','sign_concordance']):rows.append(dict(season=s,contrast_type=typ,n_players=n,metric=k,estimate=m[i],ci_low=np.quantile(bt[:,i],.025),ci_high=np.quantile(bt[:,i],.975)))
    pd.DataFrame(rows).to_csv(out/f'{s}_Reliability.csv',index=False)

# Production controller: same model, priors, preprocessing and seeds as the frozen plan.
import time, datetime, shutil, tempfile
INPUT_ARCHIVE_SHA = "f64368ddcbd3bbcd7449d05776269f8fd9ea248597b436793f13a41a0fca64c2"

def prepare_sources(input_zip, work):
    require(sha(input_zip.read_bytes())==INPUT_ARCHIVE_SHA,'Original input archive SHA mismatch')
    dest=work/'Inputs';dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(input_zip) as z:
        require(z.testzip() is None,'Input archive CRC failure')
        manifest=json.loads(z.read('Input_SHA256.json'))
        for name in ['Input_SHA256.json','Phase1K_Data_Freeze.zip','Phase2B2_Local_Verified.zip']:
            data=z.read(name);p=dest/name
            if name in manifest: require(sha(data)==manifest[name],'Source SHA mismatch: '+name)
            if p.exists(): require(sha(p.read_bytes())==sha(data),'Existing source differs: '+str(p))
            else: p.write_bytes(data)
    return dest

def package(out):
    script=Path(__file__).read_bytes(); (out/'two_piece_student_t.py').write_bytes(script)
    local=[dict(file=p.name,sha256=sha(p.read_bytes())) for p in sorted(out.iterdir()) if p.is_file() and p.suffix in ('.nc','.npz')]
    pd.DataFrame(local,columns=['file','sha256']).to_csv(out/'Local_Posterior_SHA256.csv',index=False)
    summary=[p for p in sorted(out.iterdir()) if p.is_file() and p.suffix not in ('.nc','.npz') and p.name!='Output_SHA256.csv']
    pd.DataFrame([dict(file=p.name,sha256=sha(p.read_bytes())) for p in summary]).to_csv(out/'Output_SHA256.csv',index=False)
    dest=out.with_suffix('.zip');require(not dest.exists(),'Output archive exists')
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix not in ('.nc','.npz'): z.write(p,p.name)
    require(check_zip(dest)==len(summary),'Output verification failed')
    return dest

def valid_checkpoint(out,name):
    try:
        qa=json.loads((out/f'{name}_QA.json').read_text(encoding='utf-8'))
        status=json.loads((out/'Run_Status.json').read_text(encoding='utf-8'))
        cfg=json.loads((out/'Execution_Config.json').read_text(encoding='utf-8'))
        if cfg.get('likelihood')!='mean-centered two-piece Student-t, position-specific scale and asymmetry': return False
        if (out/'two_piece_student_t.py').read_bytes()!=Path(__file__).read_bytes(): return False
        if not (qa['convergence_pass'] and qa['chains']==4 and qa['draws']==PRODUCTION_DRAWS and qa['tune']==PRODUCTION_TUNE and status['status'] in ('CONVERGED','PASS_DIAGNOSTICS_PENDING_INDEPENDENT_REVIEW')): return False
        for mn in ['Output_SHA256.csv','Local_Posterior_SHA256.csv']:
            m=pd.read_csv(out/mn);require(len(m)>0,'Empty checkpoint manifest')
            require(all(sha((out/r.file).read_bytes())==r.sha256 for r in m.itertuples()),'Checkpoint SHA mismatch')
        require((out/f'{name}_Posterior.nc').is_file() and (out/f'{name}_Slope_Draws.npz').is_file(),'Missing local draws')
        check_zip(out.with_suffix('.zip'))
        return True
    except (OSError,ValueError,RuntimeError,KeyError,zipfile.BadZipFile): return False

def main():
    specs=[(f'{s}_{k}',.1) for s,k,_,_ in JOBS]+[(f'{s}_full',p) for s in (2021,2022) for p in (.05,.2)]
    names=[k if p==.1 else f'{k}_prior{p}' for k,p in specs]
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--work',type=Path,required=True);ap.add_argument('--job',choices=names,default='2021_full');ap.add_argument('--preflight-only',action='store_true');ap.add_argument('--retry',action='store_true');args=ap.parse_args()
    work=args.work.resolve();work.mkdir(parents=True,exist_ok=True);sources=prepare_sources(args.input.resolve(),work)
    if args.preflight_only:
        out=Path(tempfile.mkdtemp(prefix='Preflight_',dir=work));preflight(sources,out);print('PREFLIGHT PASS',out,flush=True);return
    import pymc,arviz,nutpie,numba
    require(pymc.__version__=='5.25.1' and arviz.__version__=='0.22.0','PyMC/ArviZ versions differ from the recorded analysis environment')
    i=names.index(args.job);k,prior=specs[i];name=args.job
    jobdir=work/name;jobdir.mkdir(exist_ok=True)
    attempts=sorted(p for p in jobdir.iterdir() if p.is_dir() and p.name.startswith('attempt_'))
    for p in reversed(attempts):
        if valid_checkpoint(p,name): print('CHECKPOINT VERIFIED; no repeat fit. Output archive:',p.with_suffix('.zip'),flush=True);return
    if attempts and not args.retry: raise RuntimeError('Previous attempt exists without verified convergence. Preserve it; inspect logs before using --retry.')
    out=Path(tempfile.mkdtemp(prefix='attempt_',dir=jobdir));t0=time.perf_counter();ds=preflight(sources,out)
    write_json(out/'Execution_Config.json',dict(job=name,draws=PRODUCTION_DRAWS,tune=PRODUCTION_TUNE,chains=4,cores=2,seed=SEED+i,prior_sd=prior,backend='nutpie/numba',likelihood='mean-centered two-piece Student-t, position-specific scale and asymmetry',target_accept=.95,versions={m:im.version(m) for m in ['pymc','arviz','nutpie','numba','numpy','pandas','scipy','scikit-learn','h5netcdf']},source_archive_sha256=INPUT_ARCHIVE_SHA))
    print('PRODUCTION SAMPLING',name,'Output:',out,flush=True)
    t_fit=time.perf_counter();ok=fit(ds[k],name,out,PRODUCTION_DRAWS,PRODUCTION_TUNE,4,prior,SEED+i)
    write_json(out/'Timing.json',dict(fit_and_diagnostics_seconds=time.perf_counter()-t_fit,total_before_packaging_seconds=time.perf_counter()-t0))
    write_json(out/'Run_Status.json',dict(status='CONVERGED' if ok else 'CONVERGENCE_CRITERIA_NOT_MET',job=name,convergence_pass=ok,limits='Post-hoc likelihood sensitivity: same mean structure and existing priors; new Normal(0,0.35) priors on log scale ratio and two skew parameters. Posterior predictive checks and conditional residual assessment complement convergence diagnostics. Posterior draws are retained separately.'))
    dest=package(out);print('Output archive:',dest,flush=True);print('CONVERGENCE PASS:',ok,flush=True)
if __name__=='__main__':main()
