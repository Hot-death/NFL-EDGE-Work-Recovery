'Common-control association analysis.'
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[v]='1'
import argparse, hashlib, json, zipfile, sys, platform
from pathlib import Path
import numpy as np, pandas as pd, scipy
from scipy.linalg import qr, solve_triangular
from scipy.stats import norm
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups, cov_cluster
import statsmodels
SI=0.9144
KEY=['gameId','current_playId','nflId']
CONTROLS=['context_down','context_yardsToGo','context_absoluteYardlineNumber','clock_s','previous_delta_v_0_1s','recent3_mean_delta_v_0_1s','prior_observed_rush_count_game','n_intervening_defensive_snaps_same_drive']
EXPECTED='0641fff6135e9e5d222d3c3bdeba9289aa40f08a5805af3a74c4d0e7cd9a4e49'
def sha(b): return hashlib.sha256(b).hexdigest()
def require(x,msg):
    if not x: raise RuntimeError(msg)
def read(base):
    p=base/'Phase1K_Data_Freeze.zip'; require(sha(p.read_bytes())==EXPECTED,'Frozen source ZIP SHA mismatch')
    with zipfile.ZipFile(p) as z:
        m=pd.read_csv(z.open('Output_SHA256.csv'))
        require(all(sha(z.read(r.file))==r.sha256 for r in m.itertuples()),'Source member hash mismatch')
        out=[]
        for s,n in [(2021,12086),(2022,13705)]:
            d=pd.read_csv(z.open(f'Primary_{s}_native.csv'),low_memory=False)
            require(len(d)==n and not d.duplicated(KEY).any(),'Unexpected cohort')
            d['season']=s
            clock=d.context_gameClock.astype(str).str.extract(r'^(\d+):(\d{1,2})$').astype(float)
            d['clock_s']=60*clock[0]+clock[1]
            d['position_OLB']=d.officialPosition.eq('OLB').astype(float)
            for c in CONTROLS+['elapsed_opportunity_s','target_delta_v_0_1s']:
                d[c]=pd.to_numeric(d[c],errors='raise');require(np.isfinite(d[c]).all(),f'Nonfinite {s} {c}')
            require(d.elapsed_opportunity_s.gt(0).all(),'Invalid elapsed time')
            d['elapsed_between_s']=d.groupby('nflId').elapsed_opportunity_s.transform('mean')
            d['elapsed_within_s']=d.elapsed_opportunity_s-d.elapsed_between_s
            d['elapsed_60s']=d.elapsed_within_s/60
            d['target_m_s']=d.target_delta_v_0_1s*SI
            out.append(d)
    return pd.concat(out,ignore_index=True),len(m)
def fit(d,label,interaction=False):
    pooled=d.season.nunique()>1
    # Separate season models: player mean is exactly absorbed by player FE.
    # Pooled models: same player FE across seasons, game FE absorb season main effect.
    X=pd.DataFrame({'intercept':np.ones(len(d)), 'elapsed_60s':d.elapsed_60s.to_numpy()})
    if interaction: X['elapsed_60s_x_2022']=d.elapsed_60s.to_numpy()*(d.season.to_numpy()==2022)
    controls=CONTROLS+['position_OLB']+(['elapsed_between_s'] if pooled else [])
    for c in controls:
        x=d[c].to_numpy(float); sd=x.std(); X[c]=(x-x.mean())/sd if sd>0 else 0.0
    for c in ['nflId','gameId']:
        X=pd.concat([X,pd.get_dummies(d[c].astype(str).reset_index(drop=True),prefix=c,drop_first=True,dtype=float)],axis=1)
    a=X.to_numpy(float); y=d.target_m_s.to_numpy(float)
    q,r,piv=qr(a,mode='economic',pivoting=True,check_finite=True)
    tol=max(a.shape)*np.finfo(float).eps*abs(r[0,0]); rank=int((np.abs(np.diag(r))>tol).sum()); keep=np.sort(piv[:rank]); dropped=[X.columns[i] for i in sorted(set(range(a.shape[1]))-set(keep))]
    # Fail rather than silently dropping any non-redundant exposure or context control.
    require('elapsed_60s' not in dropped and 'elapsed_60s_x_2022' not in dropped,'Exposure aliased')
    a=a[:,keep]; names=X.columns[keep].tolist()
    del q,r,X
    m=sm.OLS(y,a).fit(method='qr'); residual=y-a@m.params
    # Recompute OLS coefficients separately using scipy QR.
    q,r=qr(a,mode='economic'); b2=solve_triangular(r,q.T@y); require(np.allclose(b2,m.params,atol=1e-9,rtol=1e-9),'OLS solver disagreement')
    pids=pd.factorize(d.nflId)[0]; gids=pd.factorize(d.gameId)[0]
    cov2,covp,covg=cov_cluster_2groups(m,pids,gids,use_correction=True)
    # Independent cluster-score check for each linear contrast, including pooled interaction.
    def one(term,cvec,kind,cov):
        est=float(cvec@m.params); var=float(cvec@cov@cvec); require(var>0,f'Nonpositive variance {label} {term} {kind}')
        se=np.sqrt(var); infl=residual*(q@solve_triangular(r.T,cvec,lower=True))
        def meat(g):
            g=pd.factorize(g)[0]; n=len(g); k=len(np.unique(g)); return (k/(k-1))*((n-1)/(n-rank))*np.square(np.bincount(g,weights=infl)).sum()
        inter=pd.MultiIndex.from_arrays([pids,gids]); v2=meat(pids)+meat(gids)-meat(inter) if kind=='player_game' else meat(pids) if kind=='player' else meat(gids)
        require(np.isclose(var,v2,rtol=1e-8,atol=1e-12),f'Cluster covariance disagreement {label} {term} {kind}')
        return {'model':label,'term':term,'cluster':kind,'n':len(d),'players':d.nflId.nunique(),'games':d.gameId.nunique(),'rank':rank,'estimate_per_60s_m_s':est,'se':se,'ci_low':est-1.96*se,'ci_high':est+1.96*se,'p_normal':2*norm.sf(abs(est/se)),'independent_variance_abs_diff':abs(var-v2)}
    c=np.zeros(rank);c[names.index('elapsed_60s')]=1
    terms={'elapsed_60s' if not interaction else '2021_slope':c}
    if interaction:
        diff=np.zeros(rank);diff[names.index('elapsed_60s_x_2022')]=1;terms.update({'2022_slope':c+diff,'2022_minus_2021':diff})
    rows=[one(t,v,k,cv) for t,v in terms.items() for k,cv in [('player_game',cov2),('player',covp),('game',covg)]]
    coefs=pd.DataFrame({'model':label,'term':names,'estimate':m.params})
    diag={'model':label,'rank':rank,'columns_before_rank_check':rank+len(dropped),'dropped_aliases':dropped,'max_solver_difference':float(np.max(np.abs(b2-m.params))),'n':len(d),'r2':float(m.rsquared)}
    return rows,coefs,diag

def main(base):
    out=base/'Phase2B_Common_Association'; dest=base/'Phase2B_Common_Association.zip'
    require(not out.exists() and not dest.exists(),'Output exists; use a new work directory or back it up')
    d,n_hash=read(base);out.mkdir()
    results=[]; coefs=[]; diags=[]; scales=[]
    groups=[('2021',d[d.season==2021],False),('2022',d[d.season==2022],False),('pooled_common',d,False),('pooled_interaction',d,True)]
    for label,g,it in groups:
        print('Fitting',label,flush=True); rows,coef,diag=fit(g,label,it);results+=rows;coefs.append(coef);diags.append(diag)
        iqr=float(g.elapsed_within_s.quantile(.75)-g.elapsed_within_s.quantile(.25))
        for row in rows:
            if row['cluster']!='player_game':continue
            for tag,seconds in [('30s',30),('60s',60),('80s',80),('historical_common_85.55s',85.55)]+([('sample_IQR',iqr)] if not it else []):
                scales.append({'model':label,'term':row['term'],'scale':tag,'seconds':seconds,'estimate_m_s':row['estimate_per_60s_m_s']*seconds/60,'ci_low':row['ci_low']*seconds/60,'ci_high':row['ci_high']*seconds/60})
    pd.DataFrame(results).to_csv(out/'Clustered_Effects.csv',index=False);pd.DataFrame(scales).to_csv(out/'Common_Scale_Contrasts.csv',index=False);pd.concat(coefs,ignore_index=True).to_csv(out/'Coefficients.csv',index=False)
    qa={'status':'PASS_COMMON_CONTROL_ASSOCIATION_NOT_HISTORICAL_FULL_MODEL','frozen_sha256':EXPECTED,'source_hash_checks':n_hash,'controls':CONTROLS+['position_OLB (when estimable)'],'models':diags,'units':'SI outcome converted once from yards/s','omitted_historical_controls':['defense_score_diff','days_since_previous_game','previous_team_game_defensive_snaps','defensive_snaps_7d','defensive_snaps_14d','m5_kin_tau1200_mean_dv','m5_active_lambda32_state'],'limits':'Post-hoc common-control analysis; full historical model requires additional 2021 reconstruction. Association not causal. Full-season centering is inference-only. Two-way cluster normal approximation, finite-sample correction; no individual response claims.','versions':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'statsmodels':statsmodels.__version__}}
    (out/'QA.json').write_text(json.dumps(qa,indent=2),encoding='utf-8');(out/'common_association.py').write_bytes(Path(__file__).read_bytes())
    pd.DataFrame([(p.name,sha(p.read_bytes())) for p in sorted(out.iterdir())],columns=['file','sha256']).to_csv(out/'Output_SHA256.csv',index=False)
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):z.write(p,p.name)
    print('PASS',dest)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--base',type=Path,required=True);main(a.parse_args().base)
