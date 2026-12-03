'Season-specific and pooled full-control associations, with reconstructed 2021 covariates.'
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import argparse, hashlib, json, zipfile, sys
from pathlib import Path
import numpy as np,pandas as pd
import common_association as common
KEY=common.KEY
EXTRA=['defense_score_diff','days_since_previous_game','previous_team_game_defensive_snaps','defensive_snaps_7d','defensive_snaps_14d','m5_kin_tau1200_mean_dv','m5_active_lambda32_state']
FILES=['Phase1K_Data_Freeze.zip','Phase1C_Data_Audit.zip','Phase1D_Measurement_Audit.zip','Phase2B_2021_Source_Extract.zip']
def require(x,msg):
    if not x: raise RuntimeError(msg)
def read(z,n):return pd.read_csv(z.open(n),low_memory=False)
def sha(b):return hashlib.sha256(b).hexdigest()
def eq(a,b):return np.isclose(a,b,rtol=1e-10,atol=1e-10,equal_nan=True)
def main(base):
    out=base/'Phase2B2_Full_Association'; dest=base/'Phase2B2_Full_Association.zip';require(not out.exists() and not dest.exists(),'Output exists')
    expected=['945907fe02c449bccfe156c7d9fa92f6b736b4d6c5c294f31af039b026f3cca0','fef86dcf464e8a1b59671f315f1c7b570869442233a7d462e2afbf1322fcaeb0','43cf80919381092dade2c848de375a822425f98a327ad60a2d68ad683ba97e55']
    for f,h in zip(FILES[1:],expected): require(sha((base/f).read_bytes())==h,'Input ZIP SHA mismatch: '+f)
    d,_=common.read(base); a=d[d.season==2021].copy(); b=d[d.season==2022].copy()
    with zipfile.ZipFile(base/FILES[1]) as z:
        gate=read(z,'gate1f_analysis_ready_pairs_v1.2.csv'); dev=read(z,'stage2a_fit01a_development_master_v1.0.csv')
    with zipfile.ZipFile(base/FILES[2]) as z: ev=read(z,'gate1e_rush_outcomes_v1.1.csv')
    with zipfile.ZipFile(base/FILES[3]) as z:
        m=read(z,'Source_Manifest.csv'); src={}
        for r in m.itertuples():
            require(sha(z.read(r.output))==r.output_sha256,'Extraction hash mismatch'); t=read(z,r.output);require(len(t)==r.output_rows,'Extraction row count');src[Path(r.output).stem]=t
    # Full valid observed rush event universe. Strictly earlier times only; mixed ISO precision explicit.
    ev['t']=pd.to_datetime(ev.snap_time,format='mixed',utc=True,errors='coerce'); ev=ev[ev.delta_v_0_1s.notna()].copy();require(len(ev)==21022 and ev.t.notna().all() and not ev.duplicated(['gameId','playId','nflId']).any(),'Invalid event universe')
    ev['ts']=ev.t.astype('datetime64[ns, UTC]').astype('int64')/1e9; mp={k:(g.ts.to_numpy(),g.delta_v_0_1s.to_numpy()) for k,g in ev.groupby(['gameId','nflId'])}; ct=pd.to_datetime(a.current_snap_time,format='mixed',utc=True,errors='raise'); kin=[]
    for (ga,nf),t in zip(a[['gameId','nflId']].itertuples(index=False,name=None),ct):
        ts,y=mp[(ga,nf)];dt=t.timestamp()-ts; ok=dt>0; w=np.exp(-dt[ok]/1200);require(len(w)>0,'No prior rush');kin.append((int(ok.sum()),float(np.dot(w,y[ok])/w.sum())))
    a[['m5_kin_prior_n','m5_kin_tau1200_mean_dv']]=np.array(kin)
    # Active history: historical PBP row order preserved before filtering.
    pb=src['pbp']; part=src['participation']; keys=['old_game_id','play_id'];ap=pb.merge(part,on=keys,how='left',validate='one_to_one');active={}
    for ga,ordv,s in ap[['old_game_id','_pbp_row_order','defense_players']].itertuples(index=False,name=None):
        if pd.notna(s):
            for gs in set(str(s).split(';')):
                if gs:active.setdefault((ga,gs),[]).append(ordv)
    states=[]
    for ga,gs,cr in a[['gameId','gsis_id','current_pbp_row_order']].itertuples(index=False,name=None):
        arr=np.array(active.get((ga,gs),[]),dtype=float);pr=arr[arr<cr];states.append((len(pr),np.exp(-(cr-pr)/32).sum()))
    a[['m5_active_prior_n','m5_active_lambda32_state']]=np.array(states)
    # External game history per historical runner: roster team; earlier game dates only.
    gm=src['games'].copy();gm['gameday']=pd.to_datetime(gm.gameday,errors='raise');r=src['roster'].sort_values(['gsis_id','week','team','status']).drop_duplicates(['gsis_id','week']);r=r.rename(columns={'week':'current_week','team':'roster_team'});a=a.merge(r[['gsis_id','current_week','roster_team']],on=['gsis_id','current_week'],how='left',validate='many_to_one');a=a.drop(columns=['gameday','game_id','home_team','away_team'],errors='ignore').merge(gm[['old_game_id','game_id','gameday','home_team','away_team']].rename(columns={'old_game_id':'gameId'}),on='gameId',how='left',validate='many_to_one');require(a.gameday.notna().all(),'Unmatched game dates')
    a['defense_score_diff']=np.where(a.context_defensiveTeam.eq(a.home_team),a.context_preSnapHomeScore-a.context_preSnapVisitorScore,np.where(a.context_defensiveTeam.eq(a.away_team),a.context_preSnapVisitorScore-a.context_preSnapHomeScore,np.nan));require(a.defense_score_diff.notna().all(),'Unmatched defense team')
    tg=pd.concat([gm[['game_id','gameday','home_team']].rename(columns={'home_team':'team'}),gm[['game_id','gameday','away_team']].rename(columns={'away_team':'team'})]);hist={t:list(g.sort_values(['gameday','game_id'])[['game_id','gameday']].itertuples(index=False,name=None)) for t,g in tg.groupby('team')};br=src['players'].dropna(subset=['gsis_id']).drop_duplicates('gsis_id').set_index('gsis_id').pfr_id.to_dict();sn=src['snaps'];snapmap={(g,p):v for g,p,v in sn[['game_id','pfr_player_id','defense_snaps']].itertuples(index=False,name=None)}; ext=[]
    for gs,team,day in a[['gsis_id','roster_team','gameday']].itertuples(index=False,name=None):
        p=br.get(gs); prior=[(g,(day-t).days) for g,t in hist.get(team,[]) if t<day]; prev=prior[-1] if prior else None;ext.append((prev[1] if prev else np.nan,snapmap.get((prev[0],p),np.nan) if prev else np.nan,*[sum(float(snapmap[(g,p)]) for g,dd in prior if dd<=w and pd.notna(snapmap.get((g,p)))) for w in (7,14)]))
    a[['days_since_previous_game','previous_team_game_defensive_snaps','defensive_snaps_7d','defensive_snaps_14d']]=np.array(ext)
    cols=EXTRA+['m5_kin_prior_n','m5_active_prior_n']; j=dev[KEY+cols].merge(a[KEY+cols],on=KEY,validate='one_to_one',suffixes=('_old','_new'));require(len(j)==7890,'Dev overlap'); parity=[]
    for c in cols:
        x=j[c+'_old'];y=j[c+'_new']; ok=eq(x,y); diff=np.abs(x-y);parity.append(dict(feature=c,n=len(j),mismatch=int((~ok).sum()),max_abs_difference=float(diff.max()) if diff.notna().any() else 0))
    out.mkdir();pd.DataFrame(parity).to_csv(out/'Development_Parity.csv',index=False);print(pd.DataFrame(parity).to_string(index=False),flush=True)
    # Stop rather than silently accepting historical discordance.
    require(all(x['mismatch']==0 for x in parity),'Historical dev parity failed; inspect Development_Parity.csv')
    a[KEY+cols].to_csv(out/'Reconstructed_2021_Controls_raw.csv',index=False)
    # 2021 uses nflverse official defensive snaps; 2022 uses BDB participant counts. Explicit source mismatch.
    # Imputation follows season-specific median for these covariates.
    missing=[]
    for s,z in [(2021,a),(2022,b)]:
        for c in EXTRA:
            z[c]=pd.to_numeric(z[c],errors='raise');n=int(z[c].isna().sum());med=float(z[c].median());require(np.isfinite(med),'Invalid median');missing.append(dict(season=s,feature=c,missing=n,median=med));z[c]=z[c].fillna(med);require(np.isfinite(z[c]).all(),'Nonfinite control')
    pd.DataFrame(missing).to_csv(out/'Imputation.csv',index=False);a[KEY+cols].to_csv(out/'Reconstructed_2021_Controls.csv',index=False)
    common.CONTROLS=common.CONTROLS+EXTRA;d=pd.concat([a,b],ignore_index=True);rows=[];coefs=[];diag=[];scales=[]
    for label,g,it in [('2021',a,False),('2022',b,False),('pooled_common',d,False),('pooled_interaction',d,True)]:
        print('Fitting',label,flush=True);r,c,q=common.fit(g,label,it);rows+=r;coefs.append(c);diag.append(q)
        for x in r:
            if x['cluster']!='player_game':continue
            for sec in [30,60,85.55]:scales.append(dict(model=label,term=x['term'],seconds=sec,estimate_m_s=x['estimate_per_60s_m_s']*sec/60,ci_low=x['ci_low']*sec/60,ci_high=x['ci_high']*sec/60))
    pd.DataFrame(rows).to_csv(out/'Clustered_Effects.csv',index=False);pd.concat(coefs).to_csv(out/'Coefficients.csv',index=False);pd.DataFrame(scales).to_csv(out/'Common_Scale_Contrasts.csv',index=False)
    qa=dict(status='PASS_FULL_HARMONIZED_POSTHOC_MODEL',development_parity=parity,models=diag,limits='Not exact historical refit. 2021 official snaps and 2022 BDB participation counts are distinct measurement sources; 2022 observation starts W1. Full-season centering inference-only. Missing external variables median-imputed by season. Association not causal.',versions={'python':sys.version,'pandas':pd.__version__,'numpy':np.__version__});(out/'QA.json').write_text(json.dumps(qa,indent=2),encoding='utf-8');pd.DataFrame([dict(file=f,sha256=sha((base/f).read_bytes())) for f in FILES]).to_csv(out/'Source_SHA256.csv',index=False)
    for p in [Path(__file__),Path(common.__file__)]: (out/p.name).write_bytes(p.read_bytes())
    pd.DataFrame([dict(file=p.name,sha256=sha(p.read_bytes())) for p in sorted(out.iterdir())]).to_csv(out/'Output_SHA256.csv',index=False)
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):z.write(p,p.name)
    print('PASS',dest,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);main(p.parse_args().base)
