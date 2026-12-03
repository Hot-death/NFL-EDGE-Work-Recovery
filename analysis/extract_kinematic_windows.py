'Extract alternative speed-change outcomes without imputing missing later frames.'
import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
K=['gameId','playId','nflId']; SI=.9144

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def keys(d):
    d=d.copy()
    for c in K:
        x=pd.to_numeric(d[c],errors='raise')
        require(x.notna().all() and np.isfinite(x).all() and ((x%1==0)&(x>0)&(x<2**53)).all(), 'Invalid key '+c)
        d[c]=x.astype('int64')
    return d

def flag(s):
    return s.astype(str).str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False}).eq(True)

def windows(t,old,season):
    old=keys(old); require(not old.duplicated(K).any(),'Duplicate historical key')
    t=keys(t).merge(old[K],on=K,how='inner',validate='many_to_one')
    off=pd.to_numeric(t.offset,errors='raise'); require(np.isfinite(off).all() and (off%1==0).all(),'Invalid frame offset')
    t=t.loc[off.between(0,15),K+['offset','s']].copy(); t.offset=t.offset.astype(int)
    t['s']=pd.to_numeric(t.s,errors='coerce')
    # Mark ambiguity per window, rather than dropping a valid 1s event due to later duplicates.
    counts=t.groupby(K+['offset']).size().unstack(fill_value=0).reindex(columns=range(16),fill_value=0)
    w=t.drop_duplicates(K+['offset'],keep=False).pivot(index=K,columns='offset',values='s').reindex(columns=range(16))
    idx=pd.MultiIndex.from_frame(old[K]); w=w.reindex(idx); counts=counts.reindex(idx,fill_value=0)
    a=w.to_numpy(float); c=counts.to_numpy(); r=old[K+['week','delta_v_0_1s','strict_0_1p5s_frames']].copy(); r['season']=season
    r['start_median_native']=np.median(a[:,:3],axis=1); r['start_median_m_s']=r.start_median_native*SI
    for end,label in [(5,'0p5'),(8,'0p8'),(10,'1p0'),(15,'1p5')]:
        ok=(c[:,:end+1]==1).all(axis=1)&np.isfinite(a[:,:end+1]).all(axis=1)&(a[:,:end+1]>=0).all(axis=1)
        if end==15:
            ok &= flag(old.strict_0_1p5s_frames).to_numpy()
            if season==2021:
                for q in ['strict_0_1p5s_core_finite','strict_0_1p5s_timestamp_regular']:
                    ok &= flag(old[q]).to_numpy()
        v=np.median(a[:,end-2:end+1],axis=1); v[~ok]=np.nan
        r['valid_'+label]=ok; r['end_median_'+label+'_m_s']=v*SI
        r['delta_'+label+'_native']=v-r.start_median_native; r['delta_'+label+'_m_s']=r['delta_'+label+'_native']*SI
    r['single_frame_1p0_native']=a[:,10]-a[:,0];r['single_frame_1p0_m_s']=r.single_frame_1p0_native*SI
    r['mean_signed_speed_change_rate_1p0_m_s2']=r.single_frame_1p0_m_s/1.0
    expect=r.delta_1p0_native if season==2021 else r.single_frame_1p0_native
    require(r.valid_1p0.all() and np.isclose(expect,r.delta_v_0_1s,atol=1e-9,rtol=0).all(),f'{season} historical 1s parity failed')
    return r

def main(root,out):
    require(not out.exists() and not out.with_suffix('.zip').exists(),'Output exists; use fresh folder')
    src=[]
    def record(p):
        require(p.is_file(),f'Missing source: {p}'); src.append(dict(path=str(p),sha256=digest(p))); return p
    a=pd.read_csv(record(root/'9.19/Gate1E_Audit/gate1e_rush_outcomes_v1.1.csv'))
    a=a.loc[np.isfinite(a.delta_v_0_1s)].copy();require(len(a)==21022,'2021 valid count changed')
    t=pd.read_parquet(record(root/'9.19/Gate1E_Audit/gate1e_trajectory_0_1p5_long_v1.1.parquet'),columns=['_game','_play','_nfl','_offset','s']).rename(columns={'_game':'gameId','_play':'playId','_nfl':'nflId','_offset':'offset'})
    results=[windows(t,a,2021)];del t
    with zipfile.ZipFile(record(root/'9.21/NFL_EDGE_STAGE-2J_CrossSeason_Replication_PACKAGE_20260921_v1.0.zip')) as z:
        members=[n for n in z.namelist() if Path(n).name=='stage2j_2022_rush_kinematics_v1.0.csv'];require(len(members)==1,'Ambiguous 2022 event source');b=pd.read_csv(z.open(members[0]))
    b=b.loc[np.isfinite(b.delta_v_0_1s)].copy();require(len(b)==23439,'2022 valid count changed')
    for w in range(1,10):
        p=(root/'9.21/STAGE2J_2022_tracking_smoketest_output'/f'tracking_week_{w}_EDGE_smoketest.parquet') if w<=2 else (root/'9.21/STAGE2J_2022_tracking_weeks3to9_output'/f'tracking_week_{w}_EDGE_replication.parquet')
        t=pd.read_parquet(record(p),columns=K+['frameId','frameType','event','s']);t=keys(t.loc[t.nflId.notna()]);
        snap=t.loc[t.frameType.eq('SNAP'),K+['frameId','event']].copy();snap=snap.loc[~snap.duplicated(K,keep=False)&snap.event.eq('ball_snap'),K+['frameId']].rename(columns={'frameId':'anchor'})
        t=t.merge(snap,on=K,how='inner',validate='many_to_one');t['offset']=t.frameId-t.anchor
        results.append(windows(t,b.loc[b.week.eq(w)].copy(),2022));print('Week',w,'complete',flush=True)
    r=pd.concat(results,ignore_index=True);require(len(r)==44461 and not r.duplicated(['season']+K).any(),'Invalid event count/keys')
    out.mkdir(parents=True);r.to_csv(out/'Window_Outcomes.csv',index=False)
    r.groupby(['season','week'])[['valid_0p5','valid_0p8','valid_1p0','valid_1p5']].agg(['count','sum']).to_csv(out/'Window_QA.csv')
    pd.DataFrame(src).to_csv(out/'Source_SHA256.csv',index=False)
    (out/'QA.json').write_text(json.dumps({'status':'EXTRACTION_ONLY','n':len(r),'limits':'Post-hoc endpoints; 1.5s requires historical frame eligibility and finite unique speeds. 2022 later frame timing not independently verified. No imputation. Mean signed scalar-speed change rate is algebraically equivalent to endpoint speed difference over 1s, not an independent acceleration construct.'},indent=2),encoding='utf8')
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes());pd.DataFrame([{'file':p.name,'sha256':digest(p)} for p in sorted(out.iterdir())]).to_csv(out/'Output_SHA256.csv',index=False)
    with zipfile.ZipFile(out.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):z.write(p,p.name)
    print('Output archive:',out.with_suffix('.zip'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path);a=p.parse_args();main(a.root,a.out or a.root/'11.30/Phase2D_Window_Extract')
