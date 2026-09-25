from pathlib import Path
import sys,pandas as pd,numpy as np
sys.path.insert(0,'/mnt/data')
from parquet_minimal_reader_zstd import read_parquet_columns
W12=Path('/mnt/data/stage2j_w12');W39=Path('/mnt/data/stage2j_full');OUT=Path('/mnt/data/STAGE2J_FullRep_2022');OUT.mkdir(exist_ok=True)

def pfile(w): return (W12/f'tracking_week_{w}_EDGE_smoketest.parquet') if w<=2 else (W39/f'tracking_week_{w}_EDGE_replication.parquet')
cols=['gameId','playId','nflId','frameId','frameType','time','x','y','s','a','event','sourceWeek']
keys=['gameId','playId','nflId']
allr=[]; qas=[]
for w in range(1,10):
 d=read_parquet_columns(str(pfile(w)),cols)
 d=d[d.nflId.notna()].copy();d['nflId']=d.nflId.astype('int64')
 dup=int(d.duplicated(keys+['frameId']).sum())
 snap=d[d.frameType.eq('SNAP')].copy()
 sc=snap.groupby(keys).size().rename('snap_n').reset_index()
 snap1=snap.merge(sc[sc.snap_n.eq(1)],on=keys,how='inner')
 snap1=snap1[keys+['frameId','time','event','s']].rename(columns={'frameId':'snap_frameId','time':'snap_time','event':'snap_event','s':'s_at_snap_ft'})
 # all target groups
 groups=d[keys].drop_duplicates(); r=groups.merge(sc,on=keys,how='left').merge(snap1,on=keys,how='left')
 r['snap_unique']=r.snap_n.eq(1);r['ball_snap_event']=r.snap_event.eq('ball_snap')
 # attach snap to all rows and retain offset window
 q=d.merge(snap1[keys+['snap_frameId']],on=keys,how='inner');q['offset']=q.frameId-q.snap_frameId;q=q[(q.offset>=0)&(q.offset<=15)].copy()
 # enforce unique entity-frame first
 q=q.sort_values(keys+['frameId']).drop_duplicates(keys+['frameId'])
 # strict frame counts / uniqueness
 c11=q[q.offset<=10].groupby(keys).agg(n11=('offset','nunique'),minoff11=('offset','min'),maxoff11=('offset','max'),numeric11=('s',lambda x:x.notna().sum())).reset_index()
 c16=q.groupby(keys).agg(n16=('offset','nunique'),minoff16=('offset','min'),maxoff16=('offset','max')).reset_index()
 r=r.merge(c11,on=keys,how='left').merge(c16,on=keys,how='left')
 r['strict_0_1s_frames']=r.n11.eq(11)&r.minoff11.eq(0)&r.maxoff11.eq(10)
 r['strict_0_1p5s_frames']=r.n16.eq(16)&r.minoff16.eq(0)&r.maxoff16.eq(15)
 # metric rows offsets 0..10, only complete numeric x/y/s/a will survive complete flag
 q11=q[q.offset<=10].copy().sort_values(keys+['offset'])
 q11['prev_x']=q11.groupby(keys).x.shift(1);q11['prev_y']=q11.groupby(keys).y.shift(1);q11['prev_off']=q11.groupby(keys).offset.shift(1)
 q11['step']=np.where(q11.offset.eq(q11.prev_off+1),np.hypot(q11.x-q11.prev_x,q11.y-q11.prev_y),np.nan)
 g=q11.groupby(keys)
 agg=g.agg(n=('offset','nunique'),s_nonmiss=('s',lambda x:x.notna().sum()),x_nonmiss=('x',lambda x:x.notna().sum()),y_nonmiss=('y',lambda x:x.notna().sum()),a_nonmiss=('a',lambda x:x.notna().sum()),peak_speed_1s=('s','max'),peak_acceleration_1s=('a','max'),path_distance_1s=('step','sum')).reset_index()
 o0=q11[q11.offset.eq(0)][keys+['x','y','s']].rename(columns={'x':'x0','y':'y0','s':'s0'})
 o10=q11[q11.offset.eq(10)][keys+['x','y','s']].rename(columns={'x':'x10','y':'y10','s':'s10'})
 met=agg.merge(o0,on=keys,how='left').merge(o10,on=keys,how='left')
 met['complete_numeric']=met[['n','s_nonmiss','x_nonmiss','y_nonmiss','a_nonmiss']].eq(11).all(axis=1)
 met['delta_v_raw']=met.s10-met.s0;met['displacement_raw']=np.hypot(met.x10-met.x0,met.y10-met.y0)
 r=r.merge(met[keys+['complete_numeric','delta_v_raw','displacement_raw','path_distance_1s','peak_speed_1s','peak_acceleration_1s','s0','s10']],on=keys,how='left')
 valid=r.snap_unique & r.ball_snap_event & r.strict_0_1s_frames & r.complete_numeric.fillna(False)
 for src,dst in [('delta_v_raw','delta_v_0_1s'),('displacement_raw','displacement_1s')]: r[dst]=np.where(valid,r[src],np.nan)
 for c in ['path_distance_1s','peak_speed_1s','peak_acceleration_1s','s0','s10']:
  r[c]=np.where(valid,r[c],np.nan)
 r['week']=w
 keep=keys+['week','snap_frameId','snap_time','snap_unique','ball_snap_event','strict_0_1s_frames','strict_0_1p5s_frames','complete_numeric','delta_v_0_1s','displacement_1s','path_distance_1s','peak_speed_1s','peak_acceleration_1s','s0','s10']
 r=r[keep]
 r.to_csv(OUT/f'stage2j_2022_rush_kinematics_week{w}_v1.0.csv',index=False)
 allr.append(r)
 qas.append({'week':w,'tracking_player_rows':len(d),'target_player_plays':len(groups),'duplicate_entity_frames':dup,'unique_snap_groups':int(r.snap_unique.sum()),'ball_snap_groups':int((r.snap_unique&r.ball_snap_event).sum()),'strict_11_frame_groups':int((r.snap_unique&r.strict_0_1s_frames).sum()),'strict_16_frame_groups':int((r.snap_unique&r.strict_0_1p5s_frames).sum()),'strict_numeric_deltaV_groups':int(r.delta_v_0_1s.notna().sum())})
 print('week',w,'groups',len(r),'valid',r.delta_v_0_1s.notna().sum(),flush=True)
R=pd.concat(allr,ignore_index=True);Q=pd.DataFrame(qas)
R.to_csv(OUT/'stage2j_2022_rush_kinematics_v1.0.csv',index=False);Q.to_csv(OUT/'stage2j_2022_tracking_QA_by_week_v1.0.csv',index=False)
print('TOTAL',len(R),'players',R.nflId.nunique(),'valid',R.delta_v_0_1s.notna().sum())
print(Q.to_string(index=False));print(R.delta_v_0_1s.describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).to_string())
