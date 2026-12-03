'Descriptive competition exposure.'
import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

FILES={
 'a':('Phase1D_Measurement_Audit.zip','gate1e_rush_outcomes_v1.1.csv'),
 'b':('Phase1H_Chronology_Rebuild.zip','Rush_Chain.csv'),
 'd':('Phase1I_Drive_Validation_Results_v2.zip','Pair_Validation.csv'),
 'm':('Phase1E_Measurement_Parity_v2.zip','Event_Measurement_Audit.csv'),
 'p1':('Phase1K_Data_Freeze.zip','Primary_2021_native.csv'),
 'p2':('Phase1K_Data_Freeze.zip','Primary_2022_native.csv')}
KEY=['season','gameId','playId','nflId']; G=['season','gameId','nflId']; S=['season','position']
def req(x,msg):
 if not bool(x): raise ValueError(msg)
def h(x): return hashlib.sha256(x).hexdigest()
def summary(d, groups, col):
 rows=[]
 for k,g in d.groupby(groups,sort=True):
  x=g[col].dropna(); k=k if isinstance(k,tuple) else (k,)
  rows.append(dict(zip(groups,k)) | {'metric':col,'n':len(x),'mean':x.mean(),'sd':x.std(),'min':x.min(),'p10':x.quantile(.1),'p25':x.quantile(.25),'median':x.median(),'p75':x.quantile(.75),'p90':x.quantile(.9),'max':x.max()})
 return pd.DataFrame(rows)
def main(base,out):
 req(not out.exists(),f'Output already exists: {out}'); out.mkdir(parents=True)
 data={}; sources=[]
 for k,(n,f) in FILES.items():
  with zipfile.ZipFile(base/n) as z:
   req(z.testzip() is None,n+' corrupt'); payload=z.read(f)
   data[k]=pd.read_csv(z.open(f),low_memory=False)
  sources.append({'zip':n,'member':f,'member_sha256':h(payload),'zip_sha256':h((base/n).read_bytes()),'rows':len(data[k])})
 a,b,d,m,p1,p2=[data[k] for k in ('a','b','d','m','p1','p2')]
 dr=pd.concat([d[['gameId','previous_playId','previous_source_drive']].rename(columns={'previous_playId':'playId','previous_source_drive':'drive'}),d[['gameId','current_playId','current_source_drive']].rename(columns={'current_playId':'playId','current_source_drive':'drive'})]).dropna().drop_duplicates()
 req(not dr.duplicated(['gameId','playId']).any(),'2021 reference drive conflict')
 a=a.assign(season=2021).merge(dr,on=['gameId','playId'],how='left',validate='many_to_one'); a['time']=pd.to_datetime(a.snap_time,format='mixed',utc=True,errors='coerce'); a['valid']=a.delta_v_0_1s.notna()
 b=b.rename(columns={'_drive_id':'drive'}); b['time']=pd.to_datetime(b.snap_dt,format='mixed',utc=True,errors='coerce'); b['valid']=b.delta_v_0_1s.notna()
 e=pd.concat([a[KEY+['position','week','time','drive','valid']],b[KEY+['position','week','time','drive','valid']]],ignore_index=True)
 req(not e.duplicated(KEY).any(),'duplicate event'); req(e.groupby(G).position.nunique().max()==1,'within-game position changes'); req(e.position.isin(['DE','OLB']).all(),'unexpected position')
 req(len(e)==44551 and e.valid.sum()==44461,'event counts mismatch')
 q=e.merge(m[KEY+['eligible_for_candidate']],on=KEY,how='outer',validate='one_to_one',indicator=True); req(q._merge.eq('both').all(),'measurement audit keys'); req(q.valid.eq(q.eligible_for_candidate).all(),'measurement flags differ')
 games=e.groupby(G+['position'],as_index=False).agg(observed_rushes=('playId','size'),valid_rushes=('valid','sum'),missing_drive=('drive',lambda x:x.isna().sum()),missing_time=('time',lambda x:x.isna().sum()))
 games['complete_drive']=games.missing_drive.eq(0); games['complete_chain']=games.complete_drive & games.missing_time.eq(0)
 game_summary=pd.concat([summary(games,S,c) for c in ['observed_rushes','valid_rushes']],ignore_index=True)
 # Drive counts use only complete drive assignments within a player-game, including kinematically invalid events when labeled.
 ed=e.merge(games[G+['complete_drive','complete_chain']],on=G,validate='many_to_one'); ed=ed[ed.complete_drive].copy()
 drives=ed.groupby(G+['position','drive'],as_index=False).agg(observed_rushes=('playId','size'),valid_rushes=('valid','sum'))
 req(drives.observed_rushes.sum()==ed.shape[0],'drive aggregation error')
 drive_summary=summary(drives,S,'observed_rushes'); drive_summary2=summary(drives,S,'valid_rushes')
 shares=drives.assign(at_least_3=drives.observed_rushes.ge(3),at_least_5=drives.observed_rushes.ge(5)).groupby(S,as_index=False).agg(drive_units=('drive','size'),share_ge3=('at_least_3','mean'),share_ge5=('at_least_5','mean'))
 # Independent time/drive checks on every frozen within-drive pair using event records.
 p=pd.concat([p1.assign(season=2021),p2.assign(season=2022)],ignore_index=True); req(len(p)==25791,'pair count'); req(not p.duplicated(['season','gameId','nflId','current_playId']).any(),'duplicate pair')
 for end in ['previous','current']:
  p=p.merge(e[KEY+['time','drive','valid','position']].rename(columns={c:f'{end}_{c}_audit' for c in ['time','drive','valid','position']}|{'playId':end+'_playId'}),on=['season','gameId','nflId',end+'_playId'],how='left',validate='many_to_one')
 req(p.previous_valid_audit.eq(True).all() and p.current_valid_audit.eq(True).all(),'invalid pair endpoint'); req(p.current_position_audit.eq(p.officialPosition).all(),'position mismatch'); req(p.current_drive_audit.eq(p.previous_drive_audit).all(),'drive mismatch')
 dt=(p.current_time_audit-p.previous_time_audit).dt.total_seconds(); maxdiff=float(np.max(np.abs(dt-p.elapsed_opportunity_s))); req(maxdiff<1e-5 and dt.gt(0).all(),'interval mismatch')
 p['position']=p.officialPosition; p['any_intervening_active']=p.intervening_active_defensive_snaps_all_game.gt(0); p['interval_30_60']=p.elapsed_opportunity_s.between(30,60,inclusive='left'); p['interval_60_120']=p.elapsed_opportunity_s.between(60,120,inclusive='left'); p['interval_lt30']=p.elapsed_opportunity_s.lt(30); p['interval_ge120']=p.elapsed_opportunity_s.ge(120)
 intervals=summary(p,S,'elapsed_opportunity_s'); exp=p.groupby(S,as_index=False).agg(n=('elapsed_opportunity_s','size'),active_share=('any_intervening_active','mean'),lt30=('interval_lt30','mean'),from30to60=('interval_30_60','mean'),from60to120=('interval_60_120','mean'),ge120=('interval_ge120','mean'))
 req(np.allclose(exp[['lt30','from30to60','from60to120','ge120']].sum(axis=1),1),'interval categories')
 cov=games.groupby(S,as_index=False).agg(player_games=('nflId','size'),observed_events=('observed_rushes','sum'),valid_events=('valid_rushes','sum'),complete_drive_player_games=('complete_drive','sum'),complete_chain_player_games=('complete_chain','sum'),events_missing_drive=('missing_drive','sum'),events_missing_time=('missing_time','sum'))
 # Independent counting from unique event keys and direct value_counts.
 req(games.observed_rushes.sum()==len(e) and games.valid_rushes.sum()==e.valid.sum(),'game aggregation error'); req(games.set_index(G).observed_rushes.sort_index().eq(e.value_counts(G).sort_index()).all(),'independent game count mismatch')
 req(drives.set_index(G+['drive']).observed_rushes.sort_index().eq(ed.value_counts(G+['drive']).sort_index()).all(),'independent drive count mismatch')
 tables={'Source_SHA256':pd.DataFrame(sources),'Coverage':cov,'Player_Game_Counts':games,'Player_Game_Summary':game_summary,'Player_Drive_Counts':drives,'Player_Drive_Summary':pd.concat([drive_summary,drive_summary2],ignore_index=True),'Player_Drive_Thresholds':shares,'Primary_Pair_Interval_Summary':intervals,'Primary_Pair_Interval_Bins':exp}
 for n,t in tables.items(): t.to_csv(out/(n+'.csv'),index=False)
 qa={'status':'PASS_DESCRIPTIVE_EXPOSURE_AUDIT','observed_events':len(e),'valid_events':int(e.valid.sum()),'player_games':len(games),'drive_units':len(drives),'frozen_pairs':len(p),'max_interval_difference_s':maxdiff,'limitations':['2021 reference drive labels reconstructed from validated pair endpoints; incomplete player-games excluded from drive summaries, not player-game counts.','2022 drive proxy, not true drive ID.','Observed rush events are archive-defined, not all defensive snaps or all NFL games.','Drive counts are observed rushes within a drive, not necessarily consecutive plays.','Snap-to-snap interval includes active play and may include intervening defensive activity. No prescription or causal inference.']}
 (out/'QA.json').write_text(json.dumps(qa,indent=2),encoding='utf-8'); (out/'README.txt').write_text('Exploratory descriptive exposure analysis. Game count unit = player-game with >=1 observed eligible role event. Drive unit = player-game-drive with >=1 observed eligible role event and complete drive assignment for all archive events in that player-game. Interval unit = primary frozen within-drive pair. Percentiles are empirical linear-interpolated quantiles. No confidence intervals or inference, no optimal rest prescription. Re-run: python exposure.py --base <input ZIP directory> --out <new output directory>.\n',encoding='utf-8')
 import shutil
 shutil.copyfile(__file__,out/'exposure.py')
 pd.DataFrame([{'file':f.name,'sha256':h(f.read_bytes())} for f in sorted(out.iterdir()) if f.is_file()]).to_csv(out/'Output_SHA256.csv',index=False)
 with zipfile.ZipFile(out.with_suffix('.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
  for f in sorted(out.iterdir()): z.write(f,f.name)
 print(json.dumps(qa,indent=2)); print(cov.to_string(index=False)); print(game_summary.to_string(index=False)); print(drive_summary.to_string(index=False));print(shares.to_string(index=False));print(exp.to_string(index=False))
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--base',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); args=ap.parse_args(); main(args.base,args.out)
