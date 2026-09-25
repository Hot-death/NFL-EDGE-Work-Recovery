from pathlib import Path
import pandas as pd, numpy as np, re
ROOT=Path('/mnt/data');OUT=ROOT/'STAGE2J_FullRep_2022'
pairs=pd.read_csv(OUT/'stage2j_2022_analysis_ready_pairs_v1.0.csv',low_memory=False)
rush=pd.read_csv(OUT/'stage2j_2022_rush_event_chain_v1.0.csv',low_memory=False)
pp=pd.read_csv(ROOT/'player_play.csv',low_memory=False)
plays=pd.read_csv(ROOT/'plays(1).csv',low_memory=False)
games=pd.read_csv(ROOT/'games(1).csv',low_memory=False)
# normalize dates/ids
for d in [pairs,rush,pp,plays,games]:
    if 'gameId' in d: d['gameId']=pd.to_numeric(d.gameId,errors='coerce').astype('Int64')
    if 'playId' in d: d['playId']=pd.to_numeric(d.playId,errors='coerce').astype('Int64')
    if 'current_playId' in d: d['current_playId']=pd.to_numeric(d.current_playId,errors='coerce').astype('Int64')
    if 'nflId' in d: d['nflId']=pd.to_numeric(d.nflId,errors='coerce').astype('Int64')
games['gameDate_dt']=pd.to_datetime(games.gameDate,errors='coerce')
# helpers

def clocksec(v):
    m=re.match(r'^\s*(\d+):(\d{1,2})\s*$',str(v))
    return int(m.group(1))*60+int(m.group(2)) if m else np.nan
pairs['context_gameClock_seconds']=pairs.context_gameClock.map(clocksec)
# score diff from defense perspective
hs=pd.to_numeric(pairs.context_preSnapHomeScore,errors='coerce');vs=pd.to_numeric(pairs.context_preSnapVisitorScore,errors='coerce')
pairs['defense_score_diff']=np.where(pairs.context_defensiveTeam.eq(pairs.homeTeamAbbr),hs-vs,np.where(pairs.context_defensiveTeam.eq(pairs.visitorTeamAbbr),vs-hs,np.nan))
# game date mapping and team schedule histories
gm=games[['gameId','week','gameDate_dt','homeTeamAbbr','visitorTeamAbbr']].copy()
gmap=gm.set_index('gameId').gameDate_dt.to_dict();pairs['gameday']=pairs.gameId.map(gmap)
# defensive active snaps count per player-game from player_play rows on defense
playdef=plays[['gameId','playId','defensiveTeam']]
part=pp[['gameId','playId','nflId','teamAbbr']].merge(playdef,on=['gameId','playId'],how='left',validate='many_to_one')
part=part[part.teamAbbr.eq(part.defensiveTeam)&part.nflId.notna()].copy()
snapcnt=part.groupby(['gameId','nflId']).size().rename('def_snaps').reset_index(); snapmap={(int(g),int(n)):int(s) for g,n,s in snapcnt.itertuples(index=False,name=None)}
# team schedule list
tg=[]
for r in gm.itertuples(index=False):
    tg.append((int(r.gameId),r.gameDate_dt,int(r.week),r.homeTeamAbbr));tg.append((int(r.gameId),r.gameDate_dt,int(r.week),r.visitorTeamAbbr))
tg=pd.DataFrame(tg,columns=['gameId','gameday','week','team']).sort_values(['team','gameday','gameId'])
hist={team:list(g[['gameId','gameday','week']].itertuples(index=False,name=None)) for team,g in tg.groupby('team',sort=False)}
ext=[]
for ga,nf,team,curd in pairs[['gameId','nflId','context_defensiveTeam','gameday']].itertuples(index=False,name=None):
    prior=[x for x in hist.get(team,[]) if x[1]<curd]
    prev=prior[-1] if prior else None
    days=(curd-prev[1]).days if prev else np.nan
    ps=snapmap.get((int(prev[0]),int(nf)),np.nan) if prev else np.nan
    s7=s14=0.0
    for gid,gd,wk in prior:
        dd=(curd-gd).days
        val=snapmap.get((int(gid),int(nf)))
        if val is not None:
            if dd<=7:s7+=val
            if dd<=14:s14+=val
    ext.append((days,ps,s7,s14))
pairs[['days_since_previous_game','previous_team_game_defensive_snaps','defensive_snaps_7d','defensive_snaps_14d']]=pd.DataFrame(ext,index=pairs.index)
# recovery decomposition within player across primary-ready 2022 sample only
primary=pairs.primary_scalar_ready.astype(str).str.lower().isin(['true','1'])
means=pairs.loc[primary].groupby('nflId').elapsed_opportunity_s.mean()
pairs['elapsed_between_s']=pairs.nflId.map(means)
pairs['elapsed_within_s']=pairs.elapsed_opportunity_s-pairs.elapsed_between_s
# dynamic history on full observed rush chain: tau1200 mean DV and active lambda32 state.
# Rush has current_snap_time and current_pbp order; build prior rush events.
rush['snap_dt']=pd.to_datetime(rush.snap_dt,errors='coerce') if 'snap_dt' in rush else pd.to_datetime(rush.snap_time,errors='coerce')
# identify columns from saved event chain
ordercol='_pbp_row_order' if '_pbp_row_order' in rush.columns else 'current_pbp_row_order'
dvcol='delta_v_0_1s'
rush=rush.sort_values(['gameId','nflId','snap_dt','playId']).reset_index(drop=True)
kin_state=[]
for (ga,nf),g in rush.groupby(['gameId','nflId'],sort=False):
    times=g.snap_dt.to_numpy(dtype='datetime64[ns]'); dvs=pd.to_numeric(g[dvcol],errors='coerce').to_numpy(float)
    ords=pd.to_numeric(g[ordercol],errors='coerce').to_numpy(float)
    for i in range(len(g)):
        good=np.arange(i)[np.isfinite(dvs[:i])]
        if len(good):
            dt=((times[i]-times[good])/np.timedelta64(1,'s')).astype(float);w=np.exp(-dt/1200.0);mean=float(np.sum(w*dvs[good])/w.sum()) if w.sum()>0 else np.nan
        else: mean=np.nan
        # active lambda state is computed vector-efficiently below from the participation order map.
        kin_state.append((int(ga),int(g.iloc[i].playId),int(nf),mean))
ks=pd.DataFrame(kin_state,columns=['gameId','current_playId','nflId','m5_kin_tau1200_mean_dv'])
pairs=pairs.merge(ks,on=['gameId','current_playId','nflId'],how='left',validate='one_to_one')
# active lambda32 exact in PBP row-order units from participant rows
pord=plays[['gameId','playId']].copy().sort_values(['gameId','playId']);pord['_ord']=pord.groupby('gameId').cumcount()
part2=part.merge(pord,on=['gameId','playId'],how='left',validate='many_to_one')
active={(int(ga),int(nf)):np.sort(g._ord.dropna().astype(int).unique()) for (ga,nf),g in part2.groupby(['gameId','nflId'],sort=False)}
curord=pord.rename(columns={'playId':'current_playId','_ord':'_current_ord'})
pairs=pairs.merge(curord,on=['gameId','current_playId'],how='left',validate='many_to_one')
states=[]
for ga,nf,cr in pairs[['gameId','nflId','_current_ord']].itertuples(index=False,name=None):
    if pd.isna(cr):states.append(np.nan);continue
    arr=active.get((int(ga),int(nf)),np.array([],dtype=int));pr=arr[arr<int(cr)];states.append(float(np.exp(-(int(cr)-pr)/32.0).sum()) if len(pr) else 0.0)
pairs['m5_active_lambda32_state']=states
# common model output
pairs.to_csv(OUT/'stage2j_2022_analysis_ready_pairs_augmented_v1.0.csv',index=False)
print('primary',primary.sum(),'cols',len(pairs.columns))
print(pairs.loc[primary,['elapsed_opportunity_s','elapsed_within_s','elapsed_between_s','days_since_previous_game','previous_team_game_defensive_snaps','defensive_snaps_7d','defensive_snaps_14d','m5_kin_tau1200_mean_dv','m5_active_lambda32_state']].describe().T.to_string())
