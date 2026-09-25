from pathlib import Path
import pandas as pd, numpy as np, re
ROOT=Path('/mnt/data');OUT=ROOT/'STAGE2J_FullRep_2022';OUT.mkdir(exist_ok=True)
kin=pd.read_csv(OUT/'stage2j_2022_rush_kinematics_v1.0.csv',low_memory=False)
pp=pd.read_csv(ROOT/'player_play.csv',low_memory=False)
players=pd.read_csv(ROOT/'players(1).csv',low_memory=False)
plays=pd.read_csv(ROOT/'plays(1).csv',low_memory=False)
games=pd.read_csv(ROOT/'games(1).csv',low_memory=False)
# normalize
for d in [kin,pp,players,plays,games]:
    if 'gameId' in d: d['gameId']=pd.to_numeric(d.gameId,errors='coerce').astype('Int64')
    if 'playId' in d: d['playId']=pd.to_numeric(d.playId,errors='coerce').astype('Int64')
    if 'nflId' in d: d['nflId']=pd.to_numeric(d.nflId,errors='coerce').astype('Int64')
players['position']=players.position.astype('string').str.upper().str.strip()
edgeids=set(players.loc[players.position.isin(['DE','OLB']),'nflId'].dropna().astype(int))
# exact initial pass-rusher universe (full chain; before kinematic validity)
flag=pp.wasInitialPassRusher.astype('string').str.lower().isin(['true','1','1.0']) if pp.wasInitialPassRusher.dtype=='object' else pp.wasInitialPassRusher.fillna(False).astype(bool)
rush=pp.loc[flag & pp.nflId.isin(edgeids)].copy()
rush=rush.merge(players[['nflId','position','height','weight','birthDate','displayName']],on='nflId',how='left',validate='many_to_one')
rush=rush.merge(games[['gameId','season','week','gameDate','homeTeamAbbr','visitorTeamAbbr']],on='gameId',how='left',validate='many_to_one')
# context columns
ctx=['gameId','playId','quarter','down','yardsToGo','possessionTeam','defensiveTeam','yardlineSide','yardlineNumber','gameClock','preSnapHomeScore','preSnapVisitorScore','playNullifiedByPenalty','absoluteYardlineNumber','offenseFormation','playAction','dropbackType','isDropback','pff_passCoverage','pff_manZone']
rush=rush.merge(plays[ctx],on=['gameId','playId'],how='left',validate='many_to_one')
rush=rush.merge(kin,on=['gameId','playId','nflId'],how='left',suffixes=('','_trk'),validate='one_to_one')
# Parse snap time. BDB 2022 tracking time has no offset; treat as UTC-like monotone timestamps within game only.
rush['snap_dt']=pd.to_datetime(rush.snap_time,errors='coerce')
# PBP order from plays table sorted by playId. Drive proxy = contiguous possession segment; mandatory reset at start of Q3/Q5.
pord=plays[['gameId','playId','quarter','possessionTeam','defensiveTeam']].copy().sort_values(['gameId','playId'])
pord['_pbp_row_order']=pord.groupby('gameId').cumcount()
pord['_prev_poss']=pord.groupby('gameId').possessionTeam.shift(1)
pord['_prev_q']=pord.groupby('gameId').quarter.shift(1)
pord['_drive_reset']=pord._prev_poss.isna() | pord.possessionTeam.ne(pord._prev_poss) | ((pord.quarter.isin([3,5])) & pord.quarter.ne(pord._prev_q))
pord['_drive_id']=pord.groupby('gameId')._drive_reset.cumsum().astype(int)
rush=rush.merge(pord[['gameId','playId','_pbp_row_order','_drive_id']],on=['gameId','playId'],how='left',validate='many_to_one')
# Full active defensive participation order from player_play rows + play context.
part=pp[['gameId','playId','nflId','teamAbbr']].copy().merge(pord[['gameId','playId','_pbp_row_order','defensiveTeam']],on=['gameId','playId'],how='left',validate='many_to_one')
part=part[part.teamAbbr.eq(part.defensiveTeam) & part.nflId.notna()].copy()
active_orders={(int(ga),int(nf)):np.sort(g._pbp_row_order.dropna().astype(int).unique()) for (ga,nf),g in part.groupby(['gameId','nflId'],sort=False)}
# Sort rush chain within player-game before any validity filtering.
rush=rush.sort_values(['gameId','nflId','snap_dt','playId']).reset_index(drop=True)
gb=rush.groupby(['gameId','nflId'],sort=False)
# lag 1/2/3 exact observed rushes
lagcols=['playId','snap_dt','_pbp_row_order','_drive_id','delta_v_0_1s','displacement_1s','path_distance_1s','peak_speed_1s','peak_acceleration_1s']
for L in [1,2,3]:
    for c in lagcols:
        rush[f'prev{L}_{c}']=gb[c].shift(L)
# event ordinal
rush['prior_observed_rush_count_game']=gb.cumcount()
# pair variables based on exact lag1
rush['same_drive']=rush._drive_id.eq(rush.prev1__drive_id)
rush['elapsed_opportunity_s']=(rush.snap_dt-rush.prev1_snap_dt).dt.total_seconds()
# intervening active defensive snaps all-game and same-drive
inter=[]
for ga,nf,prev_ord,cur_ord,same in rush[['gameId','nflId','prev1__pbp_row_order','_pbp_row_order','same_drive']].itertuples(index=False,name=None):
    if pd.isna(prev_ord) or pd.isna(cur_ord): inter.append((np.nan,np.nan));continue
    arr=active_orders.get((int(ga),int(nf)),np.array([],dtype=int))
    n=int(((arr>int(prev_ord))&(arr<int(cur_ord))).sum())
    inter.append((n,n if bool(same) else np.nan))
rush[['intervening_active_defensive_snaps_all_game','n_intervening_defensive_snaps_same_drive']]=pd.DataFrame(inter,index=rush.index)
# recent 3 mean from exact available prior observed rushes (not target)
rush['prev2_observed_rush_exists']=rush.prev2_playId.notna();rush['prev3_observed_rush_exists']=rush.prev3_playId.notna()
rush['prev2_delta_v_available']=rush.prev2_delta_v_0_1s.notna();rush['prev3_delta_v_available']=rush.prev3_delta_v_0_1s.notna()
rush['recent3_mean_delta_v_0_1s']=rush[['prev1_delta_v_0_1s','prev2_delta_v_0_1s','prev3_delta_v_0_1s']].mean(axis=1,skipna=True)
rush['recent3_delta_valid_n']=rush[['prev1_delta_v_0_1s','prev2_delta_v_0_1s','prev3_delta_v_0_1s']].notna().sum(axis=1)
# primary scalar ready: exact consecutive chain, same drive, endpoints strict-valid, positive elapsed.
rush['primary_scalar_ready']=rush.same_drive & rush.delta_v_0_1s.notna() & rush.prev1_delta_v_0_1s.notna() & rush.elapsed_opportunity_s.gt(0)
rush['secondary_allgame_scalar_ready']=rush.delta_v_0_1s.notna() & rush.prev1_delta_v_0_1s.notna() & rush.elapsed_opportunity_s.gt(0)
# pair-form output comparable naming
pairs=rush[rush.prev1_playId.notna()].copy()
pairs=pairs.rename(columns={
 'prev1_playId':'previous_playId','playId':'current_playId','prev1_snap_dt':'previous_snap_time','snap_dt':'current_snap_time',
 'prev1__pbp_row_order':'previous_pbp_row_order','_pbp_row_order':'current_pbp_row_order','prev1__drive_id':'previous_drive','_drive_id':'current_drive',
 'prev1_delta_v_0_1s':'previous_delta_v_0_1s','prev1_displacement_1s':'previous_displacement_1s','prev1_path_distance_1s':'previous_path_distance_1s','prev1_peak_speed_1s':'previous_peak_speed_1s','prev1_peak_acceleration_1s':'previous_peak_acceleration_1s',
 'delta_v_0_1s':'target_delta_v_0_1s','displacement_1s':'target_displacement_1s','path_distance_1s':'target_path_distance_1s','peak_speed_1s':'target_peak_speed_1s','peak_acceleration_1s':'target_peak_acceleration_1s',
 'position':'officialPosition','week':'current_week'
})
# rename deeper lags to match 2021 nomenclature
pairs=pairs.rename(columns={'prev2_delta_v_0_1s':'prev2_delta_v_0_1s','prev3_delta_v_0_1s':'prev3_delta_v_0_1s'})
# context alias
pairs['context_quarter']=pairs.quarter;pairs['context_down']=pairs.down;pairs['context_yardsToGo']=pairs.yardsToGo;pairs['context_possessionTeam']=pairs.possessionTeam;pairs['context_defensiveTeam']=pairs.defensiveTeam;pairs['context_yardlineSide']=pairs.yardlineSide;pairs['context_yardlineNumber']=pairs.yardlineNumber;pairs['context_gameClock']=pairs.gameClock;pairs['context_preSnapHomeScore']=pairs.preSnapHomeScore;pairs['context_preSnapVisitorScore']=pairs.preSnapVisitorScore;pairs['context_absoluteYardlineNumber']=pairs.absoluteYardlineNumber;pairs['context_offenseFormation']=pairs.offenseFormation
# pressure outcome current rush already in pp
# write files
rush.to_csv(OUT/'stage2j_2022_rush_event_chain_v1.0.csv',index=False)
pairs.to_csv(OUT/'stage2j_2022_analysis_ready_pairs_v1.0.csv',index=False)
qa={
 'rushes_total':len(rush),'rush_players':int(rush.nflId.nunique()),'games':int(rush.gameId.nunique()),
 'strict_valid_rushes':int(rush.target_delta_v_0_1s.notna().sum()) if 'target_delta_v_0_1s' in rush else int(rush.delta_v_0_1s.notna().sum()),
 'adjacent_pairs_total':len(pairs),'primary_scalar_ready_pairs':int(pairs.primary_scalar_ready.sum()),'secondary_allgame_scalar_ready_pairs':int(pairs.secondary_allgame_scalar_ready.sum()),
 'primary_players':int(pairs.loc[pairs.primary_scalar_ready,'nflId'].nunique()),'primary_games':int(pairs.loc[pairs.primary_scalar_ready,'gameId'].nunique()),
 'pressure_prevalence_primary':float(pairs.loc[pairs.primary_scalar_ready,'causedPressure'].astype(bool).mean()),
 'drive_proxy_method':'contiguous possessionTeam segment; forced reset at Q3/Q5 boundary'
}
pd.Series(qa).to_json(OUT/'stage2j_2022_pair_QA_v1.0.json',indent=2)
print(pd.Series(qa).to_string())
print('\nPrimary by week')
print(pairs[pairs.primary_scalar_ready].groupby('current_week').agg(n=('current_playId','size'),players=('nflId','nunique'),mean_dv=('target_delta_v_0_1s','mean'),mean_recovery=('elapsed_opportunity_s','mean'),median_recovery=('elapsed_opportunity_s','median')).to_string())
