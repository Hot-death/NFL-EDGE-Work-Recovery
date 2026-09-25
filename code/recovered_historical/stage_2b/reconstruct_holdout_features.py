import sys, math, re, hashlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0,'/mnt/data/m6val/NFL_EDGE_STAGE-2A_M6_Validation_20260921_v1.0/04_Code')
from parquet_minimal_reader import read_parquet_columns

ROOT=Path('/mnt/data')
GATE=ROOT/'gate1f_analysis_ready_pairs_v1.2.csv'
DEVMASTER=ROOT/'fit01a/stage2a_fit01a_development_master_v1.0.csv'

TAUS=[30,60,120,300,600,1200]
LAMBDAS=[1,2,4,8,16,32]
KEY=['gameId','current_playId','nflId']

def norm_game(s):
    # normalize numeric-ish IDs to no decimal
    x=pd.to_numeric(s,errors='coerce')
    return x.astype('Int64').astype('string')

def height_inches(v):
    if pd.isna(v): return np.nan
    m=re.match(r'^\s*(\d+)\s*-\s*(\d+)\s*$',str(v))
    return int(m.group(1))*12+int(m.group(2)) if m else np.nan

def gameclock_seconds(v):
    if pd.isna(v): return np.nan
    m=re.match(r'^\s*(\d+):(\d{1,2})\s*$',str(v))
    return int(m.group(1))*60+int(m.group(2)) if m else np.nan

def load_sources():
    gate=pd.read_csv(GATE,low_memory=False,dtype={'gameId':'string','nflId':'string','gsis_id':'string','current_playId':'Int64','previous_playId':'Int64'})
    gate['gameId']=norm_game(gate.gameId)
    gate['nflId']=norm_game(gate.nflId)
    gate['current_week']=pd.to_numeric(gate.current_week,errors='coerce').astype('Int64')
    games=pd.read_csv(ROOT/'nflverse_games.csv',low_memory=False,dtype={'old_game_id':'string'})
    games=games[(games.season==2021)&(games.game_type=='REG')].copy()
    games['old_game_id']=norm_game(games.old_game_id)
    games['gameday']=pd.to_datetime(games.gameday,errors='coerce')
    roster=read_parquet_columns(ROOT/'roster_weekly_2021.parquet',['season','week','game_type','gsis_id','team','status','years_exp'])
    roster=roster[(roster.season==2021)&(roster.game_type=='REG')].copy()
    roster['gsis_id']=roster.gsis_id.astype('string')
    players=read_parquet_columns(ROOT/'players.parquet',['gsis_id','pfr_id'])
    players['gsis_id']=players.gsis_id.astype('string')
    snaps=read_parquet_columns(ROOT/'snap_counts_2021 (1).parquet',['game_id','season','game_type','week','pfr_player_id','team','defense_snaps'])
    snaps=snaps[(snaps.season==2021)&(snaps.game_type=='REG')].copy()
    snaps['game_id']=snaps.game_id.astype('string')
    pbp=read_parquet_columns(ROOT/'play_by_play_2021.parquet',['old_game_id','play_id','season','week'])
    pbp['_pbp_row_order']=np.arange(len(pbp),dtype=int)
    pbp=pbp[(pbp.season==2021)&(pd.to_numeric(pbp.week,errors='coerce').between(1,8))].copy()
    pbp['old_game_id']=norm_game(pbp.old_game_id); pbp['play_id']=pd.to_numeric(pbp.play_id,errors='coerce').astype('Int64')
    part=read_parquet_columns(ROOT/'pbp_participation_2021.parquet',['old_game_id','play_id','defense_players'])
    part['old_game_id']=norm_game(part.old_game_id);part['play_id']=pd.to_numeric(part.play_id,errors='coerce').astype('Int64')
    inj=read_parquet_columns(ROOT/'injuries_2021.parquet',['season','game_type','team','week','gsis_id','report_status','practice_status','date_modified'])
    inj=inj[(inj.season==2021)&(inj.game_type=='REG')].copy();inj['gsis_id']=inj.gsis_id.astype('string');inj['date_modified']=pd.to_datetime(inj.date_modified,errors='coerce',utc=True)
    return gate,games,roster,players,snaps,pbp,part,inj

def dedupe_roster(roster):
    # frozen rows are unique for relevant gsis/week/team; deterministic collapse identical duplicates
    cols=['gsis_id','week']
    roster=roster.sort_values(['gsis_id','week','team','status']).drop_duplicates(cols,keep='first')
    return roster

def build_external(base,games,roster,players,snaps,inj):
    z=base.copy()
    # roster exact by gsis+week
    r=dedupe_roster(roster).rename(columns={'week':'current_week','team':'roster_team','status':'roster_status'})
    z=z.merge(r[['gsis_id','current_week','years_exp','roster_status','roster_team']],on=['gsis_id','current_week'],how='left',validate='many_to_one')
    # game schedule exact current BDB game old_game_id
    gm=games[['old_game_id','game_id','week','gameday','away_team','home_team','roof','surface','temp','wind']].rename(columns={'old_game_id':'gameId','week':'schedule_week'})
    z=z.merge(gm,on='gameId',how='left',validate='many_to_one')
    z['home_away']=np.where(z.roster_team.eq(z.home_team),'home',np.where(z.roster_team.eq(z.away_team),'away',pd.NA))
    # Build team schedule histories
    teamgames=[]
    for row in games[['game_id','gameday','week','away_team','home_team']].itertuples(index=False):
        teamgames.append((row.game_id,row.gameday,int(row.week),row.away_team))
        teamgames.append((row.game_id,row.gameday,int(row.week),row.home_team))
    tg=pd.DataFrame(teamgames,columns=['game_id','gameday','week','team']).sort_values(['team','gameday','game_id'])
    hist={}
    for team,g in tg.groupby('team',sort=False):
        hist[team]=list(g[['game_id','gameday','week']].itertuples(index=False,name=None))
    # pfr bridge and snap map
    br=players.dropna(subset=['gsis_id']).drop_duplicates('gsis_id').set_index('gsis_id')['pfr_id'].to_dict()
    sn=snaps.copy(); sn['defense_snaps']=pd.to_numeric(sn.defense_snaps,errors='coerce')
    snapmap={(str(a),str(b)):v for a,b,v in sn[['game_id','pfr_player_id','defense_snaps']].itertuples(index=False,name=None)}
    ext=[]
    for row in z[['gsis_id','roster_team','game_id','gameday']].itertuples(index=False):
        team=row.roster_team; curdate=row.gameday; curgid=row.game_id; pfr=br.get(str(row.gsis_id))
        pri=[]
        if team in hist and pd.notna(curdate):
            pri=[x for x in hist[team] if x[1] < curdate]
        prev=pri[-1] if pri else None
        days=(curdate-prev[1]).days if prev else np.nan
        short=(days<7) if prev else np.nan
        p_exists=bool(prev is not None)
        ps=np.nan; avail=False
        if prev and pfr is not None:
            k=(str(prev[0]),str(pfr));
            if k in snapmap:
                ps=snapmap[k];avail=True
        s7=0.0;s14=0.0
        if pfr is not None and pd.notna(curdate):
            for gid,gd,wk in pri:
                dd=(curdate-gd).days
                val=snapmap.get((str(gid),str(pfr)),None)
                if val is not None and pd.notna(val):
                    if dd<=7:s7+=float(val)
                    if dd<=14:s14+=float(val)
        ext.append((days,short,p_exists,ps,avail,s7,s14))
    cols=['days_since_previous_game','short_week','previous_team_game_exists','previous_team_game_defensive_snaps','previous_team_game_snap_record_available','defensive_snaps_7d','defensive_snaps_14d']
    z[cols]=pd.DataFrame(ext,index=z.index,columns=cols)
    # injury sensitivity: latest modification calendar date strictly before game date
    inj2=inj.copy(); inj2['_date']=inj2.date_modified.dt.date
    ig={}
    for gid,g in inj2.groupby('gsis_id',sort=False):
        ig[str(gid)]=g.sort_values('date_modified')
    ip=[]
    for row in z[['gsis_id','gameday']].itertuples(index=False):
        curd=row.gameday.date() if pd.notna(row.gameday) else None
        g=ig.get(str(row.gsis_id))
        if curd is None or g is None:
            ip.append((False,'NO_REPORT_RECORD','NO_REPORT_RECORD'));continue
        q=g[g['_date'] < curd]
        if len(q)==0: ip.append((False,'NO_REPORT_RECORD','NO_REPORT_RECORD'))
        else:
            rr=q.iloc[-1]
            rs=rr.report_status if pd.notna(rr.report_status) else 'REPORT_STATUS_MISSING'
            ps=rr.practice_status if pd.notna(rr.practice_status) else 'PRACTICE_STATUS_MISSING'
            ip.append((True,rs,ps))
    z[['injury_source_record_present_strict_pre','injury_report_status','injury_practice_status']]=pd.DataFrame(ip,index=z.index)
    # derived frozen columns
    z['height_inches']=z['height'].map(height_inches)
    z['weight_numeric']=pd.to_numeric(z['weight'],errors='coerce')
    z['context_gameClock_seconds']=z['context_gameClock'].map(gameclock_seconds)
    # defense score differential from defensive team's perspective
    hs=pd.to_numeric(z.context_preSnapHomeScore,errors='coerce');vs=pd.to_numeric(z.context_preSnapVisitorScore,errors='coerce')
    z['defense_score_diff']=np.where(z.context_defensiveTeam.eq(z.home_team),hs-vs,np.where(z.context_defensiveTeam.eq(z.away_team),vs-hs,np.nan))
    return z

def build_dynamic(gate,pbp,part,targets):
    # event universe from all endpoint-valid Gate1F pairs W1-8
    cur=gate[['gameId','current_playId','nflId','current_snap_time','target_delta_v_0_1s']].rename(columns={'current_playId':'playId','current_snap_time':'snap_time','target_delta_v_0_1s':'dv'})
    prv=gate[['gameId','previous_playId','nflId','previous_snap_time','previous_delta_v_0_1s']].rename(columns={'previous_playId':'playId','previous_snap_time':'snap_time','previous_delta_v_0_1s':'dv'})
    ev=pd.concat([cur,prv],ignore_index=True)
    ev['playId']=pd.to_numeric(ev.playId,errors='coerce').astype('Int64');ev['snap_time']=pd.to_datetime(ev.snap_time,errors='coerce',utc=True);ev['dv']=pd.to_numeric(ev.dv,errors='coerce')
    # deterministic collapse and consistency check
    agg=ev.groupby(['gameId','playId','nflId'],dropna=False).agg(snap_n=('snap_time','nunique'),dv_n=('dv','nunique'),snap_time=('snap_time','first'),dv=('dv','first')).reset_index()
    if (agg.snap_n>1).any() or (agg.dv_n>1).any(): raise RuntimeError('event endpoint inconsistency')
    ev=agg[['gameId','playId','nflId','snap_time','dv']]
    eg={}
    for (ga,nf),g in ev.groupby(['gameId','nflId'],sort=False):
        g=g.sort_values(['snap_time','playId']);eg[(str(ga),str(nf))]=g
    # PBP+participation active defense universe, native row order
    ap=pbp[['_pbp_row_order','old_game_id','play_id']].merge(part,on=['old_game_id','play_id'],how='left',validate='one_to_one')
    active={}
    for ordv,ga,pl,s in ap[['_pbp_row_order','old_game_id','play_id','defense_players']].itertuples(index=False,name=None):
        if not s: continue
        for gs in str(s).split(';'):
            if gs:
                active.setdefault((str(ga),gs),[]).append(int(ordv))
    res=[]
    for row in targets[['gameId','current_playId','nflId','gsis_id','current_snap_time','current_pbp_row_order']].itertuples(index=False):
        key=(str(row.gameId),str(row.nflId));ct=pd.to_datetime(row.current_snap_time,errors='coerce',utc=True)
        gg=eg.get(key)
        if gg is None: pri=pd.DataFrame(columns=['snap_time','dv'])
        else: pri=gg[(gg.snap_time < ct)&gg.dv.notna()]
        kn=len(pri)
        vals={'m5_kin_prior_n':kn}
        if kn:
            dt=(ct-pri.snap_time).dt.total_seconds().to_numpy(float);dv=pri.dv.to_numpy(float)
            for tau in TAUS:
                w=np.exp(-dt/float(tau));ws=float(w.sum());vals[f'm5_kin_tau{tau}_weight_sum']=ws;vals[f'm5_kin_tau{tau}_mean_dv']=float(np.sum(w*dv)/ws) if ws>0 else np.nan
        else:
            for tau in TAUS: vals[f'm5_kin_tau{tau}_weight_sum']=0.;vals[f'm5_kin_tau{tau}_mean_dv']=np.nan
        arr=active.get((str(row.gameId),str(row.gsis_id)),[]);cr=int(row.current_pbp_row_order)
        pr=np.asarray([x for x in arr if x<cr],dtype=float);an=len(pr);vals['m5_active_prior_n']=an
        for lam in LAMBDAS:
            vals[f'm5_active_lambda{lam}_state']=float(np.exp(-(cr-pr)/float(lam)).sum()) if an else 0.0
        res.append(vals)
    return pd.DataFrame(res,index=targets.index)

def compare_dev(recon,dev):
    k=KEY
    r=recon[recon.current_week.isin([1,2,3,4,5])].copy()
    d=dev.copy();
    for c in ['gameId','nflId']: d[c]=norm_game(d[c])
    d['current_playId']=pd.to_numeric(d.current_playId,errors='coerce').astype('Int64')
    j=d.merge(r,on=k,how='left',suffixes=('_frozen','_recon'),validate='one_to_one')
    cols=['years_exp','roster_status','roster_team','days_since_previous_game','short_week','previous_team_game_exists','previous_team_game_defensive_snaps','previous_team_game_snap_record_available','defensive_snaps_7d','defensive_snaps_14d','roof','surface','temp','wind','home_away','injury_source_record_present_strict_pre','injury_report_status','injury_practice_status','height_inches','weight_numeric','context_gameClock_seconds','defense_score_diff','m5_kin_prior_n','m5_active_prior_n']
    cols += [f'm5_kin_tau{x}_weight_sum' for x in TAUS]+[f'm5_kin_tau{x}_mean_dv' for x in TAUS]+[f'm5_active_lambda{x}_state' for x in LAMBDAS]
    out=[]
    for c in cols:
        a=j[f'{c}_frozen'];b=j[f'{c}_recon']
        if pd.api.types.is_numeric_dtype(a) or pd.api.types.is_numeric_dtype(b):
            aa=pd.to_numeric(a,errors='coerce').to_numpy(float);bb=pd.to_numeric(b,errors='coerce').to_numpy(float)
            eq=np.isclose(aa,bb,rtol=1e-10,atol=1e-10,equal_nan=True)
            mad=np.nanmax(np.abs(aa-bb)) if np.isfinite(aa-bb).any() else 0.0
        else:
            aa=a.astype('string').fillna('<NA>');bb=b.astype('string').fillna('<NA>');eq=(aa==bb).to_numpy();mad=np.nan
        out.append((c,int(eq.sum()),len(eq),int((~eq).sum()),mad))
    return pd.DataFrame(out,columns=['feature','match_n','n','mismatch_n','max_abs_diff'])

def main():
    gate,games,roster,players,snaps,pbp,part,inj=load_sources()
    primary=gate[gate.primary_scalar_ready.astype(str).str.lower().isin(['true','1']) & gate.current_week.isin(range(1,9))].copy()
    ext=build_external(primary,games,roster,players,snaps,inj)
    dyn=build_dynamic(gate,pbp,part,ext)
    recon=pd.concat([ext.reset_index(drop=True),dyn.reset_index(drop=True)],axis=1)
    # avoid duplicate columns impossible
    dev=pd.read_csv(DEVMASTER,low_memory=False,dtype={'gameId':'string','nflId':'string'})
    cmp=compare_dev(recon,dev)
    print(cmp.to_string(index=False))
    print('TOTAL MISMATCH FEATURES',int((cmp.mismatch_n>0).sum()),'max mismatches',cmp.mismatch_n.max())
    out=ROOT/'STAGE2B_Holdout_Run';out.mkdir(exist_ok=True)
    cmp.to_csv(out/'holdout_feature_reconstruction_dev_parity_v1.0.csv',index=False)
    h=recon[recon.current_week.isin([6,7,8])].copy()
    # retain 4196 primary rows
    h.to_csv(out/'stage2b_holdout_master_reconstructed_v1.0.csv',index=False)
    print('HOLDOUT',len(h),h.nflId.nunique(),h.gameId.nunique())

if __name__=='__main__':main()
