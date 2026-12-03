'Validation of the 2021 contiguous-possession drive proxy; unknown reference labels excluded from agreement denominators.'
from pathlib import Path
import argparse, io, zipfile, hashlib, json, re
import pandas as pd
import numpy as np
K=['gameId','playId']
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def keys(d):
    d=d.copy()
    for c in K:
        v=pd.to_numeric(d[c],errors='raise');require(v.notna().all() and (v%1==0).all(),f'Invalid {c}');d[c]=v.astype('int64')
    require(not d.duplicated(K).any(),'Duplicate play key');return d
def proxy(d):
    d=d.sort_values(['gameId','source_order']).copy()
    require(d[['possessionTeam','quarter']].notna().all().all(),'Missing possession/quarter')
    g=d.groupby('gameId',sort=False); prev=g.possessionTeam.shift();q=g.quarter.shift()
    reset=prev.isna()|d.possessionTeam.ne(prev)|(d.quarter.isin([3,5])&d.quarter.ne(q))
    d['proxy']=reset.groupby(d.gameId).cumsum().astype(int)
    return d[K+['proxy']]
def endpoints(p,m,col):
    a=p[['gameId','previous_playId','current_playId']].copy()
    for endpoint in ['previous','current']:
        a=a.merge(m[K+[col]].rename(columns={'playId':endpoint+'_playId',col:endpoint+'_v'}),on=['gameId',endpoint+'_playId'],how='left',validate='many_to_one')
    valid=a.previous_v.notna()&a.current_v.notna()
    return a.previous_v.eq(a.current_v).where(valid).astype('boolean'),valid

def summarize(p,pred,label,ref):
    require(p.index.equals(pred.index) and p.index.equals(ref.index),'Index alignment error')
    valid=pred.notna()&ref.notna(); y=ref.fillna(False).astype(bool); v=pred.fillna(False).astype(bool)
    tp=int((valid&y&v).sum());tn=int((valid&~y&~v).sum());fp=int((valid&~y&v).sum());fn=int((valid&y&~v).sum())
    def ratio(a,b):return a/b if b else None
    return dict(scheme=label,n=len(p),reference_unknown=int(ref.isna().sum()),proxy_unknown_among_known=int((ref.notna()&pred.isna()).sum()),covered=int(valid.sum()),missing=int((~valid).sum()),TP=tp,TN=tn,FP=fp,FN=fn,agreement=ratio(tp+tn,int(valid.sum())),sensitivity=ratio(tp,tp+fn),specificity=ratio(tn,tn+fp),PPV=ratio(tp,tp+fp))

def reference_check(p,pb):
    a=p[['gameId','previous_playId','current_playId']].copy()
    for endpoint in ['previous','current']:
        m=pb[K+['drive']].rename(columns={'playId':endpoint+'_playId','drive':endpoint+'_source_drive'})
        a=a.merge(m,on=['gameId',endpoint+'_playId'],how='left',validate='many_to_one',indicator=endpoint+'_match',sort=False)
        require(a[endpoint+'_match'].eq('both').all(),f'Missing PBP {endpoint} play key (not a missing drive label)')
        src=pd.to_numeric(a[endpoint+'_source_drive'],errors='raise')
        old=pd.to_numeric(p[endpoint+'_drive'],errors='raise')
        equal=src.eq(old).fillna(False)|(src.isna()&old.isna())
        require(equal.all(),f'Source versus archived {endpoint} drive mismatch: {int((~equal).sum())}')
    ref,covered=endpoints(p,pb,'drive')
    require(int((~covered).sum())==4,'Unexpected number of unknown reference pairs')
    require(not p.loc[~covered,'primary_scalar_ready'].any(),'Unknown reference in primary sample')
    require(ref.loc[covered].eq(p.loc[covered,'same_drive']).all(),'Archived known same-drive label differs from PBP')
    return ref,covered,a

def main(base):
    a=base/'Phase1I_Drive_Validation.zip';b=base/'Phase1C_Data_Audit.zip';out=base/'Phase1I_Drive_Validation_Results_v2.zip'
    require(not out.exists(),'Output already exists; preserve previous result')
    with zipfile.ZipFile(a) as z:
        pb=pd.read_parquet(io.BytesIO(z.read('play_by_play_2021.parquet'))); part=pd.read_parquet(io.BytesIO(z.read('pbp_participation_2021.parquet'))); bdb=keys(pd.read_csv(z.open('plays.csv')))
    with zipfile.ZipFile(b) as z:p=pd.read_csv(z.open('gate1f_analysis_ready_pairs_v1.2.csv'),low_memory=False)
    require(len(p)==19529 and p.primary_scalar_ready.sum()==12086,'Unexpected reference cohort')
    require(not p.duplicated(['gameId','current_playId','nflId']).any(),'Duplicate pair')
    pb['source_order']=np.arange(len(pb));pb=pb.loc[pb.season.eq(2021)&pb.week.between(1,8)].copy()
    pb=keys(pb.rename(columns={'old_game_id':'gameId','play_id':'playId','posteam':'possessionTeam','qtr':'quarter'}))
    pb=pb.loc[pb.gameId.isin(bdb.gameId)].copy();require(pb.gameId.nunique()==122,'Reference games')
    # Verify reference true-drive labels, not assumed correct.
    ref,covered,ref_detail=reference_check(p,pb)
    # Test the archived proxy unchanged on two prespecified scrimmage universes.
    # no_play is included only in sensitivity, with down/possession/defense and no special-teams flags.
    require({'play_type','down','defteam','possessionTeam','quarter'}.issubset(pb.columns),'Missing PBP context')
    context=pb[['down','defteam','possessionTeam','quarter']].notna().all(axis=1)
    special=pd.Series(False,index=pb.index)
    for c in ['kickoff_attempt','punt_attempt','field_goal_attempt','extra_point_attempt','two_point_attempt']:
        if c in pb:special|=pd.to_numeric(pb[c],errors='coerce').eq(1)
    strict=context&~special&pb.play_type.isin(['run','pass','qb_kneel','qb_spike'])
    inclusive=context&~special&pb.play_type.isin(['run','pass','qb_kneel','qb_spike','no_play'])
    # The 2021 Big Data Bowl contains a pass-play subset; always include its observed keys,
    # to preserve endpoint availability without inventing additional events.
    bm=bdb.merge(pb[K+['source_order']],on=K,how='left',validate='one_to_one');require(bm.source_order.notna().all(),'Unmatched BDB play')
    in_bdb=pd.MultiIndex.from_frame(pb[K]).isin(pd.MultiIndex.from_frame(bdb[K]))
    results=[];details=p[['gameId','previous_playId','current_playId','nflId','same_drive','primary_scalar_ready','current_week','elapsed_opportunity_s']].copy(); game_rows=[];counts=[]
    details['reference_same_drive']=ref;details['reference_known']=covered
    for c in ['previous_source_drive','current_source_drive']:
        details[c]=ref_detail[c]
    unknown=details.loc[~covered].copy()
    for label,universe in [('all_scrimmage_strict_plus_BDB',pb.loc[strict|in_bdb]),('all_scrimmage_inclusive_plus_BDB',pb.loc[inclusive|in_bdb]),('BDB_pass_subset_only',bm)]:
        m=proxy(universe);pred,valid=endpoints(p,m,'proxy');details[label]=pred
        results.append(summarize(p,pred,label,ref));counts.append(dict(scheme=label,plays=len(m),games=m.gameId.nunique()))
        for game,idx in p.groupby('gameId').groups.items():
            game_rows.append({'gameId':int(game),**summarize(p.loc[idx],pred.loc[idx],label,ref.loc[idx])})
    # Independently recheck archived participation burden using strict prior order.
    part=part.rename(columns={'old_game_id':'gameId','play_id':'playId'});part=part.loc[pd.to_numeric(part.gameId,errors='coerce').isin(pb.gameId)].copy();part=keys(part)
    part=part.merge(pb[K+['source_order']],on=K,how='inner',validate='one_to_one')
    ids=set(p.gsis_id.dropna().astype(str));active={}
    for ga,order,raw in part[['gameId','source_order','defense_players']].itertuples(index=False,name=None):
        tokens=set(re.findall(r'[A-Za-z0-9-]+',str(raw)))&ids
        for n in tokens:active.setdefault((ga,n),[]).append(order)
    active={k:np.array(sorted(set(v))) for k,v in active.items()}
    # Compare exact source row order at both endpoints before comparing counts.
    mp=pb.set_index(K).source_order
    po=mp.reindex(pd.MultiIndex.from_frame(p[['gameId','previous_playId']].rename(columns={'previous_playId':'playId'}))).to_numpy()
    co=mp.reindex(pd.MultiIndex.from_frame(p[['gameId','current_playId']].rename(columns={'current_playId':'playId'}))).to_numpy()
    rec=[]
    for ga,n,lo,hi in zip(p.gameId,p.gsis_id,po,co):
        arr=active.get((ga,n),np.array([],dtype=int));rec.append(int(((arr>lo)&(arr<hi)).sum()))
    details['reference_previous_order']=po;details['reference_current_order']=co;details['recomputed_intervening']=rec;details['archived_intervening']=p.intervening_active_defensive_snaps_all_game
    order_match=(po==p.previous_pbp_row_order.to_numpy())&(co==p.current_pbp_row_order.to_numpy());burden_match=np.isclose(rec,p.intervening_active_defensive_snaps_all_game,equal_nan=False)
    qa={'status':'VALIDATION_ONLY_NOT_FROZEN','reference_pairs':len(p),'reference_same_drive':int(p.same_drive.sum()),'reference_known_pairs':int(covered.sum()),'reference_unknown_pairs':int((~covered).sum()),'reference_unknown_primary_pairs':int(p.loc[~covered,'primary_scalar_ready'].sum()),'true_drive_label_mismatches_among_known':int((~ref.loc[covered].eq(p.loc[covered,'same_drive'])).sum()),'order_mismatches':int((~order_match).sum()),'nonpositive_order':int((co<=po).sum()),'participation_burden_mismatches':int((~burden_match).sum()),'pandas':pd.__version__,'notes':'2021 nflverse source order; BDB pass-only is diagnostic, not equivalent to 2022 full scrimmage coverage. Unknown true-drive labels are not negatives and are excluded only from proxy agreement denominators. No threshold or proxy tuning.'}
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
        for n,d in [('Proxy_Metrics.csv',pd.DataFrame(results)),('Proxy_Play_Counts.csv',pd.DataFrame(counts)),('Proxy_By_Game.csv',pd.DataFrame(game_rows)),('Pair_Validation.csv',details),('Unknown_Reference_Pairs.csv',unknown),('Source_SHA256.csv',pd.DataFrame([{'file':x.name,'sha256':hashlib.sha256(x.read_bytes()).hexdigest()} for x in [a,b]]))]:z.writestr(n,d.to_csv(index=False))
        z.writestr('QA.json',json.dumps(qa,indent=2));z.write(Path(__file__),Path(__file__).name)
    print(pd.DataFrame(results).to_string(index=False));print(json.dumps(qa,indent=2));print('Output archive:',out)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);main(ap.parse_args().base)
