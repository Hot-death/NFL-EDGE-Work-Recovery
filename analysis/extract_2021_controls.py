'Extract source columns for the 2021 historical-control reconstruction.'
import argparse, hashlib, json, zipfile, sys
from pathlib import Path
import pandas as pd
SOURCES={
 'games':('9.20/Data/External/nflverse_games.csv',['old_game_id','game_id','season','game_type','week','gameday','away_team','home_team']),
 'roster':('9.20/Data/External/roster_weekly_2021.parquet',['season','week','game_type','gsis_id','team','status','years_exp']),
 'players':('9.19/Data/players.parquet',['gsis_id','pfr_id']),
 'snaps':('9.20/Data/External/snap_counts_2021.parquet',['game_id','season','game_type','week','pfr_player_id','team','defense_snaps']),
 'pbp':('9.19/Data/play_by_play_2021.parquet',['old_game_id','play_id','season','week']),
 'participation':('9.19/Data/pbp_participation_2021.parquet',['old_game_id','play_id','defense_players']),
}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def main(root):
    base=root/'11.30'; out=base/'Phase2B_2021_Source_Extract'; dest=base/'Phase2B_2021_Source_Extract.zip'
    if out.exists() or dest.exists(): raise RuntimeError('Output exists; back it up before rerunning')
    for rel,cols in SOURCES.values():
        if not (root/rel).is_file(): raise FileNotFoundError(root/rel)
    out.mkdir(parents=True); manifest=[]
    for name,(rel,cols) in SOURCES.items():
        src=root/rel
        d=pd.read_csv(src,usecols=cols,low_memory=False) if src.suffix=='.csv' else pd.read_parquet(src,columns=cols)
        if name=='pbp': d['_pbp_row_order']=range(len(d))
        before=len(d)
        if name in ('games','roster','snaps'): d=d[(d.season==2021)&(d.game_type=='REG')]
        if name=='pbp': d=d[(d.season==2021)&d.week.between(1,8)]
        target=out/f'{name}.csv';d.to_csv(target,index=False,encoding='utf-8')
        manifest.append({'source':rel,'source_sha256':sha(src),'source_rows':before,'output':target.name,'output_rows':len(d),'output_sha256':sha(target)})
        print(name,len(d),flush=True)
    pd.DataFrame(manifest).to_csv(out/'Source_Manifest.csv',index=False)
    (out/'QA.json').write_text(json.dumps({'status':'EXTRACTED_NOT_VALIDATED','python':sys.version,'pandas':pd.__version__,'scope':'No modeling; original PBP row order retained before filtering.'},indent=2),encoding='utf-8')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):z.write(p,p.name)
    print('Output archive:',dest)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);main(a.parse_args().root)
