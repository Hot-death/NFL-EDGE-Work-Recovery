'Construct the harmonized analysis cohort from the archived source tables.'
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

EXPECTED = {
 'Phase1C_Data_Audit.zip':'945907fe02c449bccfe156c7d9fa92f6b736b4d6c5c294f31af039b026f3cca0',
 'Phase1J_Final_Feature_Audit.zip':'0c52254653fa7aca9af5b03c698e88bbd935e1b4c2cb59ba5e8f41c60990af46',
 'Phase1H_Chronology_Rebuild.zip':'7c59d735b2e891f66f3b4b60f08111d0e49833f15971e72f180b10e0f720ef65',
}
KEY=['gameId','current_playId','nflId']
TARGET='target_delta_v_0_1s'

def require(ok,msg):
    if not bool(ok): raise RuntimeError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def csv(z,n): return pd.read_csv(z.open(n),low_memory=False)
def as_csv(d): return d.to_csv(index=False,float_format='%.17g',lineterminator='\n').encode('utf-8')
def main(base):
    out=base/'Phase1K_Data_Freeze.zip'
    require(not out.exists(),'Output exists: preserve it; do not overwrite')
    sources={}
    for name,expected in EXPECTED.items():
        path=base/name; require(path.is_file(),f'Missing: {path}'); actual=sha(path.read_bytes());require(actual==expected,f'Hash mismatch: {name}');sources[name]=actual
    with zipfile.ZipFile(base/'Phase1J_Final_Feature_Audit.zip') as z:
        qa=json.loads(z.read('QA.json')); checks=csv(z,'Checks.csv'); allow=csv(z,'Harmonized_Predictor_Allowlist.csv'); manifest=csv(z,'Source_SHA256.csv')
    require(qa['status']=='FEATURE_AUDIT_PASS_CANDIDATE' and qa['total_errors']==0 and len(checks)==55 and checks.errors.eq(0).all(),'Phase1J failed')
    for row in manifest.itertuples(index=False):
        path=base/row.file;require(path.is_file(),f'Missing audit source: {path}');actual=sha(path.read_bytes());require(actual==row.sha256,f'Audit source hash mismatch: {row.file}');sources[row.file]=actual
    expected_predictors=['context_quarter','context_down','context_offenseFormation','context_yardsToGo','context_absoluteYardlineNumber','context_gameClock_seconds','nflId','officialPosition','height','weight','previous_delta_v_0_1s','prev2_delta_v_0_1s','prev3_delta_v_0_1s','recent3_mean_delta_v_0_1s','recent3_delta_valid_n','prior_observed_rush_count_game']
    require(allow.predictor.tolist()==expected_predictors and allow.added_block.tolist()==['M0']*6+['M1']*4+['M2']*6,'Unexpected allowlist')
    with zipfile.ZipFile(base/'Phase1C_Data_Audit.zip') as z:
        a=csv(z,'gate1f_analysis_ready_pairs_v1.2.csv'); original_manifest=csv(z,'Source_Manifest.csv'); raw=z.read('gate1f_analysis_ready_pairs_v1.2.csv')
    expected=original_manifest.loc[original_manifest.Path.str.endswith('gate1f_analysis_ready_pairs_v1.2.csv'),'SHA256'];require(len(expected)==1 and sha(raw)==expected.iloc[0].lower(),'2021 source hash mismatch')
    require(len(a)==19529 and a.primary_scalar_ready.isin([True,False]).all(),'2021 source sample mismatch');a=a.loc[a.primary_scalar_ready.eq(True)].copy()
    with zipfile.ZipFile(base/'Phase1H_Chronology_Rebuild.zip') as z:
        b=csv(z,'Primary_Pairs.csv');raw22=z.read('Primary_Pairs.csv')
    records=[]; frozen={}; model=[]; missing=[]
    for season,d,expect in [(2021,a,(12086,245,122)),(2022,b,(13705,234,136))]:
        require((len(d),d.nflId.nunique(),d.gameId.nunique())==expect,f'{season} cohort mismatch')
        require(d[KEY].notna().all().all() and not d.duplicated(KEY).any(),f'{season} invalid keys')
        require(d.primary_scalar_ready.eq(True).all() and d.same_drive.eq(True).all() and d.elapsed_opportunity_s.gt(0).all(),f'{season} invalid eligibility')
        require(np.isfinite(d[TARGET]).all() and np.isfinite(d.previous_delta_v_0_1s).all(),f'{season} missing target/lag1')
        now=pd.to_datetime(d.current_snap_time,format='mixed',utc=True,errors='raise');prev=pd.to_datetime(d.previous_snap_time,format='mixed',utc=True,errors='raise');require((now>prev).all() and np.allclose((now-prev).dt.total_seconds(),d.elapsed_opportunity_s,rtol=0,atol=1e-6),f'{season} time mismatch')
        require(d.current_week.isin(range(1,9 if season==2021 else 10)).all(),f'{season} week mismatch')
        if season==2021:
            frozen['Primary_2021_native.csv']=as_csv(d)
            parts=d.context_gameClock.astype(str).str.extract(r'^(\d+):(\d{2})$');require(parts.notna().all().all(),'Invalid game clock');parts=parts.astype(int);require(parts[1].between(0,59).all(),'Invalid clock seconds');d['context_gameClock_seconds']=parts[0]*60+parts[1]
        else:
            frozen['Primary_2022_native.csv']=raw22
        columns=list(dict.fromkeys(KEY+['current_week','current_snap_time',TARGET]+expected_predictors))
        require(set(columns)<=set(d.columns),f'{season} missing columns')
        x=d[columns].copy();x.insert(0,'season',season);x['evaluation_partition']=np.where(x.current_week.le(5),'2021_development','2021_locked_holdout') if season==2021 else '2022_external_candidate'
        x=x.sort_values(['gameId','current_snap_time','nflId'],kind='stable');model.append(x)
        missing.extend({'season':season,'predictor':p,'missing':int(x[p].isna().sum())} for p in expected_predictors)
        records.append({'season':season,'pairs':len(x),'players':x.nflId.nunique(),'games':x.gameId.nunique(),'mean_delta_v_native':float(x[TARGET].mean())})
    m=pd.concat(model,ignore_index=True);require(len(m)==25791 and not m.duplicated(['season']+KEY).any(),'Combined cohort mismatch')
    require(m.evaluation_partition.value_counts().to_dict()=={'2022_external_candidate':13705,'2021_development':7890,'2021_locked_holdout':4196},'Partition mismatch')
    frozen['Prediction_Matrix_native.csv']=as_csv(m)
    # nflId is a categorical predictor; key metadata must never be used as additional features.
    allow=allow.drop(columns=['missing_primary']);allow['model_type']=np.where(allow.predictor.isin(['nflId','officialPosition','height','context_offenseFormation','context_quarter','context_down']),'categorical','numeric');allow.loc[allow.predictor.eq('height'),'model_type']='categorical_pending_explicit_harmonization'
    frozen['Predictor_Allowlist.csv']=as_csv(allow);frozen['Missingness.csv']=as_csv(pd.DataFrame(missing));frozen['Cohort_Summary.csv']=as_csv(pd.DataFrame(records));frozen['Partition_Summary.csv']=as_csv(m.groupby(['season','evaluation_partition'],as_index=False).agg(pairs=('nflId','size'),players=('nflId','nunique'),games=('gameId','nunique')))
    frozen['Source_SHA256.csv']=as_csv(pd.DataFrame([{'file':k,'sha256':v} for k,v in sources.items()]))
    plan=[('2021 historical results','Preserve; verify independently when original runner is recovered'),('2022 predictive evaluation','Recompute rolling-origin M0/M1/M2, simple baselines'),('Cross-season prediction','Recompute fixed 2021 W1-W5 to 2022 transfer; seen/unseen players'),('2022 elapsed-time inference','Recompute centering and common-scale contrasts; player/game clustering'),('2022 pressure association','Recompute; audit outcome comparability and temporal overlap'),('Pooled analyses','Recompute with corrected 2022 and harmonized definitions'),('2021 holdout M1/M2 comparison','New post hoc analysis; no retuning on holdout'),('Reproducibility','Reconstruct missing runners explicitly as new implementations; record environment')]
    frozen['Reanalysis_Plan.csv']=as_csv(pd.DataFrame(plan,columns=['analysis','action']))
    summary={'status':'DATA_FREEZE_PASS_NOT_MODEL_VALIDATION','total_pairs':len(m),'unique_players':int(m.nflId.nunique()),'unique_games':int(m.gameId.nunique()),'2022_players_unseen_in_2021_development':int(len(set(model[1].nflId)-set(model[0].loc[model[0].current_week.le(5),'nflId']))),'2022_players_unseen_in_2021_all':int(len(set(model[1].nflId)-set(model[0].nflId))),'native_speed_unit':'yards/s; multiply absolute speed-derived reported SI quantities by 0.9144 once','restrictions':['No model fitted; historical model runner not recovered.','2022 drive proxy remains a proxy; 2021 reference performance does not establish 2022 accuracy.','2021 and 2022 are already inspected; new analyses are post hoc, not pristine external confirmation.','No current outcome, pressure, future information, or whole-season centered variables as predictors.','Preprocessing and tuning must be fitted only on training partitions.','2021 ecological/inference inputs may need separate recovery.','Predictor encoding, spline settings and baselines require an explicit next-stage freeze.']}
    frozen['QA.json']=json.dumps(summary,indent=2).encode();frozen[Path(__file__).name]=Path(__file__).read_bytes();frozen['Output_SHA256.csv']=as_csv(pd.DataFrame([{'file':k,'sha256':sha(v)} for k,v in frozen.items()]))
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
        for k,v in frozen.items():z.writestr(k,v)
    print(json.dumps(summary,indent=2));print(f'Output archive: {out}')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);main(p.parse_args().base)
