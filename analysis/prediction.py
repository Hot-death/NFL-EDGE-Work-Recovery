'Harmonized ridge regression prediction, temporal evaluation and player-cluster bootstrap.'
import argparse, hashlib, io, json, platform, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

MATRIX='Prediction_Matrix_native.csv'
ALLOW='Predictor_Allowlist.csv'
Y='target_delta_v_0_1s'
KEY=['season','gameId','current_playId','nflId']
SI=0.9144
SEED=20260921
B=2000
ALPHA=100.0
EXPECTED={'2021_development':7890,'2021_locked_holdout':4196,'2022_external_candidate':13705}
MODEL_BLOCKS=['M0','M1','M2']
BASELINES=['B0_train_mean','B1_train_player_mean','B2_previous_rush','B3_recent3_mean','B4_linear_ridge_M2']
MODELS=MODEL_BLOCKS+BASELINES
DESIGN={
 'status':'POST_HOC_RECONSTRUCTION_NOT_EXACT_HISTORICAL_RUNNER',
 'source':'Archived harmonized predictive-block specification',
 'alpha':ALPHA,'solver':'lsqr','tol':1e-8,'max_iter':10000,
 'numeric':'training median -> cubic B-spline n_knots=4 degree=3 include_bias=False uniform knots constant extrapolation -> standardization',
 'constant_numeric':'training-only detection; constant numeric columns use standardized linear representation instead of spline',
 'categorical':'training most frequent -> one-hot ignore unseen, no drop',
 'encoding_decision':'Predictor specification: quarter/down/player ID/position/formation/height categorical; height feet-inches string canonicalized without learning from outcomes',
 'target_scale':'fit native yards/s; absolute error, intercept and bootstrap contrasts converted once to m/s',
 'baselines':{'B0_train_mean':'training target mean','B1_train_player_mean':'training pair target mean per player; unseen fallback B0; no online update','B2_previous_rush':'strictly past immediate previous observed valid rush','B3_recent3_mean':'strictly past available last-three-rush mean (1-3 valid)','B4_linear_ridge_M2':'same M2 features, median and standardization, no spline, alpha=100'},
 'evaluations':{'2021_rolling':'train W1..w-1 test Ww, w=3..8','2022_rolling':'train W1..w-1 test Ww, w=3..9','2021_locked':'train 2021 W1-5, test 2021 W6-8','transfer':'same 2021 fit, test all 2022; no refitting'},
 'subgroups':'all plus seen/unseen relative to each respective training partition; 2022 transfer relative to 2021 W1-5',
 'metrics':'RMSE, MAE, mean error (prediction minus observed), calibration observed on predicted, R2 relative to evaluation mean and separately training-mean OOS R2',
 'bootstrap':{'cluster':'nflId','replicates':B,'seed':SEED,'contrasts':['M1-M0','M2-M1','M2-M0']+[f'M2-{m}' for m in BASELINES],'scope':'fixed predictions; percentile intervals; no refitting, does not capture game clustering or model-training uncertainty'},
 'restrictions':'No tuning or outcome-dependent feature choice. Previously inspected seasons; additional analyses are post hoc. Same-game past observations available at prediction time; not zero-history forecasting.'}

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def writejson(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def get_data(base):
    zpath=base/'Phase1K_Data_Freeze.zip'
    with zipfile.ZipFile(zpath) as z:
        require(z.testzip() is None,'Corrupt source ZIP')
        m=pd.read_csv(z.open('Output_SHA256.csv'))
        require(m.file.is_unique,'Duplicate manifest entries')
        require({MATRIX,ALLOW,'QA.json'}.issubset(set(m.file)),'Required source missing')
        for r in m.itertuples(): require(sha(z.read(r.file))==r.sha256.lower(),f'Source hash mismatch: {r.file}')
        d=pd.read_csv(z.open(MATRIX)); a=pd.read_csv(z.open(ALLOW))
    require(d.evaluation_partition.value_counts().to_dict()==EXPECTED,'Partition mismatch')
    require(not d.duplicated(KEY).any(),'Duplicate pair')
    require(a.predictor.is_unique and set(a.added_block)==set(MODEL_BLOCKS),'Invalid allowlist')
    require(set(a.predictor).issubset(d.columns) and Y not in set(a.predictor),'Invalid predictor')
    require(set(a.model_type)<= {'numeric','categorical','categorical_pending_explicit_harmonization'},'Unknown feature type')
    require(np.isfinite(d[Y]).all(),'Nonfinite target')
    require(d.loc[d.season.eq(2021)&d.current_week.le(5),'evaluation_partition'].eq('2021_development').all(),'Development partition wrong')
    require(d.loc[d.season.eq(2021)&d.current_week.ge(6),'evaluation_partition'].eq('2021_locked_holdout').all(),'Holdout partition wrong')
    require(d.loc[d.season.eq(2022),'evaluation_partition'].eq('2022_external_candidate').all(),'Transfer partition wrong')
    require(set(d.season)=={2021,2022},'Unexpected season')
    require(set(d.loc[d.season.eq(2021),'current_week'])==set(range(1,9)) and set(d.loc[d.season.eq(2022),'current_week'])==set(range(1,10)),'Unexpected weeks')
    # No learned transformation: categorical canonicalization only.
    h=d.height.astype('string').str.extract(r'^(\d+)-(\d+)$')
    require(h.notna().all().all() and h[1].astype(int).between(0,11).all(),'Height schema incompatible')
    d['height']=h[0].astype(int).astype(str)+'-'+h[1].astype(int).astype(str)
    for c in a.loc[a.model_type.ne('numeric'),'predictor']:
        d[c]=d[c].map(lambda x:str(x) if pd.notna(x) else np.nan).astype(object)
    for c in a.loc[a.model_type.eq('numeric'),'predictor']:
        d[c]=pd.to_numeric(d[c],errors='raise'); require(not np.isinf(d[c]).any(),f'Inf {c}')
    require(d[['previous_delta_v_0_1s','recent3_mean_delta_v_0_1s']].notna().all().all(),'Missing baseline inputs')
    return d,a,sha(zpath.read_bytes()),len(m)

def columns(a,block):
    aa=a[a.added_block.isin(MODEL_BLOCKS[:MODEL_BLOCKS.index(block)+1])]
    return aa.loc[aa.model_type.eq('numeric'),'predictor'].tolist(),aa.loc[aa.model_type.ne('numeric'),'predictor'].tolist()
def preprocessor(train,a,block,linear=False):
    num,cat=columns(a,block)
    require(train[num+cat].notna().any().all(),'All-missing training feature')
    const=[c for c in num if train[c].nunique(dropna=True)<2]
    spline=[c for c in num if c not in const] if not linear else []
    lin=[c for c in num if c not in spline]
    steps=[]
    if spline: steps.append(('spline',Pipeline([('impute',SimpleImputer(strategy='median')),('basis',SplineTransformer(n_knots=4,degree=3,knots='uniform',include_bias=False,extrapolation='constant')),('scale',StandardScaler())]),spline))
    if lin: steps.append(('linear',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),lin))
    if cat: steps.append(('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cat))
    return ColumnTransformer(steps,remainder='drop'),const

def folds(d):
    for s,last in [(2021,8),(2022,9)]:
        for w in range(3,last+1):
            yield f'{s}_rolling',f'W{w}',d[(d.season==s)&(d.current_week<w)],d[(d.season==s)&(d.current_week==w)]
    tr=d[(d.season==2021)&(d.current_week<=5)]
    yield '2021_locked','W6-8',tr,d[(d.season==2021)&(d.current_week>=6)]
    yield '2022_transfer','W1-9',tr,d[d.season==2022]

def check_split(tr,te):
    require(len(tr)>0 and len(te)>0,'Empty split')
    require(set(map(tuple,tr[KEY].to_numpy())).isdisjoint(set(map(tuple,te[KEY].to_numpy()))),'Split overlap')
    require(pd.to_datetime(tr.current_snap_time,utc=True,format='mixed').max()<pd.to_datetime(te.current_snap_time,utc=True,format='mixed').min(),'Nonforward split')

def versions(): return {'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__}
def package(out):
    files=sorted(p for p in out.iterdir() if p.is_file() and p.name!='Output_SHA256.csv')
    pd.DataFrame([{'file':p.name,'sha256':sha(p.read_bytes())} for p in files]).to_csv(out/'Output_SHA256.csv',index=False)
    zpath=out.with_suffix('.zip'); require(not zpath.exists(),f'Output exists: {zpath}')
    with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()): z.write(p,p.name)
    print('Output archive:',zpath)

def freeze(base,d,a,source_hash,n):
    out=base/'Phase1L_Predictive_Freeze';out.mkdir(exist_ok=False)
    plan=dict(DESIGN,source_zip_sha256=source_hash,script_sha256=sha(Path(__file__).read_bytes()),allowlist=a.to_dict('records'))
    writejson(out/'Frozen_Prediction_Design.json',plan)
    rows=[]
    for ev,fold,tr,te in folds(d):
        check_split(tr,te)
        for block in MODEL_BLOCKS:
            pp,const=preprocessor(tr,a,block)
            # Fit preprocessor on training data only, no outcomes used. Test features checked for finite transform only.
            x=pp.fit_transform(tr); xt=pp.transform(te)
            require(x.shape[1]==xt.shape[1], 'Transform mismatch')
            for m in [x,xt]: require(np.isfinite(m.data if scipy.sparse.issparse(m) else m).all(),'Nonfinite transformed features')
            rows.append({'evaluation':ev,'fold':fold,'model':block,'train_n':len(tr),'test_n':len(te),'unseen_test_pairs':int((~te.nflId.isin(tr.nflId)).sum()),'design_columns':x.shape[1],'constant_numeric':';'.join(const)})
    pd.DataFrame(rows).to_csv(out/'Preflight.csv',index=False)
    writejson(out/'QA.json',{'status':'PREFLIGHT_PASS_NO_MODEL_FITTED','source_manifest_entries_verified':n,'splits':len(rows)//3,'block_checks':len(rows),'versions':versions()})
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    package(out)

def fit_predict(tr,te,a):
    pred={}
    y=tr[Y].to_numpy(float); mean=y.mean()
    pred['B0_train_mean']=np.full(len(te),mean)
    pred['B1_train_player_mean']=te.nflId.map(tr.groupby('nflId')[Y].mean()).fillna(mean).to_numpy(float)
    pred['B2_previous_rush']=te.previous_delta_v_0_1s.to_numpy(float)
    pred['B3_recent3_mean']=te.recent3_mean_delta_v_0_1s.to_numpy(float)
    for name in MODEL_BLOCKS+['B4_linear_ridge_M2']:
        linear=name.startswith('B4'); block='M2' if linear else name
        pp,_=preprocessor(tr,a,block,linear)
        model=Pipeline([('preprocess',pp),('ridge',Ridge(alpha=ALPHA,solver='lsqr',tol=1e-8,max_iter=10000))])
        model.fit(tr,y); pred[name]=model.predict(te)
    require(all(np.isfinite(v).all() for v in pred.values()),'Nonfinite predictions')
    return pred

def metrics(y,p,ref):
    e=p-y; sse=np.sum(e**2); sst=np.sum((y-y.mean())**2); ssref=np.sum((y-ref)**2)
    slope=np.sum((p-p.mean())*(y-y.mean()))/np.sum((p-p.mean())**2) if np.ptp(p)>1e-10 else np.nan
    return {'n':len(y),'rmse_m_s':np.sqrt(np.mean(e**2))*SI,'mae_m_s':np.mean(np.abs(e))*SI,'mean_error_m_s':np.mean(e)*SI,'r2_eval_mean':1-sse/sst if sst>0 else np.nan,'oos_r2_train_mean':1-sse/ssref if ssref>0 else np.nan,'calibration_slope':slope,'calibration_intercept_m_s':(y.mean()-slope*p.mean())*SI}
def bootstrap(g):
    # Same resampled player counts for all paired contrasts; predictions fixed.
    err=pd.DataFrame({m:(g[m]-g[Y])**2 for m in MODELS});err['nflId']=g.nflId.to_numpy(); err['n']=1
    agg=err.groupby('nflId').sum(); k=len(agg); require(k>1,'Insufficient players for bootstrap')
    rng=np.random.default_rng(SEED); weights=rng.multinomial(k,np.full(k,1/k),size=B)
    rm=np.sqrt((weights@agg[MODELS].to_numpy())/(weights@agg['n'].to_numpy())[:,None])*SI
    out=[]
    for a,b in [('M1','M0'),('M2','M1'),('M2','M0')]+[('M2',m) for m in BASELINES]:
        delta=rm[:,MODELS.index(a)]-rm[:,MODELS.index(b)]
        lo,med,hi=np.quantile(delta,[.025,.5,.975]);point=(np.sqrt(err[a].mean())-np.sqrt(err[b].mean()))*SI
        out.append({'contrast':a+'-'+b,'point_delta_rmse_m_s':point,'ci_low':lo,'median':med,'ci_high':hi,'players':k,'B':B})
    return out

def evaluate(base,d,a,source_hash):
    zpath=base/'Phase1L_Predictive_Freeze.zip'
    with zipfile.ZipFile(zpath) as z:
        for r in pd.read_csv(z.open('Output_SHA256.csv')).itertuples(): require(sha(z.read(r.file))==r.sha256,'Freeze hash mismatch')
        plan=json.loads(z.read('Frozen_Prediction_Design.json')); qa=json.loads(z.read('QA.json'))
    require(qa['status']=='PREFLIGHT_PASS_NO_MODEL_FITTED','Preflight not passed')
    require(plan==dict(DESIGN,source_zip_sha256=source_hash,script_sha256=sha(Path(__file__).read_bytes()),allowlist=a.to_dict('records')),'Frozen design or code mismatch')
    out=base/'Phase2A_Predictive_Reanalysis';out.mkdir(exist_ok=False)
    preds=[]
    for ev,fold,tr,te in folds(d):
        check_split(tr,te)
        r=te[KEY+['current_week',Y]].copy();r['evaluation']=ev;r['fold']=fold;r['seen_in_training']=te.nflId.isin(tr.nflId);r['train_mean']=tr[Y].mean()
        for name,v in fit_predict(tr,te,a).items():r[name]=v
        preds.append(r); print(ev,fold,len(te),flush=True)
    p=pd.concat(preds,ignore_index=True);require(not p.duplicated(['evaluation']+KEY).any(),'Repeated evaluation key')
    rows=[]; boots=[]; foldrows=[]
    for ev,g in p.groupby('evaluation'):
        for subset,h in [('all',g),('seen',g[g.seen_in_training]),('unseen',g[~g.seen_in_training])]:
            if h.empty: continue
            for m in MODELS: rows.append(dict(evaluation=ev,subset=subset,model=m,players=h.nflId.nunique(),**metrics(h[Y].to_numpy(),h[m].to_numpy(),h.train_mean.to_numpy())))
            if h.nflId.nunique()>1: boots.extend(dict(evaluation=ev,subset=subset,**r) for r in bootstrap(h))
        for fold,h in g.groupby('fold'):
            for m in MODELS:foldrows.append(dict(evaluation=ev,fold=fold,model=m,**metrics(h[Y].to_numpy(),h[m].to_numpy(),h.train_mean.to_numpy())))
    p.to_csv(out/'Predictions_native.csv',index=False,float_format='%.17g')
    pd.DataFrame(rows).to_csv(out/'Metrics_SI.csv',index=False)
    pd.DataFrame(boots).to_csv(out/'Paired_Player_Bootstrap_SI.csv',index=False)
    pd.DataFrame(foldrows).to_csv(out/'Fold_Metrics_SI.csv',index=False)
    writejson(out/'QA.json',{'status':'EXECUTED','source_zip_sha256':source_hash,'freeze_zip_sha256':sha(zpath.read_bytes()),'predictions_by_evaluation':p.groupby('evaluation').size().to_dict(),'versions':versions()})
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes());package(out)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);ap.add_argument('--mode',choices=['freeze','evaluate'],default='freeze');args=ap.parse_args()
    d,a,h,n=get_data(args.base)
    if args.mode=='freeze': freeze(args.base,d,a,h,n)
    else: evaluate(args.base,d,a,h)
if __name__=='__main__': main()
