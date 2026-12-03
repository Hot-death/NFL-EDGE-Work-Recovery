'Prediction of alternative distance endpoints using past-only histories.'
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
import prediction as pred
from threadpoolctl import threadpool_limits
threadpool_limits(limits=2)
K=['gameId','current_playId','nflId']; EK=['season','gameId','playId','nflId']; Y=pred.Y
L=['previous_delta_v_0_1s','prev2_delta_v_0_1s','prev3_delta_v_0_1s']; M=['displacement_1s','path_distance_1s']
def req(x,m):
 if not x:raise RuntimeError(m)
def read(z,n):return pd.read_csv(z.open(n),low_memory=False)
def main(base,out):
 req(not out.exists(),'Output exists')
 with zipfile.ZipFile(base/'Phase1D_Measurement_Audit.zip') as z:a=read(z,'gate1e_rush_outcomes_v1.1.csv');a['season']=2021
 with zipfile.ZipFile(base/'Phase1F_2022_Chain_Candidate.zip') as z:b=read(z,'stage2j_2022_rush_kinematics_v1.0.csv');b['season']=2022
 with zipfile.ZipFile(base/'Phase2B_2021_Source_Extract.zip') as z:pb=read(z,'pbp.csv').rename(columns={'old_game_id':'gameId','play_id':'playId'})
 with zipfile.ZipFile(base/'Phase1K_Data_Freeze.zip') as z:
  f1=read(z,'Primary_2021_native.csv');f1['season']=2021;f2=read(z,'Primary_2022_native.csv');f2['season']=2022
 f=pd.concat([f1,f2],ignore_index=True)
 e=pd.concat([a,b],ignore_index=True);e=e[np.isfinite(e.delta_v_0_1s)];req(len(e)==44461 and not e.duplicated(EK).any(),'Event parity');idx=e.set_index(EK)
 d,allow,_,_=pred.get_data(base);d.nflId=pd.to_numeric(d.nflId).astype('int64')
 ids=a[['gameId','playId','nflId']].merge(pb[['gameId','playId','_pbp_row_order']],on=['gameId','playId'],how='left',validate='many_to_one');req(len(ids)==21085 and ids._pbp_row_order.notna().all(),'2021 event order');ids=ids.sort_values(['nflId','gameId','_pbp_row_order','playId']);gp=ids.groupby(['nflId','gameId']).playId;lagids=['previous_playId','prev2_playId','prev3_playId']
 for j,c in enumerate(lagids,1):ids[c]=gp.shift(j)
 ids=ids.rename(columns={'playId':'current_playId'});ids['season']=2021;ids=pd.concat([ids[['season']+K+lagids],f2[['season']+K+lagids]])
 d=d.merge(ids,on=['season']+K,validate='one_to_one');req(len(d)==25791,'Lag join missing');mi=pd.MultiIndex.from_frame(d[['season','gameId','current_playId','nflId']].rename(columns={'current_playId':'playId'}));req(np.allclose(idx.delta_v_0_1s.reindex(mi),d[Y],atol=1e-9,rtol=0),'Current DV parity')
 for metric in M:d[metric]=idx[metric].reindex(mi).to_numpy()
 for i,c in enumerate(lagids):
  mi=pd.MultiIndex.from_arrays([d.season,d.gameId,d[c],d.nflId]);old=np.where(d[L[i]].isna(),np.nan,idx.delta_v_0_1s.reindex(mi).to_numpy());req(np.allclose(old,d[L[i]],equal_nan=True,atol=1e-9,rtol=0),'Lag DV parity')
  for metric in M:
   d[f'{metric}_lag{i+1}']=np.where(d[L[i]].isna(),np.nan,idx[metric].reindex(mi).to_numpy());req(d[f'{metric}_lag{i+1}'].notna().eq(d[L[i]].notna()).all(),'Lag availability')
 for metric in M:
  chk=f[['season']+K+['previous_'+metric,'target_'+metric]].merge(d[['season']+K+[f'{metric}_lag1',metric]],on=['season']+K,validate='one_to_one');req(len(chk)==25791 and np.allclose(chk['previous_'+metric],chk[f'{metric}_lag1'],atol=1e-9,rtol=0) and np.allclose(chk['target_'+metric],chk[metric],atol=1e-9,rtol=0),'Coordinate parity')
 prs=[];met=[];boots=[]
 for metric in M:
  t=d.copy();t[Y]=t[metric]
  for i,c in enumerate(L):t[c]=t[f'{metric}_lag{i+1}']
  t['recent3_mean_delta_v_0_1s']=t[L].mean(axis=1);t['recent3_delta_valid_n']=t[L].notna().sum(axis=1);pp=[]
  for ev,fold,tr,te in pred.folds(t):
   tr=tr.copy();te=te.copy();tr.nflId=tr.nflId.astype(str);te.nflId=te.nflId.astype(str);pred.check_split(tr,te);r=te[pred.KEY+[Y]].copy();r['evaluation']=ev;r['fold']=fold;r['train_mean']=tr[Y].mean()
   for name,v in pred.fit_predict(tr,te,allow).items():r[name]=v
   pp.append(r)
  p=pd.concat(pp,ignore_index=True);req(not p.duplicated(['evaluation']+pred.KEY).any(),'Duplicate prediction keys');p['metric']=metric;prs.append(p)
  for e,h in p.groupby('evaluation'):
   for name in pred.MODELS:met.append(dict(metric=metric,evaluation=e,model=name,**pred.metrics(h[Y].to_numpy(),h[name].to_numpy(),h.train_mean.to_numpy())))
   boots.extend(dict(metric=metric,evaluation=e,**r) for r in pred.bootstrap(h))
  print('Done',metric,flush=True)
 out.mkdir();m=pd.DataFrame(met).rename(columns=lambda c:c.replace('_m_s','_m'));bt=pd.DataFrame(boots).rename(columns=lambda c:c.replace('_m_s','_m'));m.to_csv(out/'Prediction_Metrics.csv',index=False);bt.to_csv(out/'Prediction_Bootstrap.csv',index=False);pd.concat(prs).rename(columns={Y:'target_coordinate_yards'}).to_csv(out/'Predictions_native.csv',index=False)
 (out/'Prediction_QA.json').write_text(json.dumps(dict(n_pairs=len(d),n_predictions=sum(len(p) for p in prs),limits='Archived 1-second planar coordinate metrics; same model architecture, train-only preprocessing, past-only alternate history, no current start-speed predictor; fixed prediction player bootstrap, post hoc.'),indent=2),encoding='utf8')
 for n in ['Phase1K_Data_Freeze.zip','Phase1D_Measurement_Audit.zip','Phase1F_2022_Chain_Candidate.zip','Phase2B_2021_Source_Extract.zip']:
  print(n,hashlib.sha256((base/n).read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.base,a.out)
