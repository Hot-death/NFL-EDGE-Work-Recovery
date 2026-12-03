'Matched-cohort kinematic-window sensitivity analysis with unchanged model specifications.'
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse, hashlib,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
import prediction as pred
import common_association as assoc
import pressure as pressure
K=['gameId','current_playId','nflId']; Y=pred.Y; S=.9144
W=['0p5','0p8','1p0','1p5']; L=['previous_delta_v_0_1s','prev2_delta_v_0_1s','prev3_delta_v_0_1s']
def req(x,m):
 if not x:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def main(base,out):
 req(not out.exists() and not out.with_suffix('.zip').exists(),'Output exists')
 with zipfile.ZipFile(base/'Phase2D_Window_Extract.zip') as z:
  for r in pd.read_csv(z.open('Output_SHA256.csv')).itertuples():req(sha(z.read(r.file))==r.sha256,'Window hash mismatch')
  w=pd.read_csv(z.open('Window_Outcomes.csv'))
 req(len(w)==44461 and not w.duplicated(['season','gameId','playId','nflId']).any(),'Window keys')
 d,allow,_,_=pred.get_data(base);a,b=pressure.load(base);req(a is not None,'Missing PFF');ad,_=assoc.read(base)
 d["nflId"]=pd.to_numeric(d.nflId,errors="raise").astype("int64")
 d=d.merge(w.rename(columns={'playId':'current_playId'})[['season']+K+['delta_'+x+'_native' for x in W]+['start_median_native','end_median_1p0_m_s','single_frame_1p0_native']],on=['season']+K,validate='one_to_one');req(len(d)==25791 and np.allclose(d[Y],d.delta_1p0_native,atol=1e-9,rtol=0),'Frozen outcome parity')
 # The amended 2021 history uses the full observed-event chain, including invalid events.
 with zipfile.ZipFile(base/'Phase1D_Measurement_Audit.zip') as z:
  p=pd.read_csv(z.open('gate1e_rush_outcomes_v1.1.csv'),usecols=['gameId','playId','nflId'])
 with zipfile.ZipFile(base/'Phase2B_2021_Source_Extract.zip') as z:
  pb=pd.read_csv(z.open('pbp.csv')).rename(columns={'old_game_id':'gameId','play_id':'playId'})
 p=p.merge(pb[['gameId','playId','_pbp_row_order']],on=['gameId','playId'],how='left',validate='many_to_one');req(len(p)==21085 and p._pbp_row_order.notna().all(),'Missing event order')
 p=p.sort_values(['nflId','gameId','_pbp_row_order','playId']);gp=p.groupby(['nflId','gameId']).playId
 for j,c in enumerate(['previous_playId','prev2_playId','prev3_playId'],1):p[c]=gp.shift(j)
 p=p.rename(columns={'playId':'current_playId'});p['season']=2021
 p2=b.copy();p2['season']=2022
 ids=pd.concat([p[['season']+K+['previous_playId','prev2_playId','prev3_playId']],p2[['season']+K+['previous_playId','prev2_playId','prev3_playId']]])
 d=d.merge(ids,on=['season']+K,validate='one_to_one');req(len(d)==25791,'Missing lag IDs')
 idx=w.set_index(['season','gameId','playId','nflId']);
 for i,idc in enumerate(['previous_playId','prev2_playId','prev3_playId']):
  mi=pd.MultiIndex.from_arrays([d.season,d.gameId,d[idc],d.nflId]);
  for x in W:d[f'lag{i+1}_{x}']=idx['delta_'+x+'_native'].reindex(mi).to_numpy()
  # Do not recover historically ineligible history entries merely because a finite tracking metric exists.
  for x in W:d.loc[d[L[i]].isna(),f"lag{i+1}_{x}"]=np.nan

  req(np.allclose(d[L[i]],d[f'lag{i+1}_1p0'],equal_nan=True,atol=1e-9,rtol=0),f'Historical lag {i+1} parity')
 keep=d[['delta_'+x+'_native' for x in W]+[f'lag1_{x}' for x in W]].notna().all(axis=1)
 for i in [2,3]:
  for x in W:keep &= d[f'lag{i}_{x}'].notna().eq(d[f'lag{i}_1p0'].notna())
 counts=d.assign(keep=keep).groupby(['season','current_week']).keep.agg(['size','sum']).reset_index();d=d[keep].copy();out.mkdir();counts.to_csv(out/'Matched_Cohort.csv',index=False)
 rows=[];boots=[];ar=[];co=[];di=[];pr=[];pc=[];des=[]
 for x in W:
  t=d.copy();t[Y]=t['delta_'+x+'_native'];
  for i,c in enumerate(L):t[c]=t[f'lag{i+1}_{x}']
  t['recent3_mean_delta_v_0_1s']=t[L].mean(axis=1);t['recent3_delta_valid_n']=t[L].notna().sum(axis=1)
  for ev,fold,tr,te in pred.folds(t):
   tr=tr.copy();te=te.copy();tr["nflId"]=tr.nflId.astype(str);te["nflId"]=te.nflId.astype(str);pred.check_split(tr,te); pp=pred.fit_predict(tr,te,allow);r=te[pred.KEY+[Y]].copy();r['evaluation']=ev;r['fold']=fold;r['train_mean']=tr[Y].mean();r['seen_in_training']=te.nflId.isin(tr.nflId)
   for m,v in pp.items():r[m]=v
   rows.append(r.assign(window=x))
  for s,g in t.groupby('season'):
   h=ad[ad.season.eq(s)].drop(columns=[Y,'previous_delta_v_0_1s','recent3_mean_delta_v_0_1s']).merge(g[K+[Y,'previous_delta_v_0_1s','recent3_mean_delta_v_0_1s']],on=K,validate='one_to_one');h['target_m_s']=h[Y]*S;h['elapsed_between_s']=h.groupby('nflId').elapsed_opportunity_s.transform('mean');h['elapsed_60s']=(h.elapsed_opportunity_s-h.elapsed_between_s)/60
   r,c,q=assoc.fit(h,f'{s}_{x}');ar.extend(r);co.append(c);di.append(q)
   src=a if s==2021 else b;g2=src.drop(columns=[Y]).merge(g[K+[Y]],on=K,validate='one_to_one');g2,anchor=pressure.prepare(g2);g2=g2[g2.mean_dev.notna()]
   r,c=pressure.fit(g2,'pressure',f'{s}_{x}',anchor,'gameId');pr.append(r);pc.append(c)
   des.append(dict(season=s,window=x,n=len(g),mean_m_s=g[Y].mean()*S,sd_m_s=g[Y].std()*S,correlation_1s=g[Y].corr(g.delta_1p0_native)))
  print('Window',x,'done',flush=True)
 p=pd.concat(rows,ignore_index=True); metrics=[]
 for (x,ev),g in p.groupby(['window','evaluation']):
  for m in pred.MODELS:metrics.append(dict(window=x,evaluation=ev,model=m,**pred.metrics(g[Y].to_numpy(),g[m].to_numpy(),g.train_mean.to_numpy())))
  boots.extend(dict(window=x,evaluation=ev,**r) for r in pred.bootstrap(g))
 for name,frame in [('Prediction_Metrics',pd.DataFrame(metrics)),('Prediction_Bootstrap',pd.DataFrame(boots)),('Predictions_native',p),('Interval_Effects',pd.DataFrame(ar)),('Interval_Coefficients',pd.concat(co)),('Pressure_Effects',pd.DataFrame(pr)),('Pressure_Coefficients',pd.concat(pc)),('Descriptives',pd.DataFrame(des))]:frame.to_csv(out/(name+'.csv'),index=False)
 sources=['Phase2D_Window_Extract.zip','Phase1K_Data_Freeze.zip','Phase1D_Measurement_Audit.zip','Phase2B_2021_Source_Extract.zip','Phase2C_2021_PFF.zip','Phase1G_2022_Play_Order_Audit.zip','Phase2B2_Full_Association(1).zip']
 pd.DataFrame([dict(file=f,sha256=sha((base/f).read_bytes())) for f in sources if (base/f).exists()]).to_csv(out/'Source_SHA256.csv',index=False)
 (out/'QA.json').write_text(json.dumps(dict(status='POSTHOC_MATCHED_COHORT',n=int(len(d)),excluded=int(25791-len(d)),association_diagnostics=di,limits='Alternate windows use same 3-frame convention, not literal change from t=0 to t=end. 2022 extended frame timestamp regularity not independently verified. Longer windows may include post-pressure/post-pass motion. Common-control interval model, not full dynamic-memory model. Pressure is concurrent association, not causal. Player bootstrap conditional on predictions. No outcome-driven selection. Matched complete history availability cohort.'),indent=2),encoding='utf8')
 for f in [Path(__file__),Path(pred.__file__),Path(assoc.__file__),Path(pressure.__file__)]: (out/f.name).write_bytes(f.read_bytes())
 pred.package(out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.base,a.out)
