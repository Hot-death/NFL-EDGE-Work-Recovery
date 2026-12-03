'Sensitivity analysis of archived coordinate-derived endpoints.'
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
import prediction as pred
import common_association as assoc
import pressure as pressure
from threadpoolctl import threadpool_limits
threadpool_limits(limits=4)
K=['gameId','current_playId','nflId']; EK=['season','gameId','playId','nflId']; Y=pred.Y; S=.9144
L=['previous_delta_v_0_1s','prev2_delta_v_0_1s','prev3_delta_v_0_1s']
def req(x,m):
 if not x:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def read(z,n):return pd.read_csv(z.open(n),low_memory=False)
def main(base,out):
 req(not out.exists() and not out.with_suffix('.zip').exists(),'Output exists')
 sources=['Phase1K_Data_Freeze.zip','Phase2D_Window_Extract.zip','Phase1D_Measurement_Audit.zip','Phase1F_2022_Chain_Candidate.zip','Phase2B_2021_Source_Extract.zip','Phase2C_2021_PFF.zip','Phase1G_2022_Play_Order_Audit.zip']
 sources.append('Phase2B2_Full_Association(1).zip' if (base/'Phase2B2_Full_Association(1).zip').exists() else 'Phase2B2_Full_Association.zip')
 with zipfile.ZipFile(base/sources[1]) as z:
  for r in read(z,'Output_SHA256.csv').itertuples():req(sha(z.read(r.file))==r.sha256,'Window hash mismatch')
  w=read(z,'Window_Outcomes.csv')
 with zipfile.ZipFile(base/sources[2]) as z:a0=read(z,'gate1e_rush_outcomes_v1.1.csv');a0['season']=2021
 with zipfile.ZipFile(base/sources[3]) as z:b0=read(z,'stage2j_2022_rush_kinematics_v1.0.csv');b0['season']=2022
 ev=pd.concat([a0,b0],ignore_index=True);ev=ev[np.isfinite(ev.delta_v_0_1s)].copy();req(len(ev)==44461 and not ev.duplicated(EK).any(),'Event keys')
 cols=['displacement_1s','path_distance_1s','start_median_native','end_median_1p0_m_s','delta_1p0_native']
 ev=ev[EK+['displacement_1s','path_distance_1s','delta_v_0_1s']].merge(w[EK+cols[2:]+['single_frame_1p0_native']],on=EK,validate='one_to_one');req(len(ev)==44461,'Event match')
 req(np.allclose(ev.delta_v_0_1s,ev.delta_1p0_native,atol=1e-9,rtol=0),'Historical DV parity')
 req(np.isfinite(ev[cols]).all().all() and (ev.displacement_1s>=0).all() and (ev.path_distance_1s+1e-9>=ev.displacement_1s).all(),'Invalid coordinate metrics')
 ad,_=assoc.read(base);a,b=pressure.load(base);req(a is not None,'PFF unavailable')
 ad=ad.merge(ev.rename(columns={'playId':'current_playId'})[['season']+K+cols],on=['season']+K,validate='one_to_one');req(len(ad)==25791 and np.allclose(ad[Y],ad.delta_1p0_native,atol=1e-9,rtol=0),'Frozen DV parity')
 for c in cols[:2]:req(np.allclose(ad[c],ad['target_'+c],atol=1e-9,rtol=0),'Frozen coordinate parity '+c)
 out.mkdir();rows=[];pc=[];ar=[];ac=[];diagnostics=[];descr=[];bc=assoc.CONTROLS.copy()
 for s,g in ad.groupby('season'):
  gg=g.copy();gg['start_m_s']=gg.start_median_native*S
  for label,target,controls in [('delta_unadjusted','target_m_s',bc),('delta_start_adjusted','target_m_s',bc+['start_m_s']),('end_start_adjusted','end_median_1p0_m_s',bc+['start_m_s']),('displacement','displacement_1s',bc),('path_distance','path_distance_1s',bc)]:
   h=gg.copy();h['target_m_s']=gg[target]*(S if target in cols[:2] else 1);assoc.CONTROLS=controls
   rr,cc,diag=assoc.fit(h,f'{s}_{label}');unit='m' if target in cols[:2] else 'm/s'
   for r in rr:r['outcome_unit']=unit
   ar.extend(rr);ac.append(cc);diagnostics.append(diag);print('Interval',s,label,flush=True)
  assoc.CONTROLS=bc
  for m in ['delta_1p0_native']+cols[:3]:descr.append(dict(season=s,metric=m,n=len(gg),mean_si=gg[m].mean()*S,sd_si=gg[m].std()*S,correlation_delta=gg[m].corr(gg.delta_1p0_native)))
  p=a if s==2021 else b;p=p.merge(gg[K+cols],on=K,validate='one_to_one');req(len(p)==len(gg),'Pressure join')
  start=p.start_median_native*S;dev=p.current_week.le(5);means=start[dev].groupby(p.loc[dev,'nflId']).mean();p['start_between']=p.nflId.map(means);p['start_within']=start-p.start_between
  for label,metric,extra in [('delta_unadjusted',Y,()),('delta_start_adjusted',Y,('start_within','start_between')),('displacement','displacement_1s',()),('path_distance','path_distance_1s',())]:
   h=p.copy();h[Y]=p[metric];h,anchor=pressure.prepare(h);h=h[h.mean_dev.notna()];r,c=pressure.fit(h,'pressure',f'{s}_{label}',anchor,'gameId',extra_controls=extra);r['metric_unit']='m' if metric in cols[:2] else 'm/s';rows.append(r);pc.append(c);print('Pressure',s,label,flush=True)
 ar=pd.DataFrame(ar)
 for s in [2021,2022]:
  x=ar[ar.model.eq(f'{s}_delta_start_adjusted')].sort_values('cluster');y=ar[ar.model.eq(f'{s}_end_start_adjusted')].sort_values('cluster');req(np.allclose(x.estimate_per_60s_m_s,y.estimate_per_60s_m_s,atol=1e-10,rtol=0) and np.allclose(x.se,y.se,atol=1e-10,rtol=0),'End versus change identity')
 ar=ar.rename(columns={'estimate_per_60s_m_s':'estimate_per_60s_SI'});pr=pd.DataFrame(rows).rename(columns={'within_dev_sd_m_s':'within_dev_sd_SI','OR_per_1_m_s':'OR_per_1_SI','q25_m_s':'q25_SI','q75_m_s':'q75_SI'})
 for name,frame in [('Interval_Effects',ar),('Interval_Coefficients',pd.concat(ac)),('Pressure_Effects',pr),('Pressure_Coefficients',pd.concat(pc)),('Descriptives',pd.DataFrame(descr))]:frame.to_csv(out/(name+'.csv'),index=False)
 pd.DataFrame([dict(file=f,sha256=sha((base/f).read_bytes())) for f in sources]).to_csv(out/'Source_SHA256.csv',index=False)
 (out/'QA.json').write_text(json.dumps(dict(status='POSTHOC_ARCHIVED_COORDINATE_SENSITIVITY',n_events=len(ev),n_pairs=len(ad),coordinate_parity='frozen current coordinate values match archived events; no raw frame re-extraction',diagnostics=diagnostics,limits='Coordinate archive only. Straight-line displacement and path distance are not QB-directed progress. Current start speed (frames 0–2) used only in conditional associations, not presnap prediction. Interval alternative outcomes retain original common DV history controls. Pressure standardized separately by metric and season. Post hoc.'),indent=2),encoding='utf8')
 for f in [Path(__file__),Path(pred.__file__),Path(assoc.__file__),Path(pressure.__file__)]: (out/f.name).write_bytes(f.read_bytes())
 pred.package(out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.base,a.out)
