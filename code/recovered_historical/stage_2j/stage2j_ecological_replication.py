from pathlib import Path
import pandas as pd,numpy as np,statsmodels.api as sm,statsmodels.formula.api as smf,glob
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from scipy.stats import norm
ROOT=Path('/mnt/data');OUT=ROOT/'STAGE2J_FullRep_2022'
# 2022 primary pairs
z=pd.read_csv(OUT/'stage2j_2022_analysis_ready_pairs_augmented_v1.0.csv',low_memory=False)
z=z[z.primary_scalar_ready.astype(str).str.lower().isin(['true','1'])].copy()
z['rusher_nflId']=z.nflId.astype(int)
z['any_pressure']=z.causedPressure.astype(str).str.lower().isin(['true','1']).astype(int)
z['def_score_diff']=pd.to_numeric(z.defense_score_diff,errors='coerce')
# frozen within-2022 temporal standardization W1-5 -> W6-9 seen
devmask=pd.to_numeric(z.current_week,errors='coerce').le(5)
dev_means=z.loc[devmask].groupby('rusher_nflId').target_delta_v_0_1s.mean()
z['dv_player_mean_dev']=z.rusher_nflId.map(dev_means);z['dv_within_dev']=z.target_delta_v_0_1s-z.dv_player_mean_dev
dev_sd=float(np.std(z.loc[devmask,'dv_within_dev'].dropna(),ddof=0));z['dv_std']=z.dv_within_dev/dev_sd
bm=float(dev_means.mean());bs=float(dev_means.std(ddof=0));z['dv_between_std']=(z.dv_player_mean_dev-bm)/bs
z['officialPosition']=z.officialPosition.astype(str)
z['context_down']=z.context_down;z['context_yardsToGo']=z.context_yardsToGo;z['context_quarter']=z.context_quarter
# 2021 row-level frozen dv standardization already available
p=glob.glob('/mnt/data/stage2g_pkg/**/tactical_context_rush_level_v1.0.csv',recursive=True)[0]
y=pd.read_csv(p)
y=y.rename(columns={'rusher_nflId':'rusher_nflId'})
y['context_down']=y['down']; y['context_yardsToGo']=y['yardsToGo']; y['context_quarter']=y['quarter']
# common baseline excludes defendersInBox because 2022 archived plays lacks this variable.
formula='any_pressure ~ dv_std + dv_between_std + C(officialPosition) + C(context_down) + context_yardsToGo + C(context_quarter) + def_score_diff + C(gameId)'

def fit(df,label,season):
    res=smf.glm(formula=formula,data=df,family=sm.families.Binomial(),missing='drop').fit(maxiter=300)
    used=df.loc[res.model.data.row_labels]
    g1=pd.factorize(used.rusher_nflId)[0];g2=pd.factorize(used.gameId)[0]
    cov,_,_=cov_cluster_2groups(res,g1,g2)
    names=list(res.params.index);j=names.index('dv_std');b=float(res.params.iloc[j]);se=float(np.sqrt(max(cov[j,j],0)))
    return {'season':season,'sample':label,'n':len(used),'players':used.rusher_nflId.nunique(),'games':used.gameId.nunique(),'pressure_rate':float(used.any_pressure.mean()),'OR_dv_per_1_within_dev_SD':float(np.exp(b)),'ci_low':float(np.exp(b-1.96*se)),'ci_high':float(np.exp(b+1.96*se)),'p_two_way_cluster':float(2*norm.sf(abs(b/se))) if se>0 else np.nan,'dv_dev_sd_mps':dev_sd if season==2022 else np.nan}
rows=[]
# 2021 exact Stage2G dev/seen split, common formula
seen21=set(y.loc[y.current_week.le(5),'rusher_nflId'])
rows.append(fit(y[y.current_week.le(5)].copy(),'W1-5 development/context anchor',2021))
rows.append(fit(y[y.current_week.ge(6)&y.rusher_nflId.isin(seen21)].copy(),'W6-8 seen-player temporal replication',2021))
# 2022 independent season: W1-5 development anchor, W6-9 seen replication
seen22=set(dev_means.index)
rows.append(fit(z[devmask].copy(),'W1-5 independent-season anchor',2022))
rows.append(fit(z[pd.to_numeric(z.current_week).ge(6)&z.rusher_nflId.isin(seen22)].copy(),'W6-9 seen-player independent-season replication',2022))
# full 2022 seen relative to W1-5 means (only players with dev history); descriptive independent-season overall
rows.append(fit(z[z.rusher_nflId.isin(seen22)].copy(),'W1-9 seen-player independent-season overall',2022))
R=pd.DataFrame(rows);R.to_csv(OUT/'stage2j_ecological_pressure_crossseason_replication_v1.0.csv',index=False)
print(R.to_string(index=False))
# save row-level 2022 compact for audit
z[['gameId','current_playId','rusher_nflId','officialPosition','current_week','target_delta_v_0_1s','dv_player_mean_dev','dv_within_dev','dv_std','dv_between_std','any_pressure','context_down','context_yardsToGo','context_quarter','def_score_diff']].to_csv(OUT/'stage2j_2022_ecological_rush_level_v1.0.csv',index=False)
