from pathlib import Path
import pandas as pd, numpy as np, statsmodels.formula.api as smf
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from scipy.stats import norm
ROOT=Path('/mnt/data');OUT=ROOT/'STAGE2J_FullRep_2022';OUT.mkdir(exist_ok=True)
# load 2021 full primary
D1=pd.read_csv(ROOT/'fit01a/stage2a_fit01a_development_master_v1.0.csv',low_memory=False)
D2=pd.read_csv(ROOT/'STAGE2B_Holdout_Run/stage2b_holdout_master_reconstructed_v1.0.csv',low_memory=False)
common=[c for c in D1.columns if c in D2.columns]
y21=pd.concat([D1[common],D2[common]],ignore_index=True)
y21=y21[y21.primary_scalar_ready.astype(str).str.lower().isin(['true','1'])].copy()
y21['season']=2021
# add elapsed decomp full season
y21['elapsed_between_s']=y21.groupby('nflId').elapsed_opportunity_s.transform('mean')
y21['elapsed_within_s']=y21.elapsed_opportunity_s-y21.elapsed_between_s
# load 2022
x22=pd.read_csv(OUT/'stage2j_2022_analysis_ready_pairs_augmented_v1.0.csv',low_memory=False)
x22=x22[x22.primary_scalar_ready.astype(str).str.lower().isin(['true','1'])].copy();x22['season']=2022
# harmonized numeric controls present both
controls=['context_down','context_yardsToGo','context_absoluteYardlineNumber','context_gameClock_seconds','defense_score_diff',
          'previous_delta_v_0_1s','recent3_mean_delta_v_0_1s','prior_observed_rush_count_game','elapsed_between_s',
          'n_intervening_defensive_snaps_same_drive','days_since_previous_game','previous_team_game_defensive_snaps',
          'defensive_snaps_7d','defensive_snaps_14d','m5_kin_tau1200_mean_dv','m5_active_lambda32_state']
# make official position
if 'officialPosition' not in x22.columns and 'position' in x22.columns:x22['officialPosition']=x22.position

def prepare(d):
    z=d.copy()
    # context absolute y may have missing; all numeric imputed season-scope median; previous/recent mean like primary model mean
    for c in controls+['elapsed_within_s']:
        z[c]=pd.to_numeric(z[c],errors='coerce')
        if c in ['previous_delta_v_0_1s','recent3_mean_delta_v_0_1s']:
            fill=z[c].mean()
        else: fill=z[c].median()
        z[c]=z[c].fillna(fill)
    z['position_OLB']=z.officialPosition.astype(str).eq('OLB').astype(int)
    z['nflId_cat']=z.nflId.astype(str);z['gameId_cat']=z.gameId.astype(str)
    return z

def fit_one(d,season):
    z=prepare(d)
    # Same harmonized functional form in both seasons; player+game fixed effects keep recovery estimate within-player and game-context adjusted.
    rhs=['elapsed_within_s']+controls+['position_OLB','C(nflId_cat)','C(gameId_cat)']
    f='target_delta_v_0_1s ~ '+' + '.join(rhs)
    m=smf.ols(f,z).fit()
    g1=pd.factorize(z.nflId_cat)[0]; g2=pd.factorize(z.gameId_cat)[0]; cov_all,cov_p,cov_g=cov_cluster_2groups(m,g1,g2)
    names=list(m.params.index);j=names.index('elapsed_within_s');b=float(m.params.iloc[j]);se=float(np.sqrt(max(cov_all[j,j],0)))
    lo=b-1.96*se;hi=b+1.96*se
    p=2*(1-norm.cdf(abs(b/se))) if se>0 else np.nan
    q25=float(z.elapsed_within_s.quantile(.25));q75=float(z.elapsed_within_s.quantile(.75));iqr=q75-q25
    return z,m,{'season':season,'n':len(z),'players':z.nflId.nunique(),'games':z.gameId.nunique(),'recovery_beta_mps_per_s':b,'se_two_way_cluster':se,'ci_low_per_s':lo,'ci_high_per_s':hi,'p_two_way_cluster':p,'recovery_p25_s':q25,'recovery_p75_s':q75,'recovery_iqr_s':iqr,'contrast_iqr_mps':b*iqr,'contrast_iqr_ci_low':lo*iqr,'contrast_iqr_ci_high':hi*iqr,'contrast_80s_mps':b*80,'contrast_80s_ci_low':lo*80,'contrast_80s_ci_high':hi*80}

rows=[]
for d,s in [(y21,2021),(x22,2022)]:
    z,m,r=fit_one(d,s);rows.append(r);print(r)
res=pd.DataFrame(rows);res.to_csv(OUT/'stage2j_harmonized_recovery_replication_v1.0.csv',index=False)
# pooled interaction model on common controls; z-score season-specific outcome not necessary, raw m/s interpretable.
A=prepare(y21);B=prepare(x22);A['season2022']=0;B['season2022']=1
# player IDs overlap across seasons; keep same nflId category can account repeated players, games unique.
pool=pd.concat([A,B],ignore_index=True)
rhs=['elapsed_within_s','season2022','elapsed_within_s:season2022']+controls+['position_OLB','C(nflId_cat)','C(gameId_cat)']
m=smf.ols('target_delta_v_0_1s ~ '+' + '.join(rhs),pool).fit()
g1=pd.factorize(pool.nflId_cat)[0]; g2=pd.factorize(pool.gameId_cat)[0]; cov_all,_,_=cov_cluster_2groups(m,g1,g2)
names=list(m.params.index);j=names.index('elapsed_within_s:season2022');b=float(m.params.iloc[j]);se=float(np.sqrt(max(cov_all[j,j],0)));lo=b-1.96*se;hi=b+1.96*se;p=2*(1-norm.cdf(abs(b/se))) if se>0 else np.nan
pd.DataFrame([{'term':'recovery_slope_difference_2022_minus_2021_mps_per_s','estimate':b,'se_two_way_cluster':se,'ci_low':lo,'ci_high':hi,'p':p,'n':len(pool),'players':pool.nflId.nunique(),'games':pool.gameId.nunique()}]).to_csv(OUT/'stage2j_pooled_recovery_season_interaction_v1.0.csv',index=False)
print('interaction',b,se,lo,hi,p)
