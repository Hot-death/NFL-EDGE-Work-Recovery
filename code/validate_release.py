#!/usr/bin/env python3
"""Validate corrected publication-facing aggregate release values.

This script checks the public result layer. It does not refit every historical model.
"""
from pathlib import Path
import csv, math, re
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'results'
def read_csv(name):
    with (R/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def as_float(x):return float(str(x).strip().replace(',','').replace('−','-').replace('+',''))
def close(label,got,exp,tol=1e-12):
    if not math.isclose(float(got),float(exp),rel_tol=0,abs_tol=tol):raise AssertionError(f'{label}: expected {exp}, observed {got}')
required=['main_table_1.csv','main_table_2.csv','core_results.csv','final_claim_registry.csv','supplementary_table_S4.csv','supplementary_table_S5.csv','supplementary_table_S6.csv','supplementary_table_S7.csv','supplementary_table_S8.csv','supplementary_table_S10.csv','supplementary_table_S12.csv','supplementary_table_S13.csv','supplementary_table_S14.csv']
missing=[x for x in required if not (R/x).exists()]
if missing:raise SystemExit('FAIL: missing required files: '+', '.join(missing))
# Predictive values already SI-converted.
s4={r['GAM block']:r for r in read_csv('supplementary_table_S4.csv')}
close('S4 M0 RMSE',as_float(s4['M0']['RMSE (m/s)']),.7535);close('S4 M1 RMSE',as_float(s4['M1']['RMSE (m/s)']),.6857);close('S4 M2 RMSE',as_float(s4['M2']['RMSE (m/s)']),.6685)
s5={r['Layer']:r for r in read_csv('supplementary_table_S5.csv')}
close('S5 overall RMSE',as_float(s5['Overall']['RMSE (m/s)']),.6848);close('S5 overall MAE',as_float(s5['Overall']['MAE (m/s)']),.5433);close('S5 OOS R2',as_float(s5['Overall']['OOS R²']),.2651);close('S5 calibration',as_float(s5['Overall']['Calibration slope']),1.0009)
# Corrected Stage 2E primary contrast.
s6={r[next(iter(r))]:r for r in read_csv('supplementary_table_S6.csv')}
key=[k for k in s6 if 'Final W1–W8 M6 Student-t refit' in k][0]
row=s6[key]; cols=list(row)
close('S6 primary contrast',as_float(row[cols[1]]),.0431)
if '+0.0240 to +0.0625' not in row[cols[2]]:raise AssertionError('S6 corrected CrI mismatch')
# Reliability.
s7={r['Support threshold']:r for r in read_csv('supplementary_table_S7.csv')};r20=s7['≥20 observations/half']
pearson=re.search(r'[-+−]?\d+\.\d+',r20['Pearson r (95% CI)']).group(0).replace('−','-');icc=re.search(r'[-+−]?\d+\.\d+',r20['ICC(3,1) (95% CI)']).group(0).replace('−','-')
close('S7 Pearson',pearson,.135);close('S7 ICC',icc,.118);close('S7 sign concordance',r20['Sign concordance'].replace('%',''),52.7)
# Pressure ORs unaffected.
s8={(r['Layer'],r['Sample']):r for r in read_csv('supplementary_table_S8.csv')};close('S8 dev OR',s8[('Primary Bayesian','W1–5 development')]['ΔV odds ratio'],1.094);close('S8 seen OR',s8[('Primary Bayesian','W6–8 seen players')]['ΔV odds ratio'],1.304)
# S10 corrected between-drive reset only.
s10={r['Term']:r for r in read_csv('supplementary_table_S10.csv')};bd=s10['Between-drive reset']
close('S10 W1-5 between-drive',as_float(bd['W1–5 coef (m/s)']),-.142);close('S10 W6-8 between-drive',as_float(bd['W6–8 coef (m/s)']),-.134)
# Cross-season predictive values already SI-converted.
s12={r['Evaluation']:r for r in read_csv('supplementary_table_S12.csv')};r22=s12['2022 rolling W3–W9'];close('S12 M1',r22['M1 RMSE (m/s)'],.8089);close('S12 M2',r22['M2 RMSE (m/s)'],.8011);direct=s12['Direct 2021 W1–W5 → 2022 W1–W9'];close('S12 direct M1',direct['M1 RMSE (m/s)'],.8769);close('S12 direct M2',direct['M2 RMSE (m/s)'],.8357)
s13={r['Season/sample']:r for r in read_csv('supplementary_table_S13.csv')};close('S13 W1-5 OR',s13['2022 W1–5 independent']['ΔV odds ratio'],1.446);close('S13 W6-9 OR',s13['2022 W6–9 seen']['ΔV odds ratio'],1.449)
# Corrected harmonized/pooled recovery contrasts.
s14={r['Season']:r for r in read_csv('supplementary_table_S14.csv')};close('S14 2021',as_float(s14['2021 harmonized']['Elapsed-time contrast (m/s)']),.0252);close('S14 2022',as_float(s14['2022 independent']['Elapsed-time contrast (m/s)']),.0126);close('S14 pooled',as_float(s14['Pooled secondary']['Elapsed-time contrast (m/s)']),.0185)
if s14['Pooled secondary']['Pairs'].replace(',','')!='23761' or s14['Pooled secondary']['Players']!='315':raise AssertionError('S14 pooled counts mismatch')
claims={r['claim_id']:r for r in read_csv('final_claim_registry.csv')}; expected={'C01':'0.7535','C03':'0.6685','C04':'0.6848','C11':'+0.0431','C12':'+0.0240','C13':'+0.0625','C16':'0.118','C18':'1.094','C21':'0.8089','C22':'0.8011','C27':'1.446','C29':'+0.0252','C30':'+0.0126','C31':'+0.0185','C32':'23761'}
for cid,v in expected.items():
    if cid not in claims or claims[cid]['value']!=v:raise AssertionError(f'{cid}: claim-registry mismatch')
print('PASS: publication-facing aggregate tables match the corrected frozen values.')
print('PASS: final claim registry matches selected audit targets.')
print('NOTE: this validates release consistency; it does not claim complete historical model refitting.')
