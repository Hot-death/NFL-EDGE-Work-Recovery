#!/usr/bin/env python3
import argparse, hashlib, json
from pathlib import Path
import pandas as pd

EXPECTED_SHA="179d1d72d5656c4fe22fab6dae6f49e8b5738fc73a4d5fa23a5b7c3723609ceb"

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--gate1f', required=True)
    ap.add_argument('--development-master', required=True)
    ap.add_argument('--out', required=True)
    a=ap.parse_args()
    gpath=Path(a.gate1f); out=Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sha=sha256(gpath)
    g=pd.read_csv(gpath, low_memory=False)
    d=pd.read_csv(a.development_master, low_memory=False)
    week_col='current_week'
    ready='primary_scalar_ready'
    if week_col not in g or ready not in g: raise SystemExit('STOP: required Gate1F columns missing')
    mask=pd.to_numeric(g[week_col],errors='coerce').isin([6,7,8]) & g[ready].astype(str).str.lower().isin(['true','1'])
    h=g.loc[mask].copy()
    players=set(pd.to_numeric(h['nflId'],errors='coerce').dropna().astype(int))
    dev_players=set(pd.to_numeric(d['nflId'],errors='coerce').dropna().astype(int))
    unseen=players-dev_players
    unseen_pairs=int(pd.to_numeric(h['nflId'],errors='coerce').isin(unseen).sum())
    keycols=[c for c in ['gameId','current_playId','nflId'] if c in h]
    dup=int(h.duplicated(keycols).sum()) if len(keycols)==3 else None
    result={
      'gate1f_sha256':sha,
      'gate1f_sha_match':sha==EXPECTED_SHA,
      'holdout_pairs':len(h),
      'holdout_players':len(players),
      'unseen_players':len(unseen),
      'unseen_pairs':unseen_pairs,
      'duplicate_keys':dup,
      'weeks':sorted(pd.to_numeric(h[week_col],errors='coerce').dropna().astype(int).unique().tolist()),
    }
    result['release_gate_pass']=(sha==EXPECTED_SHA and len(h)==4196 and len(players)==199 and len(unseen)==22 and unseen_pairs==88 and dup==0 and result['weeks']==[6,7,8])
    (out/'holdout_release_input_check_v1.0.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    if not result['release_gate_pass']: raise SystemExit('HOLDOUT RELEASE GATE: FAIL')
    print('HOLDOUT RELEASE GATE: PASS')
if __name__=='__main__': main()
