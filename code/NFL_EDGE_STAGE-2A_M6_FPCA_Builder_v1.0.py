#!/usr/bin/env python3
"""
NFL EDGE Stage 2A M6 FPCA Builder v1.0
Development-only functional-history embedding.

This script DOES NOT fit an outcome model and DOES NOT inspect W6-W8 performance.
It builds outer-fold-specific training-only FPCA representations for the
immediately previous strict 0-1.5 s pass-rush trajectory.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

EXPECTED_MASTER_SHA="0545f64e2983c54fbdd69da56302a3072b817d7fbbe333873225ccdadc9d3e2f"
EXPECTED_TRAJ_SHA="502b182b50a5f35f091d0b4f1e8186287f9d5a8c8b43d6792381a37a1c828a11"
EXPECTED_MASTER_ROWS=7890
EXPECTED_PREV_TRAJ_SUPPORT=7888
OFFSETS=list(range(16))
CHANNELS=[("dx_from_snap","dx_from_snap"),("dy_from_snap","dy_from_snap"),("speed","s"),("acceleration","a")]
FOLDS=[([1,2],3),([1,2,3],4),([1,2,3,4],5)]
KEY=["gameId","current_playId","nflId"]

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def norm_id(x):
    if pd.isna(x): return None
    s=str(x).strip()
    if s.endswith(".0"):
        try: return str(int(float(s)))
        except Exception: pass
    return s

def require_columns(df, cols, label):
    miss=[c for c in cols if c not in df.columns]
    if miss:
        raise SystemExit(f"ERROR: {label} missing required columns: {miss}")

def read_trajectory(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except Exception as e:
        raise SystemExit(
            "ERROR: trajectory parquet could not be read. Install a parquet engine first, "
            "for example: python -m pip install pyarrow==25.0.1\n"
            f"Original error: {type(e).__name__}: {e}"
        )

def build_trajectory_matrix(tr: pd.DataFrame):
    required=["_game","_play","_nfl","_offset","t_from_snap_s","dx_from_snap","dy_from_snap","s","a"]
    require_columns(tr,required,"trajectory")
    tr=tr.copy()
    for c in ["_game","_play","_nfl"]:
        tr[c]=tr[c].map(norm_id)
    tr["_offset"]=pd.to_numeric(tr["_offset"],errors="coerce")
    tr["t_from_snap_s"]=pd.to_numeric(tr["t_from_snap_s"],errors="coerce")
    for _,src in CHANNELS:
        tr[src]=pd.to_numeric(tr[src],errors="coerce")

    dup=int(tr.duplicated(["_game","_play","_nfl","_offset"]).sum())
    if dup:
        raise SystemExit(f"ERROR: duplicate trajectory key-offset rows: {dup}")

    rows={}
    audit=[]
    for key,g in tr.groupby(["_game","_play","_nfl"],sort=False):
        g=g.sort_values("_offset")
        offs=g["_offset"].dropna().astype(int).tolist()
        exact=(offs==OFFSETS)
        finite=bool(np.isfinite(g[[src for _,src in CHANNELS]].to_numpy(float)).all()) if len(g)==16 else False
        time_ok=False
        if len(g)==16:
            expected=np.arange(16)/10.0
            time_ok=bool(np.allclose(g["t_from_snap_s"].to_numpy(float),expected,atol=1e-9,rtol=0))
        ok=(len(g)==16 and exact and finite and time_ok)
        audit.append((*key,len(g),exact,finite,time_ok,ok))
        if ok:
            vec=[]
            for _,src in CHANNELS:
                vec.extend(g[src].to_numpy(float).tolist())
            rows[key]=np.asarray(vec,dtype=float)
    audit_df=pd.DataFrame(audit,columns=["gameId","playId","nflId","n_frames","offsets_exact","channels_finite","time_grid_exact","strict_ok"])
    return rows,audit_df

def standardize_by_channel(X_train, X_apply):
    Xtr=X_train.copy().astype(float)
    Xap=X_apply.copy().astype(float)
    params=[]
    for ci,(name,_) in enumerate(CHANNELS):
        lo=ci*16; hi=(ci+1)*16
        vals=Xtr[:,lo:hi].reshape(-1)
        mean=float(np.mean(vals))
        sd=float(np.std(vals,ddof=0))
        if not np.isfinite(sd) or sd<=0:
            raise SystemExit(f"ERROR: non-positive training SD for channel {name}: {sd}")
        Xtr[:,lo:hi]=(Xtr[:,lo:hi]-mean)/sd
        Xap[:,lo:hi]=(Xap[:,lo:hi]-mean)/sd
        params.append({"channel":name,"mean":mean,"sd":sd})
    return Xtr,Xap,params

def deterministic_sign(pca, train_scores, apply_scores):
    comps=pca.components_.copy()
    train=train_scores.copy()
    apply=apply_scores.copy()
    flips=[]
    for j in range(comps.shape[0]):
        k=int(np.argmax(np.abs(comps[j])))
        flip=-1.0 if comps[j,k] < 0 else 1.0
        comps[j]*=flip; train[:,j]*=flip; apply[:,j]*=flip
        flips.append({"component":j+1,"largest_abs_loading_index":k,"sign_multiplier":flip})
    return comps,train,apply,flips

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--trajectory",required=True)
    ap.add_argument("--master",required=True)
    ap.add_argument("--out-dir",required=True)
    args=ap.parse_args()

    traj_path=Path(args.trajectory)
    master_path=Path(args.master)
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)

    if sha256(traj_path)!=EXPECTED_TRAJ_SHA:
        raise SystemExit("ERROR: trajectory SHA256 does not match frozen v1.1 artifact.")
    if sha256(master_path)!=EXPECTED_MASTER_SHA:
        raise SystemExit("ERROR: development master SHA256 does not match frozen FIT01A artifact.")

    master=pd.read_csv(master_path,low_memory=False)
    require_columns(master,["gameId","previous_playId","current_playId","nflId","current_week"],"development master")
    if len(master)!=EXPECTED_MASTER_ROWS:
        raise SystemExit(f"ERROR: development master row count {len(master)} != {EXPECTED_MASTER_ROWS}")

    master=master.copy()
    for c in ["gameId","previous_playId","current_playId","nflId"]:
        master[c]=master[c].map(norm_id)
    master["current_week"]=pd.to_numeric(master["current_week"],errors="coerce").astype("Int64")
    if not master["current_week"].between(1,5).all():
        raise SystemExit("ERROR: master contains rows outside W1-W5.")

    tr=read_trajectory(traj_path)
    traj_map,traj_audit=build_trajectory_matrix(tr)
    traj_audit.to_csv(out/"m6_trajectory_structure_audit_v1.0.csv",index=False,encoding="utf-8-sig")

    prev_keys=list(zip(master["gameId"],master["previous_playId"],master["nflId"]))
    eligible=np.array([k in traj_map for k in prev_keys],dtype=bool)
    master["m6_previous_trajectory_available"]=eligible
    support=int(eligible.sum())
    if support!=EXPECTED_PREV_TRAJ_SUPPORT:
        raise SystemExit(f"ERROR: previous trajectory support {support} != frozen expectation {EXPECTED_PREV_TRAJ_SUPPORT}")

    support_df=master[KEY+["previous_playId","current_week","m6_previous_trajectory_available"]].copy()
    support_df.to_csv(out/"m6_common_support_keys_v1.0.csv",index=False,encoding="utf-8-sig")

    fold_summaries=[]
    for fold_id,(train_weeks,val_week) in enumerate(FOLDS,1):
        scope=master["current_week"].isin(train_weeks+[val_week]) & master["m6_previous_trajectory_available"]
        scoped=master.loc[scope].copy()
        train_mask=scoped["current_week"].isin(train_weeks).to_numpy()
        val_mask=scoped["current_week"].eq(val_week).to_numpy()
        if train_mask.sum()==0 or val_mask.sum()==0:
            raise SystemExit(f"ERROR: empty train/validation support in outer fold {fold_id}")

        X=np.vstack([traj_map[(r.gameId,r.previous_playId,r.nflId)] for r in scoped.itertuples(index=False)])
        Xtr_raw=X[train_mask]
        Xtr,Xall,scale_params=standardize_by_channel(Xtr_raw,X)

        max_comp=min(8,Xtr.shape[0]-1,Xtr.shape[1])
        if max_comp<2:
            raise SystemExit(f"ERROR: insufficient rank for fold {fold_id}")
        pca=PCA(n_components=max_comp,svd_solver="full")
        train_scores=pca.fit_transform(Xtr)
        all_scores=pca.transform(Xall)
        comps,train_scores_signed,all_scores_signed,flips=deterministic_sign(pca,train_scores,all_scores)

        cum=np.cumsum(pca.explained_variance_ratio_)
        reach=np.where(cum>=0.90)[0]
        k=(int(reach[0])+1) if len(reach) else 8
        k=max(2,min(8,k))
        threshold_reached=bool(cum[min(k-1,len(cum)-1)]>=0.90)

        score_df=scoped[KEY+["previous_playId","current_week"]].copy()
        score_df["outer_fold"]=fold_id
        score_df["fold_role"]=np.where(train_mask,"train","validation")
        for j in range(8):
            score_df[f"M6_FPCA{j+1}"]=all_scores_signed[:,j] if j<all_scores_signed.shape[1] else np.nan
            score_df[f"M6_FPCA{j+1}_retained"]=(j<k)
        score_df.to_csv(out/f"m6_fpca_scores_outer{fold_id}_v1.0.csv",index=False,encoding="utf-8-sig")

        loading_rows=[]
        names=[]
        for cname,_ in CHANNELS:
            for off in OFFSETS:
                names.append(f"{cname}_t{off/10:.1f}s")
        for j in range(comps.shape[0]):
            for idx,val in enumerate(comps[j]):
                loading_rows.append({"outer_fold":fold_id,"component":j+1,"feature":names[idx],"loading":float(val),"retained":j<k})
        pd.DataFrame(loading_rows).to_csv(out/f"m6_fpca_loadings_outer{fold_id}_v1.0.csv",index=False,encoding="utf-8-sig")

        var_df=pd.DataFrame({
            "outer_fold":fold_id,
            "component":np.arange(1,max_comp+1),
            "explained_variance_ratio":pca.explained_variance_ratio_,
            "cumulative_explained_variance":cum,
            "retained":np.arange(1,max_comp+1)<=k
        })
        var_df.to_csv(out/f"m6_fpca_variance_outer{fold_id}_v1.0.csv",index=False,encoding="utf-8-sig")
        pd.DataFrame(scale_params).assign(outer_fold=fold_id).to_csv(out/f"m6_fpca_channel_scaling_outer{fold_id}_v1.0.csv",index=False,encoding="utf-8-sig")
        pd.DataFrame(flips).assign(outer_fold=fold_id).to_csv(out/f"m6_fpca_sign_audit_outer{fold_id}_v1.0.csv",index=False,encoding="utf-8-sig")

        fold_summaries.append({
            "outer_fold":fold_id,
            "train_weeks":train_weeks,
            "validation_week":val_week,
            "n_train_m6_support":int(train_mask.sum()),
            "n_validation_m6_support":int(val_mask.sum()),
            "k_retained":k,
            "variance_at_k":float(cum[k-1]),
            "threshold_90_reached":threshold_reached
        })

    summary={
        "stage":"STAGE-2A-M6-FPCA",
        "version":"v1.0",
        "status":"FEATURE_BUILD_COMPLETE",
        "development_master_rows":len(master),
        "m6_previous_trajectory_support":support,
        "w6_w8_used":False,
        "target_used_for_basis_learning":False,
        "common_support_comparator_required":True,
        "folds":fold_summaries
    }
    (out/"m6_fpca_build_summary_v1.0.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    pd.DataFrame(fold_summaries).to_csv(out/"m6_fpca_fold_summary_v1.0.csv",index=False,encoding="utf-8-sig")
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
