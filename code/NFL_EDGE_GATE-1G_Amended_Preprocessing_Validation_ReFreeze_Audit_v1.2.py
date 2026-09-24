#!/usr/bin/env python3
"""
NFL EDGE Gate 1G — Amended Development-Only Preprocessing & Validation Re-Freeze Audit v1.2

v1.1 correction
---------------
Gate 1G v1.0 correctly created development-only player groups but then mapped
those development fold labels back onto rows from the locked W6–8 holdout for
players already seen in development. That did not leak holdout data into the
fold construction, but it violated the frozen governance requirement that final
holdout rows carry no development-fold assignment.

v1.1:
- assigns player_group_fold ONLY to development rows;
- uses deterministic greedy nflId grouping to balance development observation
  counts across five folds without splitting players;
- audits exact per-fold pair/player counts;
- audits position-fallback coverage for genuinely unseen holdout players.

Continuity
----------
Requires Gate 1F frozen:
- primary scalar cohort = same-drive scalar-ready pairs;
- development = Weeks 1–5;
- locked temporal holdout = Weeks 6–8;
- rolling temporal folds: W1–2→W3, W1–3→W4, W1–4→W5;
- secondary player-transportability audit = 5-fold grouped by nflId.

Scope
-----
Gate 1G freezes preprocessing governance only. It does NOT fit scientific models.
It does NOT inspect or optimize final holdout performance.
It does NOT estimate the dynamic carryover timescale.

Key rules
---------
1) No statistic used for preprocessing may be learned from Weeks 6–8.
2) Final-refit preprocessing parameters are learned from W1–5 only.
3) Temporal-CV preprocessing parameters are learned separately inside each
   rolling-origin training block.
4) Selected time-varying predictors use development/training-only player means
   for within-player decomposition.
5) Holdout seen players use frozen W1–5 player means; unseen players use frozen
   position-level W1–5 fallback means.
6) Structural prev2/prev3 history gaps are represented with availability flags
   and mean-fill only as a computational placeholder after the flag is created.
7) Categorical levels are frozen from the relevant training scope; unseen levels
   map to __OTHER__. Missing category values map to __MISSING__.
8) Functional basis/FPCA is NOT estimated here; later it must be learned inside
   development/training folds only.

Outputs
-------
Upload:
  gate1g_split_fold_assignment_v1.2.csv
  gate1g_preprocessing_parameters_v1.2.csv
  gate1g_centering_fallback_parameters_v1.2.csv
  gate1g_missingness_categorical_audit_v1.2.csv
  gate1g_qc_metrics_v1.2.csv
  gate1g_summary_v1.2.json
  gate1g_summary_v1.2.txt
"""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError:
    raise SystemExit("ERROR: pandas/numpy required. Install: python -m pip install pandas numpy")


DEV_WEEKS = {1,2,3,4,5}
HOLDOUT_WEEKS = {6,7,8}

# Time-varying predictors for within-/between-player decomposition.
CENTER_VARS = [
    "previous_delta_v_0_1s",
    "previous_displacement_1s",
    "previous_path_distance_1s",
    "previous_peak_speed_1s",
    "previous_peak_acceleration_1s",
    "elapsed_opportunity_s",
    "n_intervening_defensive_snaps_same_drive",
]

# Continuous variables for development-only scaling/imputation governance.
CONTINUOUS_VARS = [
    "height_inches",
    "weight_numeric",
    "previous_delta_v_0_1s",
    "previous_displacement_1s",
    "previous_path_distance_1s",
    "previous_peak_speed_1s",
    "previous_peak_acceleration_1s",
    "elapsed_opportunity_s",
    "n_intervening_defensive_snaps_same_drive",
    "intervening_active_defensive_snaps_all_game",
    "prev2_delta_v_0_1s",
    "prev3_delta_v_0_1s",
    "recent3_mean_delta_v_0_1s",
    "prior_observed_rush_count_game",
    "context_quarter",
    "context_down",
    "context_yardsToGo",
    "context_yardlineNumber",
    "context_preSnapHomeScore",
    "context_preSnapVisitorScore",
    "context_absoluteYardlineNumber",
    "context_defendersInBox",
    "context_gameClock_seconds",
]

CATEGORICAL_VARS = [
    "officialPosition",
    "context_possessionTeam",
    "context_defensiveTeam",
    "context_yardlineSide",
    "context_offenseFormation",
    "context_personnelO",
    "context_personnelD",
]

STRUCTURAL_HISTORY = ["prev2_delta_v_0_1s", "prev3_delta_v_0_1s"]

# Gate 1F v1.2 explicitly distinguishes:
# (a) no exact prior observed rush exists, versus
# (b) exact prior observed rush exists but its kinematic ΔV is unavailable.
HISTORY_EXISTENCE_FLAGS = {
    "prev2_delta_v_0_1s": "prev2_observed_rush_exists",
    "prev3_delta_v_0_1s": "prev3_observed_rush_exists",
}
HISTORY_KINEMATIC_AVAILABILITY_FLAGS = {
    "prev2_delta_v_0_1s": "prev2_delta_v_available",
    "prev3_delta_v_0_1s": "prev3_delta_v_available",
}


def sha256_file(path, chunk=16*1024*1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def norm_id(v):
    if pd.isna(v):
        return None
    s = str(v).strip()
    if re.fullmatch(r"-?\d+\.0", s):
        s = s[:-2]
    return s if s else None


def parse_height_inches(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip()
    m = re.fullmatch(r"(\d+)\s*[-']\s*(\d+)", s)
    if m:
        return float(int(m.group(1))*12 + int(m.group(2)))
    try:
        x = float(s)
        # Already inches if plausible.
        if 55 <= x <= 90:
            return x
    except Exception:
        pass
    return np.nan


def gameclock_seconds(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip()
    m = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    if not m:
        return np.nan
    if m.group(3) is None:
        return float(int(m.group(1))*60 + int(m.group(2)))
    return float(int(m.group(1))*3600 + int(m.group(2))*60 + int(m.group(3)))


def safe_mean(x):
    y = pd.to_numeric(x, errors="coerce").dropna()
    return float(y.mean()) if len(y) else np.nan


def safe_sd(x):
    y = pd.to_numeric(x, errors="coerce").dropna()
    return float(y.std(ddof=1)) if len(y) >= 2 else np.nan


def safe_median(x):
    y = pd.to_numeric(x, errors="coerce").dropna()
    return float(y.median()) if len(y) else np.nan


def rate(n,d):
    return round(n/d,6) if d else None


def scope_mask(df, scope):
    if scope == "FINAL_DEV_W1_5":
        return df["current_week_num"].isin(DEV_WEEKS)
    if scope == "TEMP_W3_TRAIN_W1_2":
        return df["current_week_num"].isin({1,2})
    if scope == "TEMP_W4_TRAIN_W1_3":
        return df["current_week_num"].isin({1,2,3})
    if scope == "TEMP_W5_TRAIN_W1_4":
        return df["current_week_num"].isin({1,2,3,4})
    raise ValueError(scope)


SCOPES = [
    "FINAL_DEV_W1_5",
    "TEMP_W3_TRAIN_W1_2",
    "TEMP_W4_TRAIN_W1_3",
    "TEMP_W5_TRAIN_W1_4",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate1f-pairs", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    source = Path(args.gate1f_pairs).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        raise SystemExit(f"ERROR: file not found: {source}")

    df = pd.read_csv(source, dtype={
        "gameId":"string","previous_playId":"string","current_playId":"string",
        "nflId":"string","gsis_id":"string"
    })
    if "primary_scalar_ready" not in df.columns:
        raise SystemExit("ERROR: Gate 1F file missing primary_scalar_ready")

    df["primary_scalar_ready"] = df["primary_scalar_ready"].astype(str).str.lower().eq("true")
    df["primary_functional_ready"] = df["primary_functional_ready"].astype(str).str.lower().eq("true")
    df = df[df["primary_scalar_ready"]].copy()

    df["current_week_num"] = pd.to_numeric(df["current_week"], errors="coerce").astype("Int64")
    if not df["current_week_num"].dropna().isin(range(1,9)).all():
        raise SystemExit("ERROR: unexpected/missing week in primary cohort")

    # Frozen split.
    df["split_role"] = np.where(
        df["current_week_num"].isin(DEV_WEEKS), "DEVELOPMENT",
        np.where(df["current_week_num"].isin(HOLDOUT_WEEKS), "LOCKED_HOLDOUT", "INVALID")
    )

    # Temporal validation labels inside development.
    def temporal_label(w):
        if w in (1,2):
            return "DEV_EARLY_TRAIN_ONLY"
        if w == 3:
            return "TEMPVAL_W3"
        if w == 4:
            return "TEMPVAL_W4"
        if w == 5:
            return "TEMPVAL_W5"
        return "LOCKED_HOLDOUT"
    df["temporal_role"] = df["current_week_num"].map(temporal_label)

    # Deterministic 5-fold player-group assignment, DEVELOPMENT ONLY.
    # Greedy bin-packing by development observation count balances fold sizes
    # while keeping every nflId wholly inside one fold.
    dev_rows = df[df["split_role"].eq("DEVELOPMENT")].copy()
    player_counts = (
        dev_rows.groupby("nflId").size()
        .reset_index(name="n_pairs")
        .sort_values(["n_pairs","nflId"], ascending=[False, True])
    )
    fold_pair_totals = {i: 0 for i in range(1,6)}
    fold_player_totals = {i: 0 for i in range(1,6)}
    group_fold_map = {}
    for pid, n_pairs in player_counts[["nflId","n_pairs"]].itertuples(index=False, name=None):
        fold = min(
            fold_pair_totals,
            key=lambda k: (fold_pair_totals[k], fold_player_totals[k], k)
        )
        group_fold_map[norm_id(pid)] = fold
        fold_pair_totals[fold] += int(n_pairs)
        fold_player_totals[fold] += 1

    df["player_group_fold"] = np.nan
    dev_mask = df["split_role"].eq("DEVELOPMENT")
    df.loc[dev_mask, "player_group_fold"] = (
        df.loc[dev_mask, "nflId"].map(norm_id).map(group_fold_map)
    )
    # ALL locked-holdout rows remain blank, including seen players.

    # Basic derived fields.
    df["height_inches"] = df["height"].map(parse_height_inches) if "height" in df.columns else np.nan
    df["weight_numeric"] = pd.to_numeric(df["weight"], errors="coerce") if "weight" in df.columns else np.nan
    df["context_gameClock_seconds"] = df["context_gameClock"].map(gameclock_seconds) if "context_gameClock" in df.columns else np.nan

    # Gate 1F v1.2 already carries exact history-semantics flags.
    # Validate them instead of recreating a single ambiguous "available" state.
    for v in STRUCTURAL_HISTORY:
        exists_col = HISTORY_EXISTENCE_FLAGS[v]
        avail_col = HISTORY_KINEMATIC_AVAILABILITY_FLAGS[v]
        if exists_col not in df.columns or avail_col not in df.columns:
            raise SystemExit(
                f"ERROR: amended Gate 1F input missing {exists_col} or {avail_col}"
            )
        df[exists_col] = df[exists_col].astype(str).str.lower().eq("true")
        df[avail_col] = df[avail_col].astype(str).str.lower().eq("true")
        numeric_available = pd.to_numeric(df[v], errors="coerce").notna()
        if not (numeric_available == df[avail_col]).all():
            raise SystemExit(
                f"ERROR: {v} nonmissing status disagrees with {avail_col}"
            )
        if (df[avail_col] & ~df[exists_col]).any():
            raise SystemExit(
                f"ERROR: {avail_col}=True where {exists_col}=False"
            )

    if "recent3_delta_valid_n" not in df.columns:
        raise SystemExit("ERROR: amended Gate 1F input missing recent3_delta_valid_n")
    expected_recent_n = (
        pd.to_numeric(df["previous_delta_v_0_1s"], errors="coerce").notna().astype(int)
        + df["prev2_delta_v_available"].astype(int)
        + df["prev3_delta_v_available"].astype(int)
    )
    actual_recent_n = pd.to_numeric(df["recent3_delta_valid_n"], errors="coerce")
    if not (expected_recent_n == actual_recent_n).all():
        raise SystemExit("ERROR: recent3_delta_valid_n disagrees with exact lag availability")

    # ------------------------------------------------------------
    # 1) Split/fold assignment output
    # ------------------------------------------------------------
    assign_cols = [
        "gameId","current_playId","nflId","gsis_id","officialPosition",
        "current_week_num","split_role","temporal_role","player_group_fold",
        "primary_scalar_ready","primary_functional_ready",
    ]
    df[assign_cols].to_csv(out/"gate1g_split_fold_assignment_v1.2.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------
    # 2) Development/training-scope preprocessing parameters
    # ------------------------------------------------------------
    param_rows = []
    for scope in SCOPES:
        train = df[scope_mask(df, scope)].copy()
        for v in CONTINUOUS_VARS:
            if v not in train.columns:
                continue
            x = pd.to_numeric(train[v], errors="coerce")
            param_rows.append({
                "scope":scope,
                "field":v,
                "parameter_type":"CONTINUOUS",
                "n_training":int(len(train)),
                "n_nonmissing":int(x.notna().sum()),
                "missing_rate":rate(int(x.isna().sum()),len(train)),
                "mean":safe_mean(x),
                "sd":safe_sd(x),
                "median":safe_median(x),
                "imputation_rule":"EXISTENCE_FLAG_PLUS_KINEMATIC_AVAILABILITY_FLAG_THEN_TRAIN_MEAN_PLACEHOLDER" if v in STRUCTURAL_HISTORY else "TRAIN_MEDIAN_IF_REQUIRED",
                "scaling_rule":"(x - train_mean) / train_sd; sd=0 => 0",
            })
        for v in CATEGORICAL_VARS:
            if v not in train.columns:
                continue
            x = train[v].astype("string")
            x = x.fillna("__MISSING__").replace({"":"__MISSING__"})
            levels = sorted(x.dropna().unique().tolist())
            param_rows.append({
                "scope":scope,
                "field":v,
                "parameter_type":"CATEGORICAL",
                "n_training":int(len(train)),
                "n_nonmissing":int((x!="__MISSING__").sum()),
                "missing_rate":rate(int((x=="__MISSING__").sum()),len(train)),
                "mean":"",
                "sd":"",
                "median":"",
                "imputation_rule":"MISSING->__MISSING__; unseen->__OTHER__",
                "scaling_rule":"levels=" + "|".join(levels),
            })
    params = pd.DataFrame(param_rows)
    params.to_csv(out/"gate1g_preprocessing_parameters_v1.2.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------
    # 3) Player means + position fallback means for selected variables
    # ------------------------------------------------------------
    center_rows = []
    for scope in SCOPES:
        train = df[scope_mask(df, scope)].copy()
        for v in CENTER_VARS:
            if v not in train.columns:
                continue
            train[v] = pd.to_numeric(train[v], errors="coerce")
            player_means = (
                train.groupby(["nflId","officialPosition"], dropna=False)[v]
                .agg(["mean","count"]).reset_index()
            )
            for _,r in player_means.iterrows():
                if pd.notna(r["mean"]):
                    center_rows.append({
                        "scope":scope,
                        "field":v,
                        "level":"PLAYER",
                        "nflId":norm_id(r["nflId"]),
                        "officialPosition":r["officialPosition"],
                        "n_training":int(r["count"]),
                        "frozen_mean":float(r["mean"]),
                        "use_rule":"seen player -> subtract this mean",
                    })
            pos_means = train.groupby("officialPosition", dropna=False)[v].agg(["mean","count"]).reset_index()
            for _,r in pos_means.iterrows():
                if pd.notna(r["mean"]):
                    center_rows.append({
                        "scope":scope,
                        "field":v,
                        "level":"POSITION_FALLBACK",
                        "nflId":"",
                        "officialPosition":r["officialPosition"],
                        "n_training":int(r["count"]),
                        "frozen_mean":float(r["mean"]),
                        "use_rule":"unseen player -> subtract position-level development mean",
                    })
            gmean = safe_mean(train[v])
            if pd.notna(gmean):
                center_rows.append({
                    "scope":scope,
                    "field":v,
                    "level":"GLOBAL_FALLBACK",
                    "nflId":"",
                    "officialPosition":"",
                    "n_training":int(train[v].notna().sum()),
                    "frozen_mean":float(gmean),
                    "use_rule":"only if position fallback unavailable",
                })
    centers = pd.DataFrame(center_rows)
    centers.to_csv(out/"gate1g_centering_fallback_parameters_v1.2.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------
    # 4) Missingness + categorical holdout application audit
    #    Counts are audit-only; they DO NOT alter preprocessing rules.
    # ------------------------------------------------------------
    dev = df[df["split_role"].eq("DEVELOPMENT")].copy()
    hold = df[df["split_role"].eq("LOCKED_HOLDOUT")].copy()
    audit_rows = []

    for v in CONTINUOUS_VARS:
        if v not in df.columns:
            continue
        dx = pd.to_numeric(dev[v], errors="coerce")
        hx = pd.to_numeric(hold[v], errors="coerce")
        audit_rows.append({
            "field":v,
            "type":"CONTINUOUS",
            "development_n":len(dev),
            "development_missing":int(dx.isna().sum()),
            "development_missing_rate":rate(int(dx.isna().sum()),len(dev)),
            "holdout_n":len(hold),
            "holdout_missing":int(hx.isna().sum()),
            "holdout_missing_rate":rate(int(hx.isna().sum()),len(hold)),
            "unseen_holdout_levels":"",
            "handling":"separate prior-rush existence flag + kinematic-availability flag; train-mean placeholder only after flags" if v in STRUCTURAL_HISTORY else "development-median if model requires complete input",
            "decision_source":"development only",
        })

    for v in CATEGORICAL_VARS:
        if v not in df.columns:
            continue
        dx = dev[v].astype("string").fillna("__MISSING__").replace({"":"__MISSING__"})
        hx = hold[v].astype("string").fillna("__MISSING__").replace({"":"__MISSING__"})
        dev_levels = set(dx.unique().tolist())
        unseen = sorted(set(hx.unique().tolist()) - dev_levels)
        audit_rows.append({
            "field":v,
            "type":"CATEGORICAL",
            "development_n":len(dev),
            "development_missing":int((dx=="__MISSING__").sum()),
            "development_missing_rate":rate(int((dx=="__MISSING__").sum()),len(dev)),
            "holdout_n":len(hold),
            "holdout_missing":int((hx=="__MISSING__").sum()),
            "holdout_missing_rate":rate(int((hx=="__MISSING__").sum()),len(hold)),
            "unseen_holdout_levels":"|".join(unseen),
            "handling":"missing->__MISSING__; unseen->__OTHER__",
            "decision_source":"development rule fixed before holdout application",
        })

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(out/"gate1g_missingness_categorical_audit_v1.2.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------
    # 5) QC / freeze checks
    # ------------------------------------------------------------
    split_valid = bool(set(df["split_role"].unique()) <= {"DEVELOPMENT","LOCKED_HOLDOUT"})
    dev_n = int((df["split_role"]=="DEVELOPMENT").sum())
    hold_n = int((df["split_role"]=="LOCKED_HOLDOUT").sum())
    dev_player_n = int(df.loc[df["split_role"].eq("DEVELOPMENT"),"nflId"].nunique())
    hold_player_n = int(df.loc[df["split_role"].eq("LOCKED_HOLDOUT"),"nflId"].nunique())

    hold_players = set(df.loc[df["split_role"].eq("LOCKED_HOLDOUT"),"nflId"].dropna())
    dev_player_set = set(df.loc[df["split_role"].eq("DEVELOPMENT"),"nflId"].dropna())
    unseen_players = hold_players - dev_player_set
    unseen_holdout = df.loc[
        df["split_role"].eq("LOCKED_HOLDOUT") & df["nflId"].isin(unseen_players)
    ].copy()
    unseen_pairs = int(len(unseen_holdout))

    # Every genuinely unseen holdout player must have a development position-level
    # fallback mean for each centered predictor. This is an audit only.
    final_centers = centers[centers["scope"].eq("FINAL_DEV_W1_5")].copy()
    pos_fallback_keys = set(
        (str(r["field"]), str(r["officialPosition"]))
        for _, r in final_centers[
            final_centers["level"].eq("POSITION_FALLBACK")
        ].iterrows()
    )
    fallback_checks = []
    for _, rr in unseen_holdout[["officialPosition"]].drop_duplicates().iterrows():
        pos = str(rr["officialPosition"])
        for v in CENTER_VARS:
            fallback_checks.append((v, pos) in pos_fallback_keys)
    unseen_position_fallback_complete = bool(all(fallback_checks)) if fallback_checks else True

    group_fold_ok = bool(
        df.loc[df["split_role"].eq("DEVELOPMENT"),"player_group_fold"].notna().all()
        and df.loc[df["split_role"].eq("DEVELOPMENT"),"player_group_fold"].isin([1,2,3,4,5]).all()
    )
    holdout_fold_blank = bool(df.loc[df["split_role"].eq("LOCKED_HOLDOUT"),"player_group_fold"].isna().all())

    expected_temp = {3:"TEMPVAL_W3",4:"TEMPVAL_W4",5:"TEMPVAL_W5"}
    temporal_ok = True
    for w,label in expected_temp.items():
        if not df.loc[df["current_week_num"].eq(w),"temporal_role"].eq(label).all():
            temporal_ok = False

    # Ensure preprocessing scope rows are learned only from permitted weeks.
    scope_counts = {
        "FINAL_DEV_W1_5": int(scope_mask(df,"FINAL_DEV_W1_5").sum()),
        "TEMP_W3_TRAIN_W1_2": int(scope_mask(df,"TEMP_W3_TRAIN_W1_2").sum()),
        "TEMP_W4_TRAIN_W1_3": int(scope_mask(df,"TEMP_W4_TRAIN_W1_3").sum()),
        "TEMP_W5_TRAIN_W1_4": int(scope_mask(df,"TEMP_W5_TRAIN_W1_4").sum()),
    }

    qc_rows = [
        ["Primary scalar cohort size", dev_n+hold_n, 12086, dev_n+hold_n == 12086, "Must reproduce amended Gate 1F v1.2 cohort"],
        ["Development W1–5 pair count", dev_n, 7890, dev_n == 7890, "Amended frozen split"],
        ["Locked holdout W6–8 pair count", hold_n, 4196, hold_n == 4196, "Amended frozen split"],
        ["Development players", dev_player_n, 223, dev_player_n == 223, "Frozen split"],
        ["Holdout players", hold_player_n, 199, hold_player_n == 199, "Frozen split"],
        ["Unseen holdout players", len(unseen_players), 22, len(unseen_players) == 22, "Audit-only"],
        ["Unseen holdout pairs", unseen_pairs, 88, unseen_pairs == 88, "Audit-only"],
        ["Development group-fold assignment valid", int(group_fold_ok), 1, group_fold_ok, "5-fold nflId grouped"],
        ["Holdout has no development group-fold assignment", int(holdout_fold_blank), 1, holdout_fold_blank, "All W6–8 rows remain outside tuning folds"],
        ["Unseen holdout position-fallback coverage complete", int(unseen_position_fallback_complete), 1, unseen_position_fallback_complete, "Every centered predictor has a development position fallback"],
        ["Temporal validation labels reproducible", int(temporal_ok), 1, temporal_ok, "W3/W4/W5 rolling-origin validation"],
        ["Split roles valid", int(split_valid), 1, split_valid, "Only DEVELOPMENT or LOCKED_HOLDOUT"],
    ]
    for fold in range(1,6):
        observed_pairs = int(
            df.loc[
                df["split_role"].eq("DEVELOPMENT")
                & df["player_group_fold"].eq(fold)
            ].shape[0]
        )
        observed_players = int(
            df.loc[
                df["split_role"].eq("DEVELOPMENT")
                & df["player_group_fold"].eq(fold),
                "nflId"
            ].nunique()
        )
        qc_rows.append([
            f"Development player-group fold {fold} pair count",
            observed_pairs,
            fold_pair_totals[fold],
            observed_pairs == fold_pair_totals[fold],
            "Deterministic grouped-fold balance"
        ])
        qc_rows.append([
            f"Development player-group fold {fold} player count",
            observed_players,
            fold_player_totals[fold],
            observed_players == fold_player_totals[fold],
            "No player split across folds"
        ])

    fold_range = max(fold_pair_totals.values()) - min(fold_pair_totals.values())
    qc_rows.append([
        "Development player-group fold pair-count imbalance",
        int(fold_range),
        0,
        fold_range == 0,
        "Deterministic greedy grouping yields exact balance on amended development cohort"
    ])

    for scope,count in scope_counts.items():
        qc_rows.append([f"{scope} training-row count", count, count, True, "Recorded for reproducibility"])

    qc_df = pd.DataFrame(qc_rows, columns=["metric","observed","expected","pass","note"])
    qc_df["status"] = np.where(qc_df["pass"], "PASS", "FAIL")
    qc_df.to_csv(out/"gate1g_qc_metrics_v1.2.csv", index=False, encoding="utf-8-sig")

    technical_pass = bool(qc_df["pass"].all())

    # ------------------------------------------------------------
    # 6) Summary
    # ------------------------------------------------------------
    structural_missing = {}
    for v in STRUCTURAL_HISTORY:
        if v in dev.columns:
            exists_col = HISTORY_EXISTENCE_FLAGS[v]
            avail_col = HISTORY_KINEMATIC_AVAILABILITY_FLAGS[v]
            no_event = int((~dev[exists_col]).sum())
            event_no_kinematic = int((dev[exists_col] & ~dev[avail_col]).sum())
            available = int(dev[avail_col].sum())
            structural_missing[v] = {
                "development_no_prior_observed_rush_n": no_event,
                "development_prior_rush_exists_but_delta_unavailable_n": event_no_kinematic,
                "development_delta_available_n": available,
                "development_total_missing_delta_n": no_event + event_no_kinematic,
                "development_total_missing_delta_rate": rate(no_event + event_no_kinematic, len(dev)),
                "rule":"separate existence and kinematic-availability flags; training-scope mean placeholder only after flags",
            }

    recent3_distribution = {
        str(int(k)): int(v)
        for k,v in pd.to_numeric(dev["recent3_delta_valid_n"], errors="coerce")
        .value_counts(dropna=False).sort_index().items()
        if pd.notna(k)
    }

    summary = {
        "audit_version":"1.2",
        "stage":"GATE-1G",
        "purpose":"development-only preprocessing and validation freeze; no scientific model fitting",
        "input":{"gate1f_pairs":{"path":str(source),"sha256":sha256_file(source)}},
        "frozen_split":{
            "development_weeks":[1,2,3,4,5],
            "holdout_weeks":[6,7,8],
            "development_pairs":dev_n,
            "holdout_pairs":hold_n,
            "development_players":dev_player_n,
            "holdout_players":hold_player_n,
            "unseen_holdout_players":len(unseen_players),
            "unseen_holdout_pairs":unseen_pairs,
        },
        "temporal_folds":[
            {"train_weeks":[1,2],"validation_week":3},
            {"train_weeks":[1,2,3],"validation_week":4},
            {"train_weeks":[1,2,3,4],"validation_week":5},
        ],
        "player_group_audit":{
            "folds":5,
            "group":"nflId",
            "development_only":True,
            "assignment_algorithm":"deterministic greedy balance by development pair count; no player splitting",
            "pair_counts":{str(k):int(v) for k,v in fold_pair_totals.items()},
            "player_counts":{str(k):int(v) for k,v in fold_player_totals.items()},
            "holdout_fold_labels_blank":bool(holdout_fold_blank),
            "unseen_position_fallback_complete":bool(unseen_position_fallback_complete)
        },
        "preprocessing_rules":{
            "final_refit_parameters":"learn W1–5 only",
            "temporal_fold_parameters":"refit inside each rolling-origin training block",
            "within_player_centering":"training-scope player mean; unseen player -> position fallback -> global fallback",
            "categoricals":"train-scope levels; missing->__MISSING__; unseen->__OTHER__",
            "structural_history":structural_missing,
            "recent3_delta_valid_n_distribution_development":recent3_distribution,
            "functional_basis":"not estimated here; later training-fold only",
            "dynamic_timescale":"still locked",
        },
        "technical_gate_pass":technical_pass,
        "scientific_model_development_authorized":False,
        "scientific_model_development_blocker":"Stage 2A-0 external augmentation must be re-frozen on the amended development universe, then the exact Stage 2A model/feature protocol must be frozen.",
        "locked_holdout_evaluation_authorized":False,
        "dynamic_timescale_optimization_authorized":False,
    }
    (out/"gate1g_summary_v1.2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "NFL EDGE Gate 1G — Amended Development-Only Preprocessing & Validation Re-Freeze Audit v1.2",
        "=================================================================================",
        f"Development W1–5: {dev_n} pairs / {dev_player_n} players",
        f"Locked holdout W6–8: {hold_n} pairs / {hold_player_n} players",
        f"Unseen holdout: {len(unseen_players)} players / {unseen_pairs} pairs",
        f"Temporal folds reproducible: {temporal_ok}",
        f"Development player-group folds valid: {group_fold_ok}",
        f"Development fold pair counts: {fold_pair_totals}",
        f"Development fold player counts: {fold_player_totals}",
        f"Holdout excluded from group folds: {holdout_fold_blank}",
        f"Unseen-player position fallback complete: {unseen_position_fallback_complete}",
        f"Technical gate PASS: {technical_pass}",
        "Scientific model development authorized: False",
        "Reason: Stage 2A-0 external augmentation re-freeze + Stage 2A model/feature protocol freeze still required",
        "Locked holdout evaluation authorized: False",
        "Dynamic-timescale optimization authorized: False",
        "",
        "Generated outputs:",
        "  gate1g_split_fold_assignment_v1.2.csv",
        "  gate1g_preprocessing_parameters_v1.2.csv",
        "  gate1g_centering_fallback_parameters_v1.2.csv",
        "  gate1g_missingness_categorical_audit_v1.2.csv",
        "  gate1g_qc_metrics_v1.2.csv",
        "  gate1g_summary_v1.2.json",
        "  gate1g_summary_v1.2.txt",
    ]
    (out/"gate1g_summary_v1.2.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
