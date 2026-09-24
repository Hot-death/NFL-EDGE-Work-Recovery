#!/usr/bin/env python3
"""
NFL EDGE Gate 1F — Analysis-Ready Cohort, Covariate & Leakage Audit v1.0

Continuity
----------
This stage starts only after:
- Gate 1D: player-ID bridge, chronology, participation timeline and repeated-rush pairs frozen;
- Gate 1E: strict 0–1.0 s scalar anchor and strict 0–1.5 s functional trajectory window frozen.

Scope
-----
Gate 1F performs deterministic cohort construction, predictor provenance,
source-time/leakage auditing, and temporal split feasibility ONLY.

It does NOT fit, tune, rank, or interpret any scientific model.
It does NOT estimate a dynamic carryover/recovery timescale.
It does NOT use current-rush outcomes as predictors.

Primary repeated-effort layer
-----------------------------
Same-drive consecutive observed EDGE pass-rush pairs remain the frozen primary layer
for intervening-snap work history.

Secondary extension
-------------------
All same-game consecutive observed rush pairs are also reconstructed with an
all-game intervening active-defensive-snap count. This extension is audited and
reported separately; it does not replace the frozen same-drive primary layer.

Predictor blocks
----------------
1) Player/static context: nflId, position, height, weight (if available)
2) Current pre-snap context: only a strict whitelist from BDB plays.csv
3) Previous-rush kinematics: previous ΔV, displacement, path distance,
   peak speed, peak acceleration
4) Elapsed opportunity: previous-to-current ball_snap wall-clock interval
5) Intervening work: active defensive snaps strictly between previous/current
6) Raw recent history descriptors: prior-rush count and up to three previous ΔV values

Leakage rules
-------------
- All history sources must precede current snap.
- Current-rush kinematics/outcomes are target-side fields only.
- No passResult, sack/pressure result, playResult, penalty outcome, post-play yardage,
  PFF pressure/coverage result, or future observation may enter predictors.
- No global within-player centering is performed here.
- No dynamic-timescale optimization is performed here.

Outputs
-------
Upload:
  gate1f_analysis_ready_pairs_v1.0.csv
  gate1f_predictor_provenance_v1.0.csv
  gate1f_split_feasibility_v1.0.csv
  gate1f_qc_metrics_v1.0.csv
  gate1f_exclusion_ledger_v1.0.csv
  gate1f_summary_v1.0.json
  gate1f_summary_v1.0.txt

Local artifact:
  gate1f_analysis_ready_pairs_v1.0.parquet
"""

import argparse
import bisect
import csv
import hashlib
import json
import math
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError:
    raise SystemExit("ERROR: pandas/numpy required. Install: python -m pip install pandas numpy pyarrow")

try:
    import pyarrow.parquet as pq
except ImportError:
    raise SystemExit("ERROR: pyarrow required. Install: python -m pip install pyarrow")


SAFE_CURRENT_PLAY_CONTEXT = [
    "quarter",
    "down",
    "yardsToGo",
    "possessionTeam",
    "defensiveTeam",
    "yardlineSide",
    "yardlineNumber",
    "gameClock",
    "preSnapHomeScore",
    "preSnapVisitorScore",
    "absoluteYardlineNumber",
    "offenseFormation",
    "personnelO",
    "defendersInBox",
    "personnelD",
]

KNOWN_POSTPLAY_OR_LEAKAGE_FIELDS = {
    "passResult",
    "penaltyYards",
    "prePenaltyPlayResult",
    "playResult",
    "foulName1","foulNFLId1","foulName2","foulNFLId2","foulName3","foulNFLId3",
    "pff_playAction",
    "pff_passCoverage",
    "pff_passCoverageType",
    "dropBackType",
    "playDescription",
}


def sha256_file(path, chunk=16 * 1024 * 1024):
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
    if not s:
        return None
    if re.fullmatch(r"-?\d+\.0", s):
        s = s[:-2]
    return s


def parse_iso_utc(x):
    return pd.to_datetime(x, errors="coerce", utc=True)


def one_file(root, name):
    xs = sorted([p for p in root.rglob(name) if p.is_file()])
    if len(xs) != 1:
        raise SystemExit(f"ERROR: expected exactly one {name}, found {len(xs)}")
    return xs[0]


def extract_bdb(zip_path, work_dir):
    root = work_dir / "BDB2023_extracted"
    root.mkdir(parents=True, exist_ok=True)
    needed = ["plays.csv","players.csv"]
    if not all(list(root.rglob(x)) for x in needed):
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(root)
    return root


def rate(n, d):
    return round(n/d, 6) if d else None


def parse_relevant_members(raw, relevant_gsis):
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return []
    if isinstance(raw, (list, tuple, set, np.ndarray)):
        toks = [str(x).strip() for x in raw]
    else:
        toks = re.findall(r"[A-Za-z0-9-]+", str(raw))
    return [t for t in toks if t in relevant_gsis]


def count_between(sorted_values, lo, hi):
    """Strictly lo < x < hi."""
    if sorted_values is None or lo is None or hi is None:
        return None
    if not (hi > lo):
        return None
    a = bisect.bisect_right(sorted_values, lo)
    b = bisect.bisect_left(sorted_values, hi)
    return max(0, b-a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdb-zip", required=True)
    ap.add_argument("--participation", required=True)
    ap.add_argument("--pbp", required=True)
    ap.add_argument("--gate1d-pairs", required=True)
    ap.add_argument("--gate1e-outcomes", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    bdb_zip = Path(args.bdb_zip).resolve()
    participation_path = Path(args.participation).resolve()
    pbp_path = Path(args.pbp).resolve()
    pairs_path = Path(args.gate1d_pairs).resolve()
    outcomes_path = Path(args.gate1e_outcomes).resolve()
    work = Path(args.work_dir).resolve()
    out = Path(args.out_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    for p in [bdb_zip, participation_path, pbp_path, pairs_path, outcomes_path]:
        if not p.exists():
            raise SystemExit(f"ERROR: file not found: {p}")

    root = extract_bdb(bdb_zip, work)
    plays_path = one_file(root, "plays.csv")
    players_path = one_file(root, "players.csv")

    # ------------------------------------------------------------
    # 1) Frozen pair universe and Gate 1E outcomes
    # ------------------------------------------------------------
    pairs = pd.read_csv(
        pairs_path,
        dtype={
            "gameId":"string","previous_playId":"string","current_playId":"string",
            "nflId":"string","gsis_id":"string"
        }
    )
    required_pair = [
        "gameId","previous_playId","current_playId","nflId","gsis_id",
        "same_drive","previous_snap_time","current_snap_time",
        "pass_rush_interval_wall_s","previous_pbp_row_order","current_pbp_row_order"
    ]
    missing = [c for c in required_pair if c not in pairs.columns]
    if missing:
        raise SystemExit(f"ERROR: Gate 1D pair file missing {missing}")

    for c in ["gameId","previous_playId","current_playId","nflId","gsis_id"]:
        pairs[c] = pairs[c].map(norm_id)
    pairs["previous_snap_time_dt"] = parse_iso_utc(pairs["previous_snap_time"])
    pairs["current_snap_time_dt"] = parse_iso_utc(pairs["current_snap_time"])
    pairs["previous_pbp_row_order"] = pd.to_numeric(pairs["previous_pbp_row_order"], errors="coerce")
    pairs["current_pbp_row_order"] = pd.to_numeric(pairs["current_pbp_row_order"], errors="coerce")
    pairs["elapsed_opportunity_s"] = pd.to_numeric(pairs["pass_rush_interval_wall_s"], errors="coerce")
    pairs["same_drive"] = pairs["same_drive"].astype(str).str.lower().eq("true")

    outcomes = pd.read_csv(
        outcomes_path,
        dtype={"gameId":"string","playId":"string","nflId":"string"}
    )
    required_out = [
        "gameId","playId","nflId","week",
        "strict_0_1s_core_finite","strict_0_1p5s_core_finite",
        "delta_v_0_1s","displacement_1s","path_distance_1s",
        "peak_speed_1s","peak_acceleration_1s"
    ]
    missing = [c for c in required_out if c not in outcomes.columns]
    if missing:
        raise SystemExit(f"ERROR: Gate 1E outcomes file missing {missing}")

    for c in ["gameId","playId","nflId"]:
        outcomes[c] = outcomes[c].map(norm_id)
    for c in ["strict_0_1s_core_finite","strict_0_1p5s_core_finite"]:
        outcomes[c] = outcomes[c].astype(str).str.lower().eq("true")

    out_keep = [
        "gameId","playId","nflId","week",
        "strict_0_1s_core_finite","strict_0_1p5s_core_finite",
        "delta_v_0_1s","displacement_1s","path_distance_1s",
        "peak_speed_1s","peak_acceleration_1s"
    ]
    prev = outcomes[out_keep].rename(columns={
        "playId":"previous_playId",
        "week":"previous_week",
        "strict_0_1s_core_finite":"previous_strict_0_1s",
        "strict_0_1p5s_core_finite":"previous_strict_0_1p5s",
        "delta_v_0_1s":"previous_delta_v_0_1s",
        "displacement_1s":"previous_displacement_1s",
        "path_distance_1s":"previous_path_distance_1s",
        "peak_speed_1s":"previous_peak_speed_1s",
        "peak_acceleration_1s":"previous_peak_acceleration_1s",
    })
    cur = outcomes[out_keep].rename(columns={
        "playId":"current_playId",
        "week":"current_week",
        "strict_0_1s_core_finite":"current_strict_0_1s",
        "strict_0_1p5s_core_finite":"current_strict_0_1p5s",
        "delta_v_0_1s":"target_delta_v_0_1s",
        "displacement_1s":"target_displacement_1s",
        "path_distance_1s":"target_path_distance_1s",
        "peak_speed_1s":"target_peak_speed_1s",
        "peak_acceleration_1s":"target_peak_acceleration_1s",
    })

    df = pairs.merge(prev, on=["gameId","previous_playId","nflId"], how="left", validate="many_to_one")
    df = df.merge(cur, on=["gameId","current_playId","nflId"], how="left", validate="many_to_one")

    # ------------------------------------------------------------
    # 2) Static player + current pre-snap context, strict whitelist only
    # ------------------------------------------------------------
    bdb_players = pd.read_csv(players_path)
    bdb_players["_nfl"] = bdb_players["nflId"].map(norm_id)
    static_cols = [c for c in ["displayName","officialPosition","height","weight"] if c in bdb_players.columns]
    static = bdb_players[["_nfl"] + static_cols].drop_duplicates("_nfl")
    static = static.rename(columns={"_nfl":"nflId"})
    df = df.merge(static, on="nflId", how="left", validate="many_to_one")

    plays = pd.read_csv(plays_path)
    plays["_game"] = plays["gameId"].map(norm_id)
    plays["_play"] = plays["playId"].map(norm_id)
    safe_context = [c for c in SAFE_CURRENT_PLAY_CONTEXT if c in plays.columns]
    context = plays[["_game","_play"] + safe_context].copy()
    context = context.rename(columns={"_game":"gameId","_play":"current_playId"})
    rename_ctx = {c:f"context_{c}" for c in safe_context}
    context = context.rename(columns=rename_ctx)
    df = df.merge(context, on=["gameId","current_playId"], how="left", validate="many_to_one")

    # ------------------------------------------------------------
    # 3) Full-game active defensive snap history from participation + PBP
    # ------------------------------------------------------------
    part_cols = pq.ParquetFile(participation_path).schema_arrow.names
    pbp_cols = pq.ParquetFile(pbp_path).schema_arrow.names
    for c in ["old_game_id","play_id","defense_players"]:
        if c not in part_cols:
            raise SystemExit(f"ERROR: participation missing {c}")
    for c in ["old_game_id","play_id","season","week"]:
        if c not in pbp_cols:
            raise SystemExit(f"ERROR: PBP missing {c}")

    part = pd.read_parquet(participation_path, columns=["old_game_id","play_id","defense_players"])
    pbp = pd.read_parquet(pbp_path, columns=[c for c in ["old_game_id","play_id","season","week","drive","game_seconds_remaining"] if c in pbp_cols])
    pbp["_pbp_row_order"] = np.arange(len(pbp), dtype=np.int64)
    pbp = pbp[pd.to_numeric(pbp["season"], errors="coerce").eq(2021)].copy()
    pbp = pbp[pd.to_numeric(pbp["week"], errors="coerce").between(1,8)].copy()

    part["_game"] = part["old_game_id"].map(norm_id)
    part["_play"] = part["play_id"].map(norm_id)
    pbp["_game"] = pbp["old_game_id"].map(norm_id)
    pbp["_play"] = pbp["play_id"].map(norm_id)
    play_order = pbp[["_game","_play","_pbp_row_order"]].drop_duplicates(["_game","_play"])
    part = part.merge(play_order, on=["_game","_play"], how="left", validate="many_to_one")

    relevant_gsis = set(df["gsis_id"].dropna().astype(str).unique())
    active_orders = defaultdict(list)
    parse_fail_nonempty = 0
    for game, play, raw, order in part[["_game","_play","defense_players","_pbp_row_order"]].itertuples(index=False, name=None):
        if pd.isna(order):
            continue
        members = parse_relevant_members(raw, relevant_gsis)
        if str(raw).strip() not in ("","nan","None") and not members:
            # This is not necessarily a true failure if no relevant EDGE player was on the play.
            # Count only for diagnostic reporting, not as a gate failure.
            parse_fail_nonempty += 1
        for gsis in members:
            active_orders[(gsis, game)].append(int(order))

    for key in active_orders:
        active_orders[key] = sorted(set(active_orders[key]))

    allgame_counts = []
    for r in df[["gsis_id","gameId","previous_pbp_row_order","current_pbp_row_order"]].itertuples(index=False, name=None):
        gsis, game, lo, hi = r
        vals = active_orders.get((str(gsis), str(game)), [])
        lo_i = int(lo) if pd.notna(lo) else None
        hi_i = int(hi) if pd.notna(hi) else None
        allgame_counts.append(count_between(vals, lo_i, hi_i))
    df["intervening_active_defensive_snaps_all_game"] = allgame_counts

    # ------------------------------------------------------------
    # 4) Raw recent observed-rush history descriptors
    # ------------------------------------------------------------
    df = df.sort_values(["nflId","gameId","current_pbp_row_order"]).reset_index(drop=True)
    grp = df.groupby(["nflId","gameId"], sort=False)
    df["prior_observed_rush_count_game"] = grp.cumcount() + 1
    df["prev2_delta_v_0_1s"] = grp["previous_delta_v_0_1s"].shift(1)
    df["prev3_delta_v_0_1s"] = grp["previous_delta_v_0_1s"].shift(2)

    def row_mean3(r):
        vals = [r["previous_delta_v_0_1s"], r["prev2_delta_v_0_1s"], r["prev3_delta_v_0_1s"]]
        vals = [float(x) for x in vals if pd.notna(x)]
        return float(np.mean(vals)) if vals else np.nan

    df["recent3_mean_delta_v_0_1s"] = df[
        ["previous_delta_v_0_1s","prev2_delta_v_0_1s","prev3_delta_v_0_1s"]
    ].apply(row_mean3, axis=1)

    # ------------------------------------------------------------
    # 5) Frozen cohort flags and leakage audits
    # ------------------------------------------------------------
    df["history_time_precedes_current"] = (
        df["previous_snap_time_dt"].notna()
        & df["current_snap_time_dt"].notna()
        & (df["previous_snap_time_dt"] < df["current_snap_time_dt"])
    )
    df["pbp_order_precedes_current"] = (
        df["previous_pbp_row_order"].notna()
        & df["current_pbp_row_order"].notna()
        & (df["previous_pbp_row_order"] < df["current_pbp_row_order"])
    )
    df["elapsed_opportunity_valid"] = (
        pd.to_numeric(df["elapsed_opportunity_s"], errors="coerce").notna()
        & (pd.to_numeric(df["elapsed_opportunity_s"], errors="coerce") > 0)
    )
    df["allgame_intervening_snap_count_valid"] = (
        pd.to_numeric(df["intervening_active_defensive_snaps_all_game"], errors="coerce").notna()
        & (pd.to_numeric(df["intervening_active_defensive_snaps_all_game"], errors="coerce") >= 0)
    )

    # Same-drive burden from Gate 1D, if available.
    if "n_intervening_defensive_snaps_same_drive" in df.columns:
        df["same_drive_intervening_valid"] = (
            (~df["same_drive"])
            | (
                pd.to_numeric(df["n_intervening_defensive_snaps_same_drive"], errors="coerce").notna()
                & (pd.to_numeric(df["n_intervening_defensive_snaps_same_drive"], errors="coerce") >= 0)
            )
        )
    else:
        df["same_drive_intervening_valid"] = ~df["same_drive"]

    # Frozen primary scalar cohort: same-drive repeated-effort layer.
    df["primary_scalar_ready"] = (
        df["same_drive"]
        & df["previous_strict_0_1s"].fillna(False).astype(bool)
        & df["current_strict_0_1s"].fillna(False).astype(bool)
        & df["history_time_precedes_current"]
        & df["pbp_order_precedes_current"]
        & df["elapsed_opportunity_valid"]
        & df["same_drive_intervening_valid"]
    )
    # Functional pair cohort requires both strict trajectories.
    df["primary_functional_ready"] = (
        df["primary_scalar_ready"]
        & df["previous_strict_0_1p5s"].fillna(False).astype(bool)
        & df["current_strict_0_1p5s"].fillna(False).astype(bool)
    )
    # Secondary all-game extension.
    df["secondary_allgame_scalar_ready"] = (
        df["previous_strict_0_1s"].fillna(False).astype(bool)
        & df["current_strict_0_1s"].fillna(False).astype(bool)
        & df["history_time_precedes_current"]
        & df["pbp_order_precedes_current"]
        & df["elapsed_opportunity_valid"]
        & df["allgame_intervening_snap_count_valid"]
    )

    # Duplicate analysis key.
    analysis_key = ["gameId","current_playId","nflId"]
    duplicate_analysis_keys = int(df.duplicated(analysis_key).sum())

    # Target fields are explicitly separated from predictor candidates.
    target_cols = {
        "target_delta_v_0_1s","target_displacement_1s","target_path_distance_1s",
        "target_peak_speed_1s","target_peak_acceleration_1s",
        "current_strict_0_1s","current_strict_0_1p5s"
    }
    predictor_cols = {
        "nflId","officialPosition","height","weight",
        "previous_delta_v_0_1s","previous_displacement_1s","previous_path_distance_1s",
        "previous_peak_speed_1s","previous_peak_acceleration_1s",
        "elapsed_opportunity_s","intervening_active_defensive_snaps_all_game",
        "prior_observed_rush_count_game","prev2_delta_v_0_1s","prev3_delta_v_0_1s",
        "recent3_mean_delta_v_0_1s"
    } | {f"context_{c}" for c in safe_context}
    target_predictor_overlap = sorted(target_cols & predictor_cols)

    # ------------------------------------------------------------
    # 6) Temporal split feasibility — report, do not freeze automatically
    # ------------------------------------------------------------
    primary = df[df["primary_scalar_ready"]].copy()
    primary["current_week_num"] = pd.to_numeric(primary["current_week"], errors="coerce").astype("Int64")

    split_specs = [
        ("Dev W1–5 / Holdout W6–8", set(range(1,6)), set(range(6,9))),
        ("Dev W1–6 / Holdout W7–8", set(range(1,7)), set(range(7,9))),
        ("Dev W1–7 / Holdout W8", set(range(1,8)), {8}),
    ]
    split_rows = []
    for name, dev_weeks, hold_weeks in split_specs:
        dev = primary[primary["current_week_num"].isin(dev_weeks)]
        hold = primary[primary["current_week_num"].isin(hold_weeks)]
        dev_players = set(dev["nflId"].dropna())
        hold_players = set(hold["nflId"].dropna())
        seen = hold["nflId"].isin(dev_players)
        split_rows.append({
            "candidate_split":name,
            "development_weeks":",".join(map(str,sorted(dev_weeks))),
            "holdout_weeks":",".join(map(str,sorted(hold_weeks))),
            "development_pairs":int(len(dev)),
            "development_players":int(len(dev_players)),
            "holdout_pairs":int(len(hold)),
            "holdout_players":int(len(hold_players)),
            "holdout_seen_player_pairs":int(seen.sum()),
            "holdout_unseen_player_pairs":int((~seen).sum()),
            "holdout_seen_players":int(len(hold_players & dev_players)),
            "holdout_unseen_players":int(len(hold_players - dev_players)),
            "status":"REVIEW_REQUIRED",
        })
    split_df = pd.DataFrame(split_rows)
    split_df.to_csv(out / "gate1f_split_feasibility_v1.0.csv", index=False, encoding="utf-8-sig")

    # Weekly counts.
    weekly = (
        primary.groupby("current_week_num")
        .agg(
            primary_scalar_pairs=("current_playId","size"),
            players=("nflId","nunique"),
            functional_pairs=("primary_functional_ready","sum")
        )
        .reset_index()
        .rename(columns={"current_week_num":"week"})
    )

    # ------------------------------------------------------------
    # 7) Predictor provenance
    # ------------------------------------------------------------
    provenance = []
    for c in sorted(predictor_cols):
        if c.startswith("context_"):
            source = "BDB plays.csv current play"
            timing = "pre-snap whitelist"
            block = "current pre-snap context"
        elif c in {"nflId","officialPosition","height","weight"}:
            source = "BDB players.csv"
            timing = "static/baseline"
            block = "player/static"
        elif c.startswith("previous_") or c.startswith("prev2_") or c.startswith("prev3_") or c.startswith("recent3_"):
            source = "Gate 1E previous-rush outcomes / Gate 1D sequence"
            timing = "strictly before current snap"
            block = "prior observed-rush kinematics"
        elif c == "elapsed_opportunity_s":
            source = "Gate 1D tracking snap timestamps"
            timing = "previous-to-current interval"
            block = "elapsed opportunity"
        elif c == "intervening_active_defensive_snaps_all_game":
            source = "nflverse participation + PBP"
            timing = "strictly between previous/current PBP order"
            block = "intervening work"
        elif c == "prior_observed_rush_count_game":
            source = "Gate 1D observed-rush sequence"
            timing = "prior-only"
            block = "history descriptor"
        else:
            source = "constructed"
            timing = "prior/static only"
            block = "other"
        provenance.append({
            "field":c,
            "role":"PREDICTOR_CANDIDATE",
            "block":block,
            "source":source,
            "source_timing":timing,
            "allowed_at_gate1f":True,
        })

    for c in sorted(target_cols):
        provenance.append({
            "field":c,
            "role":"TARGET_OR_OUTCOME_SIDE",
            "block":"outcome",
            "source":"Gate 1E current-rush outcomes",
            "source_timing":"current rush",
            "allowed_at_gate1f":False,
        })

    for c in sorted(KNOWN_POSTPLAY_OR_LEAKAGE_FIELDS & set(plays.columns)):
        provenance.append({
            "field":c,
            "role":"EXCLUDED_CURRENT_PLAY_FIELD",
            "block":"post-play/not-prespecified",
            "source":"BDB plays.csv",
            "source_timing":"current/post-play or not guaranteed pre-snap",
            "allowed_at_gate1f":False,
        })

    prov_df = pd.DataFrame(provenance)
    prov_df.to_csv(out / "gate1f_predictor_provenance_v1.0.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------
    # 8) Exclusion ledger and QC
    # ------------------------------------------------------------
    total_pairs = len(df)
    primary_n = int(df["primary_scalar_ready"].sum())
    functional_n = int(df["primary_functional_ready"].sum())
    secondary_n = int(df["secondary_allgame_scalar_ready"].sum())

    exclusion_rows = [
        ["All valid-timestamp same-game Gate 1D pairs", total_pairs, "Starting pair universe"],
        ["Not same-drive", int((~df["same_drive"]).sum()), "Excluded from frozen primary same-drive layer; retained for secondary extension"],
        ["Primary scalar not ready", int((~df["primary_scalar_ready"]).sum()), "Fails one or more frozen primary readiness rules"],
        ["Primary functional not ready", int((~df["primary_functional_ready"]).sum()), "Fails strict 0–1.5 s readiness and/or scalar primary rules"],
        ["Primary scalar ready", primary_n, "Frozen primary scalar cohort candidate"],
        ["Primary functional ready", functional_n, "Frozen primary functional cohort candidate"],
        ["Secondary all-game scalar ready", secondary_n, "Audited extension only"],
    ]
    pd.DataFrame(exclusion_rows, columns=["item","n","interpretation"]).to_csv(
        out / "gate1f_exclusion_ledger_v1.0.csv", index=False, encoding="utf-8-sig"
    )

    qc_rows = [
        ["Previous snap time < current snap time", int(df["history_time_precedes_current"].sum()), total_pairs, rate(int(df["history_time_precedes_current"].sum()),total_pairs), "==1.0"],
        ["Previous PBP order < current PBP order", int(df["pbp_order_precedes_current"].sum()), total_pairs, rate(int(df["pbp_order_precedes_current"].sum()),total_pairs), "==1.0"],
        ["Positive elapsed opportunity", int(df["elapsed_opportunity_valid"].sum()), total_pairs, rate(int(df["elapsed_opportunity_valid"].sum()),total_pairs), "==1.0"],
        ["All-game intervening snap count valid", int(df["allgame_intervening_snap_count_valid"].sum()), total_pairs, rate(int(df["allgame_intervening_snap_count_valid"].sum()),total_pairs), ">=0.99"],
        ["Target/predictor overlap count", "", "", len(target_predictor_overlap), "==0"],
        ["Duplicate analysis keys", "", "", duplicate_analysis_keys, "==0"],
        ["Primary scalar cohort size", primary_n, total_pairs, rate(primary_n,total_pairs), "DESCRIPTIVE"],
        ["Primary functional cohort size", functional_n, total_pairs, rate(functional_n,total_pairs), "DESCRIPTIVE"],
        ["Secondary all-game scalar cohort size", secondary_n, total_pairs, rate(secondary_n,total_pairs), "DESCRIPTIVE"],
    ]

    qc_out = []
    technical_pass = True
    for metric,num,den,val,thr in qc_rows:
        if thr == "==1.0":
            status = "PASS" if val == 1.0 else "FAIL"
        elif thr == ">=0.99":
            status = "PASS" if val is not None and val >= 0.99 else "FAIL"
        elif thr == "==0":
            status = "PASS" if val == 0 else "FAIL"
        else:
            status = "DESCRIPTIVE"
        if status == "FAIL":
            technical_pass = False
        qc_out.append({
            "metric":metric,"numerator":num,"denominator":den,
            "value":val,"threshold":thr,"status":status
        })

    qc_df = pd.DataFrame(qc_out)
    qc_df.to_csv(out / "gate1f_qc_metrics_v1.0.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------
    # 9) Export analysis-ready pair table (targets clearly prefixed)
    # ------------------------------------------------------------
    export_cols = [
        "gameId","previous_playId","current_playId","nflId","gsis_id",
        "displayName","officialPosition","height","weight",
        "same_drive","previous_drive","current_drive",
        "previous_snap_time","current_snap_time",
        "previous_pbp_row_order","current_pbp_row_order",
        "elapsed_opportunity_s",
        "n_intervening_defensive_snaps_same_drive",
        "intervening_active_defensive_snaps_all_game",
        "previous_delta_v_0_1s","previous_displacement_1s","previous_path_distance_1s",
        "previous_peak_speed_1s","previous_peak_acceleration_1s",
        "prev2_delta_v_0_1s","prev3_delta_v_0_1s","recent3_mean_delta_v_0_1s",
        "prior_observed_rush_count_game",
    ]
    export_cols += [f"context_{c}" for c in safe_context]
    export_cols += [
        "current_week",
        "target_delta_v_0_1s",
        "target_displacement_1s","target_path_distance_1s",
        "target_peak_speed_1s","target_peak_acceleration_1s",
        "current_strict_0_1s","current_strict_0_1p5s",
        "history_time_precedes_current","pbp_order_precedes_current",
        "elapsed_opportunity_valid","allgame_intervening_snap_count_valid",
        "primary_scalar_ready","primary_functional_ready","secondary_allgame_scalar_ready",
    ]
    export_cols = [c for c in export_cols if c in df.columns]
    analysis_df = df[export_cols].copy()
    analysis_df.to_csv(out / "gate1f_analysis_ready_pairs_v1.0.csv", index=False, encoding="utf-8-sig")
    analysis_df.to_parquet(out / "gate1f_analysis_ready_pairs_v1.0.parquet", index=False)

    # Add weekly counts to split output as separate rows? Keep separate in summary JSON/TXT to avoid another file.
    weekly_records = weekly.to_dict(orient="records")

    summary = {
        "audit_version":"1.0",
        "stage":"GATE-1F",
        "purpose":"analysis-ready cohort/covariate construction + leakage + temporal split feasibility; no modelling",
        "inputs":{
            "bdb_zip":{"path":str(bdb_zip),"sha256":sha256_file(bdb_zip)},
            "participation":{"path":str(participation_path),"sha256":sha256_file(participation_path)},
            "pbp":{"path":str(pbp_path),"sha256":sha256_file(pbp_path)},
            "gate1d_pairs":{"path":str(pairs_path),"sha256":sha256_file(pairs_path)},
            "gate1e_outcomes":{"path":str(outcomes_path),"sha256":sha256_file(outcomes_path)},
        },
        "frozen_primary_layer":"same-drive consecutive observed EDGE pass-rush pairs",
        "secondary_extension":"all same-game pairs with reconstructed all-game intervening active defensive snaps",
        "cohorts":{
            "starting_same_game_pairs":total_pairs,
            "primary_scalar_ready":primary_n,
            "primary_functional_ready":functional_n,
            "secondary_allgame_scalar_ready":secondary_n,
        },
        "leakage_audit":{
            "history_time_precedes_current_rate":rate(int(df["history_time_precedes_current"].sum()),total_pairs),
            "pbp_order_precedes_current_rate":rate(int(df["pbp_order_precedes_current"].sum()),total_pairs),
            "positive_elapsed_opportunity_rate":rate(int(df["elapsed_opportunity_valid"].sum()),total_pairs),
            "allgame_intervening_snap_valid_rate":rate(int(df["allgame_intervening_snap_count_valid"].sum()),total_pairs),
            "target_predictor_overlap_count":len(target_predictor_overlap),
            "duplicate_analysis_keys":duplicate_analysis_keys,
        },
        "weekly_primary_scalar_counts":weekly_records,
        "split_status":"REVIEW_REQUIRED",
        "technical_gate_pass":bool(technical_pass),
        "scientific_modelling_authorized":False,
        "dynamic_timescale_optimization_authorized":False,
    }
    (out / "gate1f_summary_v1.0.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "NFL EDGE Gate 1F — Analysis-Ready Cohort, Covariate & Leakage Audit v1.0",
        "============================================================================",
        f"Starting same-game pairs: {total_pairs}",
        f"Primary same-drive scalar-ready pairs: {primary_n}",
        f"Primary same-drive functional-ready pairs: {functional_n}",
        f"Secondary all-game scalar-ready pairs: {secondary_n}",
        f"History time precedes current rate: {summary['leakage_audit']['history_time_precedes_current_rate']}",
        f"PBP order precedes current rate: {summary['leakage_audit']['pbp_order_precedes_current_rate']}",
        f"Positive elapsed opportunity rate: {summary['leakage_audit']['positive_elapsed_opportunity_rate']}",
        f"All-game intervening-snap validity rate: {summary['leakage_audit']['allgame_intervening_snap_valid_rate']}",
        f"Target/predictor overlap count: {len(target_predictor_overlap)}",
        f"Duplicate analysis keys: {duplicate_analysis_keys}",
        f"Technical gate PASS: {technical_pass}",
        "Temporal split: REVIEW_REQUIRED",
        "Scientific modelling authorized: False",
        "Dynamic-timescale optimization authorized: False",
        "",
        "Generated outputs:",
        "  gate1f_analysis_ready_pairs_v1.0.csv",
        "  gate1f_predictor_provenance_v1.0.csv",
        "  gate1f_split_feasibility_v1.0.csv",
        "  gate1f_qc_metrics_v1.0.csv",
        "  gate1f_exclusion_ledger_v1.0.csv",
        "  gate1f_summary_v1.0.json",
        "  gate1f_summary_v1.0.txt",
        "",
        "Keep gate1f_analysis_ready_pairs_v1.0.parquet locally unless requested.",
    ]
    (out / "gate1f_summary_v1.0.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
