#!/usr/bin/env python3
"""
NFL EDGE Stage 2A-0 — Amended External Data Augmentation Re-Freeze Audit v1.4

Purpose
-------
High-impact-journal quality review after the Stage 2A-0 v1.1 technical PASS.
This script validates:
1) source/key uniqueness;
2) schedule/environment completeness;
3) roster player-week uniqueness;
4) PFR↔GSIS bridge integrity;
5) defensive-snap validity and prior-game feature feasibility;
6) injury-report temporal legality;
7) final IMPLEMENT / SENSITIVITY / REJECT decisions.

IMPORTANT
---------
- W1–5 development only is used for augmentation-quality decisions.
- W6–8 remains sealed for performance and variable-selection decisions.
- No scientific model is fit.
- No outcome association is inspected.
"""

import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd

DEV_WEEKS = {1,2,3,4,5}

def norm_id(v):
    if pd.isna(v): return None
    s=str(v).strip()
    if re.fullmatch(r"-?\d+\.0", s): s=s[:-2]
    return s or None

def find_col(df, names):
    m={str(c).lower():c for c in df.columns}
    for n in names:
        if n.lower() in m: return m[n.lower()]
    return None

def rate(n,d):
    return round(float(n)/float(d),6) if d else None

def miss_rate(s):
    if len(s)==0: return None
    z=s.isna()
    try:
        z=z | s.astype("string").str.strip().eq("")
    except Exception:
        pass
    return rate(int(z.sum()),len(s))

def normalized_calendar_date(series):
    """
    Parse mixed timestamp/date values safely, normalize all timezone-aware
    values to UTC, remove timezone information, and return midnight calendar
    dates as tz-naive datetimes. This is intentional for the injury audit:
    same-calendar-day records remain AMBIGUOUS rather than being classified
    as strictly pregame without a verified kickoff-time comparison.
    """
    x = pd.to_datetime(series, errors="coerce", utc=True)
    return x.dt.tz_convert(None).dt.normalize()

def boolval(x):
    return bool(x)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--external-dir", required=True)
    ap.add_argument("--gate1f-pairs", required=True)
    ap.add_argument("--players", required=True)
    ap.add_argument("--out-dir", required=True)
    a=ap.parse_args()

    ext=Path(a.external_dir)
    out=Path(a.out_dir)
    out.mkdir(parents=True,exist_ok=True)

    # ---------- Load frozen Gate 1F development universe ----------
    g=pd.read_csv(a.gate1f_pairs,dtype={"gameId":"string","nflId":"string","gsis_id":"string"})
    g["primary_scalar_ready"]=g["primary_scalar_ready"].astype(str).str.lower().eq("true")
    g["_week"]=pd.to_numeric(g["current_week"],errors="coerce").astype("Int64")
    dev=g[g["primary_scalar_ready"] & g["_week"].isin(DEV_WEEKS)].copy()
    dev["_gsis"]=dev["gsis_id"].map(norm_id)
    dev["_game"]=dev["gameId"].map(norm_id)

    amended_history_cols = [
        "prev2_observed_rush_exists",
        "prev3_observed_rush_exists",
        "prev2_delta_v_available",
        "prev3_delta_v_available",
        "recent3_delta_valid_n",
    ]
    missing_amended_cols = [c for c in amended_history_cols if c not in dev.columns]
    if missing_amended_cols:
        raise SystemExit(
            "STOP: amended Gate 1F history-semantics columns are missing: "
            + ", ".join(missing_amended_cols)
        )

    dev_games=set(dev["_game"].dropna())
    dev_players=set(dev["_gsis"].dropna())
    dev_pw=dev[["_gsis","_week"]].dropna().drop_duplicates()
    dev_pw_set=set(zip(dev_pw["_gsis"],dev_pw["_week"].astype(int)))

    # one current game per player-week is expected
    pw_game=(dev[["_gsis","_week","_game"]].dropna()
             .drop_duplicates())
    pw_game_conflicts=(pw_game.groupby(["_gsis","_week"])["_game"].nunique()>1).sum()

    # ---------- External files ----------
    games=pd.read_csv(ext/"nflverse_games.csv",low_memory=False)
    snap=pd.read_parquet(ext/"snap_counts_2021.parquet")
    inj=pd.read_parquet(ext/"injuries_2021.parquet")
    ros=pd.read_parquet(ext/"roster_weekly_2021.parquet")
    players=pd.read_parquet(a.players)

    # ---------- Schedule audit ----------
    season=find_col(games,["season"]); week=find_col(games,["week"]); gt=find_col(games,["game_type"])
    oldid=find_col(games,["old_game_id"])
    gameday=find_col(games,["gameday","game_date"])
    gametime=find_col(games,["gametime","game_time"])
    home=find_col(games,["home_team"]); away=find_col(games,["away_team"])
    gg=games.copy()
    if season: gg=gg[pd.to_numeric(gg[season],errors="coerce").eq(2021)]
    if gt:
        x=gg[gt].astype(str).str.upper()
        if x.isin(["REG","REGULAR"]).any(): gg=gg[x.isin(["REG","REGULAR"])]
    gg["_week"]=pd.to_numeric(gg[week],errors="coerce").astype("Int64")
    gg["_oldid"]=gg[oldid].map(norm_id)
    gg["_date"]=normalized_calendar_date(gg[gameday])

    gd=gg[gg["_week"].isin(DEV_WEEKS) & gg["_oldid"].isin(dev_games)].copy()
    schedule_match=len(set(gd["_oldid"]) & dev_games)
    schedule_dup=int(gd["_oldid"].duplicated(keep=False).sum())
    date_parse=rate(int(gd["_date"].notna().sum()),len(gd))

    env_fields=["roof","surface","temp","wind","stadium"]
    env_rows=[]
    for c in env_fields:
        cc=find_col(gd,[c])
        env_rows.append({
            "domain":"schedule_environment",
            "metric":c+"_missing_rate",
            "observed":miss_rate(gd[cc]) if cc else None,
            "criterion":"descriptive; not a hard gate",
            "pass":True if cc else False,
            "note":f"column={cc}"
        })

    # Schedule rest internal validation
    rest_records=[]
    full_team_games=[]
    for _,r in gg.dropna(subset=["_date"]).iterrows():
        for side,teamc,restc in [
            ("home",home,find_col(gg,["home_rest"])),
            ("away",away,find_col(gg,["away_rest"]))
        ]:
            if teamc is None: continue
            full_team_games.append({
                "team":str(r[teamc]),
                "date":r["_date"],
                "week":int(r["_week"]) if pd.notna(r["_week"]) else None,
                "game":r["_oldid"],
                "source_rest":pd.to_numeric(r[restc],errors="coerce") if restc else np.nan
            })
    tg=pd.DataFrame(full_team_games).dropna(subset=["team","date"]).sort_values(["team","date"])
    tg["computed_rest"]=(tg.groupby("team")["date"].diff().dt.days)
    rest_dev=tg[tg["game"].isin(dev_games) & tg["week"].isin(DEV_WEEKS)].copy()
    rest_compare=rest_dev.dropna(subset=["source_rest","computed_rest"])
    rest_agree=rate(int((rest_compare["source_rest"]==rest_compare["computed_rest"]).sum()),len(rest_compare))

    # ---------- Weekly roster audit ----------
    rs=ros.copy()
    rseason=find_col(rs,["season"]); rweek=find_col(rs,["week"]); rgt=find_col(rs,["game_type"])
    rgsis=find_col(rs,["gsis_id"]); rteam=find_col(rs,["team"])
    if rseason: rs=rs[pd.to_numeric(rs[rseason],errors="coerce").eq(2021)]
    if rgt:
        x=rs[rgt].astype(str).str.upper()
        if x.isin(["REG","REGULAR"]).any(): rs=rs[x.isin(["REG","REGULAR"])]
    rs["_week"]=pd.to_numeric(rs[rweek],errors="coerce").astype("Int64")
    rs=rs[rs["_week"].isin(DEV_WEEKS)].copy()
    rs["_gsis"]=rs[rgsis].map(norm_id)
    relr=rs[rs["_gsis"].isin(dev_players)].copy()
    roster_counts=relr.groupby(["_gsis","_week"]).size()
    roster_matched=len(dev_pw_set & set(roster_counts.index.tolist()))
    roster_dup_keys=int((roster_counts>1).sum())
    roster_conflict_team=0
    if rteam:
        roster_conflict_team=int((relr.groupby(["_gsis","_week"])[rteam].nunique(dropna=True)>1).sum())

    years=find_col(relr,["years_exp"]); status=find_col(relr,["status"]); pos=find_col(relr,["position"])
    roster_var_rows=[]
    for label,col in [("team",rteam),("status",status),("years_exp",years),("position",pos)]:
        roster_var_rows.append({
            "domain":"weekly_roster",
            "metric":label+"_missing_rate",
            "observed":miss_rate(relr[col]) if col else None,
            "criterion":"descriptive; candidate-specific",
            "pass":True if col else False,
            "note":f"column={col}"
        })

    # ---------- PFR ↔ GSIS bridge audit ----------
    pgsis=find_col(players,["gsis_id"]); ppfr=find_col(players,["pfr_id","pfr_player_id","pfr"])
    pl=players.copy()
    pl["_gsis"]=pl[pgsis].map(norm_id)
    pl["_pfr"]=pl[ppfr].map(norm_id) if ppfr else None
    dp=pl[pl["_gsis"].isin(dev_players)].copy()
    pfr_nonmissing=rate(int(dp["_pfr"].notna().sum()),len(dp)) if len(dp) else None
    gsis_to_pfr_conf=int((dp.dropna(subset=["_pfr"]).groupby("_gsis")["_pfr"].nunique()>1).sum())
    pfr_to_gsis_conf=int((dp.dropna(subset=["_pfr"]).groupby("_pfr")["_gsis"].nunique()>1).sum())
    bridge_unique=dp[["_gsis","_pfr"]].dropna().drop_duplicates()

    # ---------- Snap-count audit ----------
    ss=snap.copy()
    sseason=find_col(ss,["season"]); sweek=find_col(ss,["week"]); sgt=find_col(ss,["game_type"])
    spfr=find_col(ss,["pfr_player_id","pfr_id","player_id"])
    sdef=find_col(ss,["defense_snaps","def_snaps"]); spct=find_col(ss,["defense_pct","def_pct"])
    steam=find_col(ss,["team"]); spfrgame=find_col(ss,["pfr_game_id"])
    if sseason: ss=ss[pd.to_numeric(ss[sseason],errors="coerce").eq(2021)]
    if sgt:
        x=ss[sgt].astype(str).str.upper()
        if x.isin(["REG","REGULAR"]).any(): ss=ss[x.isin(["REG","REGULAR"])]
    ss["_week"]=pd.to_numeric(ss[sweek],errors="coerce").astype("Int64")
    ss["_pfr"]=ss[spfr].map(norm_id)
    ss=ss.merge(bridge_unique,on="_pfr",how="left",validate="many_to_many")
    sdev=ss[ss["_week"].isin(DEV_WEEKS) & ss["_gsis"].isin(dev_players)].copy()
    skeys=sdev.groupby(["_gsis","_week"]).size()
    snap_matched=len(dev_pw_set & set(skeys.index.tolist()))
    snap_dup_keys=int((skeys>1).sum())

    dsn=pd.to_numeric(sdev[sdef],errors="coerce")
    snap_missing=rate(int(dsn.isna().sum()),len(dsn))
    snap_negative=int((dsn<0).sum())
    snap_q={k:(None if len(dsn.dropna())==0 else float(dsn.dropna().quantile(v)))
            for k,v in {"p0":0,"p25":.25,"p50":.5,"p75":.75,"p95":.95,"p100":1}.items()}

    pct_invalid=None
    if spct:
        pct=pd.to_numeric(sdev[spct],errors="coerce")
        # Accept either 0–1 or 0–100 representation, but not negative or >100.
        pct_invalid=int(((pct<0)|(pct>100)).fillna(False).sum())

    # Team consistency vs roster for relevant player-weeks
    team_agree=None
    if steam and rteam:
        rt=(relr[["_gsis","_week",rteam]].dropna()
            .drop_duplicates(["_gsis","_week"],keep=False)
            .rename(columns={rteam:"roster_team"}))
        st=(sdev[["_gsis","_week",steam]].dropna()
            .drop_duplicates(["_gsis","_week"],keep=False)
            .rename(columns={steam:"snap_team"}))
        tc=rt.merge(st,on=["_gsis","_week"],how="inner")
        team_agree=rate(int((tc["roster_team"].astype(str)==tc["snap_team"].astype(str)).sum()),len(tc))

    # ---------- Previous-team-game snap feasibility ----------
    # player-week -> current game
    pwg=(pw_game.groupby(["_gsis","_week"])["_game"].first().reset_index())
    # unique roster team per player-week only
    rtu=(relr.groupby(["_gsis","_week"])[rteam].first().reset_index()
         .rename(columns={rteam:"team"})) if rteam else pd.DataFrame()
    pwg=pwg.merge(rtu,on=["_gsis","_week"],how="left")
    game_map=gg[["_oldid","_date",home,away,find_col(gg,["pfr"])]].copy()
    pfr_game_col=find_col(gg,["pfr"])
    game_map=game_map.rename(columns={"_oldid":"_game","_date":"current_date",
                                      pfr_game_col:"current_pfr_game"})
    pwg=pwg.merge(game_map,on="_game",how="left")

    # Build team schedule rows
    team_sched=[]
    for _,r in gg.dropna(subset=["_date"]).iterrows():
        for teamc in [home,away]:
            if teamc:
                team_sched.append({
                    "team":str(r[teamc]),"date":r["_date"],
                    "game":r["_oldid"],"pfr_game":r[pfr_game_col] if pfr_game_col else None
                })
    team_sched=pd.DataFrame(team_sched).sort_values(["team","date"])

    # gsis -> pfr
    gp=bridge_unique.drop_duplicates("_gsis").set_index("_gsis")["_pfr"].to_dict()
    prev_total=0; prev_record_found=0; prev_structural_no_prior=0; prev_leak=0
    snap_lookup=None
    if spfrgame and sdef:
        sx=snap.copy()
        sx["_pfr"]=sx[spfr].map(norm_id)
        sx["_pfr_game"]=sx[spfrgame].map(norm_id)
        sx["_def"]=pd.to_numeric(sx[sdef],errors="coerce")
        snap_lookup=sx.groupby(["_pfr","_pfr_game"])["_def"].max()

        for _,r in pwg.iterrows():
            if pd.isna(r.get("current_date")) or pd.isna(r.get("team")): continue
            cand=team_sched[(team_sched["team"].astype(str)==str(r["team"])) &
                            (team_sched["date"]<r["current_date"])]
            if len(cand)==0:
                prev_structural_no_prior+=1
                continue
            prev=cand.iloc[-1]
            prev_total+=1
            if not (prev["date"] < r["current_date"]):
                prev_leak+=1
            key=(gp.get(r["_gsis"]), norm_id(prev["pfr_game"]))
            if key[0] is not None and key[1] is not None and key in snap_lookup.index:
                prev_record_found+=1

    prev_record_rate=rate(prev_record_found,prev_total)

    # ---------- Injury temporal-legality audit ----------
    ii=inj.copy()
    iseason=find_col(ii,["season"]); iweek=find_col(ii,["week"]); igt=find_col(ii,["game_type"])
    igsis=find_col(ii,["gsis_id"]); iteam=find_col(ii,["team"]); imod=find_col(ii,["date_modified"])
    if iseason: ii=ii[pd.to_numeric(ii[iseason],errors="coerce").eq(2021)]
    if igt:
        x=ii[igt].astype(str).str.upper()
        if x.isin(["REG","REGULAR"]).any(): ii=ii[x.isin(["REG","REGULAR"])]
    ii["_week"]=pd.to_numeric(ii[iweek],errors="coerce").astype("Int64")
    ii=ii[ii["_week"].isin(DEV_WEEKS)].copy()
    ii["_gsis"]=ii[igsis].map(norm_id)
    ii["_mod"]=normalized_calendar_date(ii[imod]) if imod else pd.Series(pd.NaT, index=ii.index, dtype="datetime64[ns]")

    # team-week game date from schedule
    tw=[]
    for _,r in gg[gg["_week"].isin(DEV_WEEKS)].dropna(subset=["_date"]).iterrows():
        for teamc in [home,away]:
            if teamc:
                tw.append({"team":str(r[teamc]),"_week":int(r["_week"]),"game_date":r["_date"]})
    tw=pd.DataFrame(tw).drop_duplicates(["team","_week"])
    if iteam:
        ii["_team"]=ii[iteam].astype(str)
        ii=ii.merge(tw,left_on=["_team","_week"],right_on=["team","_week"],how="left")
    else:
        ii["game_date"]=pd.NaT

    rel_i=ii[ii["_gsis"].isin(dev_players)].copy()
    mod_parse=rate(int(rel_i["_mod"].notna().sum()),len(rel_i)) if len(rel_i) else None
    # Both operands are now timezone-normalized, tz-naive calendar dates.
    # Same-day reports are intentionally left ambiguous because this audit
    # does not yet use verified kickoff timestamps.
    rel_i["game_date"] = normalized_calendar_date(rel_i["game_date"])
    strict_pre=int((rel_i["_mod"]<rel_i["game_date"]).fillna(False).sum())
    same_day=int((rel_i["_mod"]==rel_i["game_date"]).fillna(False).sum())
    post=int((rel_i["_mod"]>rel_i["game_date"]).fillna(False).sum())
    dated=int((rel_i["_mod"].notna() & rel_i["game_date"].notna()).sum())
    strict_pre_rate=rate(strict_pre,dated)

    # team-week source presence (not equivalent to player health)
    sched_tw=set(zip(tw["team"].astype(str),tw["_week"].astype(int)))
    inj_tw=set(zip(ii["_team"].astype(str),ii["_week"].astype(int))) if iteam else set()
    teamweek_presence=rate(len(sched_tw & inj_tw),len(sched_tw))
    report_pw=set(zip(rel_i["_gsis"],rel_i["_week"].astype(int)))
    report_pw_rate=rate(len(report_pw & dev_pw_set),len(dev_pw_set))

    # ---------- Quality scorecard ----------
    score=[]
    def add(domain,metric,obs,criterion,pas,note=""):
        score.append({"domain":domain,"metric":metric,"observed":obs,
                      "criterion":criterion,"pass":bool(pas),"note":note})

    add("frozen_universe","development_pairs",len(dev),"= 7890",len(dev)==7890)
    add("frozen_universe","development_players",len(dev_players),"= 223",len(dev_players)==223)
    add("frozen_universe","development_games",len(dev_games),"= 80",len(dev_games)==80)
    add("frozen_universe","development_player_weeks",len(dev_pw_set),"= 810",len(dev_pw_set)==810)
    add("frozen_universe","player_week_game_conflicts",int(pw_game_conflicts),"= 0",pw_game_conflicts==0)
    add("schedule","game_linkage_coverage",rate(schedule_match,len(dev_games)),"= 1.0",schedule_match==len(dev_games))
    add("schedule","duplicate_old_game_id_rows",schedule_dup,"= 0",schedule_dup==0)
    add("schedule","gameday_parse_rate",date_parse,"= 1.0",date_parse==1.0)
    add("schedule","rest_internal_agreement",rest_agree,">= 0.99 or REVIEW",rest_agree is not None and rest_agree>=.99,
        "Compares computed calendar gap with nflverse home_rest/away_rest where both available.")
    add("weekly_roster","player_week_coverage",rate(roster_matched,len(dev_pw_set)),"= 1.0",roster_matched==len(dev_pw_set))
    add("weekly_roster","duplicate_player_week_keys",roster_dup_keys,"= 0",roster_dup_keys==0)
    add("weekly_roster","conflicting_team_keys",roster_conflict_team,"= 0",roster_conflict_team==0)
    add("id_bridge","development_pfr_nonmissing_rate",pfr_nonmissing,"= 1.0",pfr_nonmissing==1.0)
    add("id_bridge","gsis_to_pfr_conflicts",gsis_to_pfr_conf,"= 0",gsis_to_pfr_conf==0)
    add("id_bridge","pfr_to_gsis_conflicts",pfr_to_gsis_conf,"= 0",pfr_to_gsis_conf==0)
    add("snap_counts","player_week_coverage",rate(snap_matched,len(dev_pw_set)),"= 1.0",snap_matched==len(dev_pw_set))
    add("snap_counts","duplicate_player_week_keys",snap_dup_keys,"= 0",snap_dup_keys==0)
    add("snap_counts","defense_snaps_missing_rate",snap_missing,"= 0",snap_missing==0)
    add("snap_counts","negative_defense_snaps",snap_negative,"= 0",snap_negative==0)
    add("snap_counts","defense_pct_invalid_n",pct_invalid,"= 0",pct_invalid in [0,None])
    add("snap_counts","roster_team_agreement",team_agree,">= 0.99",team_agree is not None and team_agree>=.99)
    add("snap_counts","prior_team_game_record_found_rate",prev_record_rate,"descriptive; availability flag if <1",True,
        f"denominator excludes {prev_structural_no_prior} structural no-prior-game player-weeks")
    add("snap_counts","prior_game_temporal_leak_n",prev_leak,"= 0",prev_leak==0)
    add("injuries","date_modified_parse_rate",mod_parse,">= 0.99 for sensitivity use",mod_parse is not None and mod_parse>=.99)
    add("injuries","strictly_pregame_by_date_rate",strict_pre_rate,"descriptive; same-day rows remain ambiguous",True,
        f"strict_pre={strict_pre}; same_day={same_day}; post={post}; dated={dated}")
    add("injuries","team_week_source_presence",teamweek_presence,"descriptive; does not prove healthy absence",True)
    add("injuries","development_player_week_report_presence",report_pw_rate,"descriptive; NOT missingness",True)

    score += env_rows + roster_var_rows
    score_df=pd.DataFrame(score)
    score_df.to_csv(out/"gate2a0_quality_scorecard_v1.4.csv",index=False,encoding="utf-8-sig")

    # ---------- Final augmentation decisions ----------
    hard_core_pass = all([
        len(dev)==7890, len(dev_players)==223, len(dev_games)==80,
        len(dev_pw_set)==810, pw_game_conflicts==0,
        schedule_match==len(dev_games), schedule_dup==0, date_parse==1.0,
        roster_matched==len(dev_pw_set), roster_conflict_team==0,
        pfr_nonmissing==1.0, gsis_to_pfr_conf==0, pfr_to_gsis_conf==0,
        snap_matched==len(dev_pw_set), snap_negative==0, prev_leak==0,
        team_agree is not None and team_agree>=.99
    ])

    decisions=[
        {
            "candidate":"days_since_previous_game / short_week",
            "decision":"IMPLEMENT_NOW" if hard_core_pass else "REVIEW",
            "role":"primary between-game recovery-opportunity context",
            "quality_basis":f"schedule coverage={rate(schedule_match,len(dev_games))}; rest agreement={rest_agree}",
            "restriction":"derive from schedule dates; preserve season-boundary structural state"
        },
        {
            "candidate":"previous-team-game defensive snaps",
            "decision":"IMPLEMENT_NOW" if hard_core_pass else "REVIEW",
            "role":"lagged between-game workload context",
            "quality_basis":f"current player-week coverage={rate(snap_matched,len(dev_pw_set))}; prior-record-found={prev_record_rate}",
            "restriction":"strictly prior team game only; keep record-availability flag; never use current-game snaps"
        },
        {
            "candidate":"7-day / 14-day lagged defensive snaps",
            "decision":"IMPLEMENT_NOW" if hard_core_pass else "REVIEW",
            "role":"multi-timescale workload history",
            "quality_basis":"schedule + snap-count temporal linkage",
            "restriction":"sum only games strictly before current game date; no target-informed window tuning"
        },
        {
            "candidate":"weekly years_exp / roster status / contemporaneous team",
            "decision":"IMPLEMENT_NOW" if hard_core_pass else "REVIEW",
            "role":"baseline and contemporaneous roster context",
            "quality_basis":f"player-week coverage={rate(roster_matched,len(dev_pw_set))}; team conflicts={roster_conflict_team}",
            "restriction":"freeze exact variables before model code; avoid redundant identity proxies"
        },
        {
            "candidate":"roof / surface / temp / wind / home-away",
            "decision":"SENSITIVITY_ONLY",
            "role":"pregame environmental/context controls",
            "quality_basis":"source present; variable-specific missingness reported in scorecard",
            "restriction":"no score/result/betting/postgame fields; missingness handled prespecifically"
        },
        {
            "candidate":"injury/practice report status",
            "decision":"SENSITIVITY_ONLY" if imod else "REJECT",
            "role":"pregame availability sensitivity layer",
            "quality_basis":f"team-week source presence={teamweek_presence}; strict-pre-by-date={strict_pre_rate}",
            "restriction":"use only records strictly before game date; same-day rows ambiguous; absence from report ≠ healthy"
        },
    ]
    dec_df=pd.DataFrame(decisions)
    dec_df.to_csv(out/"gate2a0_augmented_variable_decisions_v1.4.csv",index=False,encoding="utf-8-sig")

    # ---------- Summary ----------
    quality_review_pass=bool(hard_core_pass)
    summary={
        "audit_version":"1.4",
        "stage":"STAGE-2A-0",
        "purpose":"data-quality review and improvement audit after technical source/linkage PASS",
        "development_only":True,
        "amendment_context":"Re-freeze after Gate 1D v1.4 / Gate 1F v1.2 adjacency and history-semantics amendment; authoritative preprocessing split is Gate 1G v1.2.",
        "frozen_universe":{
            "pairs":int(len(dev)),
            "players":int(len(dev_players)),
            "games":int(len(dev_games)),
            "player_weeks":int(len(dev_pw_set)),
        },
        "core_quality":{
            "schedule_coverage":rate(schedule_match,len(dev_games)),
            "schedule_duplicate_rows":int(schedule_dup),
            "roster_player_week_coverage":rate(roster_matched,len(dev_pw_set)),
            "roster_team_conflicts":int(roster_conflict_team),
            "pfr_nonmissing_rate":pfr_nonmissing,
            "pfr_to_gsis_conflicts":int(pfr_to_gsis_conf),
            "snap_player_week_coverage":rate(snap_matched,len(dev_pw_set)),
            "snap_roster_team_agreement":team_agree,
            "prior_team_game_record_found_rate":prev_record_rate,
            "prior_game_temporal_leak_n":int(prev_leak),
        },
        "injury_sensitivity":{
            "ever_reported_player_metric_from_v1_1_should_not_be_interpreted_as_coverage":True,
            "team_week_source_presence":teamweek_presence,
            "development_player_week_report_presence":report_pw_rate,
            "date_modified_parse_rate":mod_parse,
            "strictly_pregame_by_date_rate":strict_pre_rate,
            "same_day_ambiguous_rows":int(same_day),
            "postgame_rows":int(post),
        },
        "quality_review_pass":quality_review_pass,
        "stage_close_authorized_if_formal_deliverables_created":quality_review_pass,
        "scientific_modeling_authorized":False,
        "blocking_before_modeling":[
            "Freeze exact Stage 2A model/feature protocol before any development model fitting.",
            "Keep W6–8 sealed until final model architecture and selection rules are frozen."
        ],
        "decisions":decisions,
        "snap_defense_snaps_quantiles":snap_q,
    }
    (out/"gate2a0_quality_summary_v1.4.json").write_text(
        json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8"
    )
    lines=[
        "NFL EDGE Stage 2A-0 — Amended External Data Augmentation Re-Freeze Audit v1.4",
        "===================================================================",
        f"Quality review PASS: {quality_review_pass}",
        f"Schedule linkage: {schedule_match}/{len(dev_games)}",
        f"Roster player-week linkage: {roster_matched}/{len(dev_pw_set)}",
        f"PFR nonmissing rate: {pfr_nonmissing}",
        f"PFR→GSIS conflicts: {pfr_to_gsis_conf}",
        f"Snap-count player-week linkage: {snap_matched}/{len(dev_pw_set)}",
        f"Snap↔roster team agreement: {team_agree}",
        f"Prior-team-game snap record found rate: {prev_record_rate}",
        f"Injury team-week source presence: {teamweek_presence}",
        f"Injury strict-pre-by-date rate: {strict_pre_rate}",
        f"Injury same-day ambiguous rows: {same_day}",
        f"Injury postgame rows: {post}",
        "Scientific modeling authorized: False",
        "",
        "Generated outputs:",
        "  gate2a0_quality_scorecard_v1.4.csv",
        "  gate2a0_augmented_variable_decisions_v1.4.csv",
        "  gate2a0_quality_summary_v1.4.json",
        "  gate2a0_quality_summary_v1.4.txt",
    ]
    (out/"gate2a0_quality_summary_v1.4.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines))

if __name__=="__main__":
    main()
