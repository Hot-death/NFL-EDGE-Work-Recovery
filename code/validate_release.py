#!/usr/bin/env python3
"""Validate the public v1.0.0 aggregate release.

Checks released aggregate tables and the final claim registry.
This script does NOT refit the final GAM or Bayesian models.
"""
from pathlib import Path
import csv
import math
import re

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"

def read_csv(name):
    with (R / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def as_float(x):
    x = str(x).strip().replace(",", "").replace("−", "-").replace("+", "")
    return float(x)

def assert_close(label, got, exp, tol=1e-12):
    if not math.isclose(float(got), float(exp), rel_tol=0.0, abs_tol=tol):
        raise AssertionError(f"{label}: expected {exp}, observed {got}")

# Required files.
required = [
    "main_table_1.csv", "main_table_2.csv", "core_results.csv",
    "final_claim_registry.csv",
    "supplementary_table_S4.csv", "supplementary_table_S5.csv",
    "supplementary_table_S7.csv", "supplementary_table_S8.csv",
    "supplementary_table_S12.csv", "supplementary_table_S13.csv",
    "supplementary_table_S14.csv",
]
missing = [x for x in required if not (R / x).exists()]
if missing:
    raise SystemExit("FAIL: missing required files: " + ", ".join(missing))

# S4: development GAM blocks.
s4 = {r["GAM block"]: r for r in read_csv("supplementary_table_S4.csv")}
assert_close("S4 M0 RMSE", as_float(s4["M0"]["RMSE (m/s)"]), 0.7535)
assert_close("S4 M1 RMSE", as_float(s4["M1"]["RMSE (m/s)"]), 0.6857)
assert_close("S4 M2 RMSE", as_float(s4["M2"]["RMSE (m/s)"]), 0.6685)

# S5: locked holdout.
s5 = {r["Layer"]: r for r in read_csv("supplementary_table_S5.csv")}
assert_close("S5 overall RMSE", as_float(s5["Overall"]["RMSE (m/s)"]), 0.6848)
assert_close("S5 overall MAE", as_float(s5["Overall"]["MAE (m/s)"]), 0.5433)
assert_close("S5 overall OOS R2", as_float(s5["Overall"]["OOS R²"]), 0.2651)
assert_close("S5 overall calibration slope", as_float(s5["Overall"]["Calibration slope"]), 1.0009)

# S7: individual slope reliability at >=20 observations/half.
s7 = {r["Support threshold"]: r for r in read_csv("supplementary_table_S7.csv")}
r20 = s7["≥20 observations/half"]
pearson = re.search(r"[-+−]?\d+\.\d+", r20["Pearson r (95% CI)"]).group(0).replace("−","-")
icc = re.search(r"[-+−]?\d+\.\d+", r20["ICC(3,1) (95% CI)"]).group(0).replace("−","-")
assert_close("S7 Pearson r", pearson, 0.135)
assert_close("S7 ICC", icc, 0.118)
assert_close("S7 sign concordance", r20["Sign concordance"].replace("%",""), 52.7)

# S8: primary 2021 pressure association.
s8 = {(r["Layer"], r["Sample"]): r for r in read_csv("supplementary_table_S8.csv")}
assert_close("S8 W1-5 Bayesian OR", s8[("Primary Bayesian","W1–5 development")]["ΔV odds ratio"], 1.094)
assert_close("S8 W6-8 seen Bayesian OR", s8[("Primary Bayesian","W6–8 seen players")]["ΔV odds ratio"], 1.304)

# S12: 2022 rolling + direct transfer.
s12 = {r["Evaluation"]: r for r in read_csv("supplementary_table_S12.csv")}
r22 = s12["2022 rolling W3–W9"]
assert_close("S12 2022 M1", r22["M1 RMSE (m/s)"], 0.8089)
assert_close("S12 2022 M2", r22["M2 RMSE (m/s)"], 0.8011)
if "median -0.00735" not in r22["M2−M1 bootstrap result"]:
    raise AssertionError("S12 2022 delta-RMSE median mismatch")
direct = s12["Direct 2021 W1–W5 → 2022 W1–W9"]
assert_close("S12 direct M1", direct["M1 RMSE (m/s)"], 0.8769)
assert_close("S12 direct M2", direct["M2 RMSE (m/s)"], 0.8357)
if "median -0.0402" not in direct["M2−M1 bootstrap result"]:
    raise AssertionError("S12 direct delta-RMSE median mismatch")

# S13: independent-season pressure.
s13 = {r["Season/sample"]: r for r in read_csv("supplementary_table_S13.csv")}
assert_close("S13 2022 W1-5 OR", s13["2022 W1–5 independent"]["ΔV odds ratio"], 1.446)
assert_close("S13 2022 W6-9 OR", s13["2022 W6–9 seen"]["ΔV odds ratio"], 1.449)

# S14: harmonized elapsed-time contrasts.
s14 = {r["Season"]: r for r in read_csv("supplementary_table_S14.csv")}
assert_close("S14 2021 contrast", as_float(s14["2021 harmonized"]["Elapsed-time contrast (m/s)"]), 0.0275)
assert_close("S14 2022 contrast", as_float(s14["2022 independent"]["Elapsed-time contrast (m/s)"]), 0.0137)
assert_close("S14 pooled contrast", as_float(s14["Pooled secondary"]["Elapsed-time contrast (m/s)"]), 0.0202)
if s14["Pooled secondary"]["Pairs"].replace(",","") != "23761":
    raise AssertionError("S14 pooled pair count mismatch")
if s14["Pooled secondary"]["Players"] != "315":
    raise AssertionError("S14 pooled player count mismatch")

# Claim registry.
claims = {r["claim_id"]: r for r in read_csv("final_claim_registry.csv")}
expected = {
    "C01": "0.7535", "C03": "0.6685", "C04": "0.6848",
    "C11": "+0.0472", "C16": "0.118", "C18": "1.094",
    "C21": "0.8089", "C22": "0.8011", "C27": "1.446",
    "C30": "+0.0137", "C31": "+0.0202", "C32": "23761",
}
for cid, value in expected.items():
    if cid not in claims or claims[cid]["value"] != value:
        raise AssertionError(f"{cid}: claim-registry mismatch")

print("PASS: released aggregate tables match the frozen final values.")
print("PASS: final claim registry matches the selected audit targets.")
print("NOTE: validation confirms release consistency; it does not refit the final GAM/Bayesian models.")
