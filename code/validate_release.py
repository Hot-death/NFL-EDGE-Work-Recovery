#!/usr/bin/env python3
"""Validate the public aggregate release.

This script checks release-table presence and selected manuscript claim values.
It does NOT refit the final GAM or Bayesian models.
"""
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

required = [
    "main_table_1.csv",
    "main_table_2.csv",
    "supplementary_table_S4.csv",
    "supplementary_table_S5.csv",
    "supplementary_table_S7.csv",
    "supplementary_table_S8.csv",
    "supplementary_table_S12.csv",
    "supplementary_table_S13.csv",
    "supplementary_table_S14.csv",
    "final_claim_registry.csv",
]

missing = [x for x in required if not (RESULTS / x).exists()]
if missing:
    raise SystemExit("FAIL: missing required files: " + ", ".join(missing))

with (RESULTS / "final_claim_registry.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = {r["claim_id"]: r for r in csv.DictReader(f)}

expected = {
    "C01": "0.7535",
    "C03": "0.6685",
    "C04": "0.6848",
    "C11": "+0.0472",
    "C16": "0.118",
    "C18": "1.094",
    "C21": "0.8089",
    "C22": "0.8011",
    "C27": "1.446",
    "C30": "+0.0137",
    "C31": "+0.0202",
    "C32": "23761",
}

errors = []
for cid, value in expected.items():
    if cid not in rows:
        errors.append(f"{cid}: missing")
    elif rows[cid]["value"] != value:
        errors.append(f"{cid}: expected {value}, observed {rows[cid]['value']}")

if errors:
    raise SystemExit("FAIL:\n" + "\n".join(errors))

print("PASS: aggregate release files present and selected final claims match the frozen registry.")
print("NOTE: this validates archive consistency; it does not reproduce the final model fits.")
