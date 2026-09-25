NFL EDGE Figure 3 — Unit-corrected + layout-fixed source
Date: 2026-09-25

Scientific values are unchanged from the unit-corrected v1.6 source.
This patch changes layout only.

Layout corrections
1. Panel A:
   The vertical zero-reference line now begins below the annotation block,
   preventing it from passing through the model label, interval text, and sample-size text.

2. Panel C:
   Figure height increased from 106 mm to 118 mm.
   A dedicated title/subtitle header zone was created.
   Forest rows moved to y = 87, 94, 101.
   Axis moved to y = 106.
   The zero-reference line begins at y = 84, below the subtitle.
   This removes title/subtitle/first-row overlap and preserves readable spacing.

Unchanged
- All numerical estimates and intervals
- SI conversion factor and unit audit
- Panel A/B/C scientific content
- Colors, symbols, line widths, and statistical encoding

Run:
  powershell -ExecutionPolicy Bypass -File ".\Run_Figure3_v1.7_LayoutFixed.ps1"

Expected output stem:
  Figure3_v1.7_UnitCorrected_LayoutFixed
