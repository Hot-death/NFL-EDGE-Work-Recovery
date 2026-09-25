NFL EDGE STAGE 2J - CROSS-SEASON INDEPENDENT REPLICATION
Date: 2026-09-21
Version: v1.0
Status: PASS WITH PARTIAL RECOVERY REPLICATION

Independent season:
- 2022 NFL Big Data Bowl 2025 archived Weeks 1-9.
- 23,466 DE/OLB initial pass rushes.
- 23,439 strict DeltaV0-1s valid (99.88%).
- 11,675 primary repeated-rush pairs / 230 players / 136 games.

Replicated:
1. Strict DeltaV0-1s measurement/schema transport.
2. Recent scalar kinematic history retained incremental predictive value.
3. DeltaV0-1s -> same-rush pressure ecological association.

Partially replicated:
- Recovery-opportunity association remained positive but attenuated:
  +0.0137 m/s per 2022 P75-P25 contrast,
  95% CI -0.0018 to +0.0293, p=0.083.
- Pooled 2022-minus-2021 recovery-slope interaction p=0.359.

Predictive harmonized replication:
- 2022 rolling M1 RMSE 0.8846; M2 0.8761.
- Paired player-bootstrap M2-M1 DeltaRMSE median -0.0080,
  95% CI -0.0125 to -0.0039.
- Train 2021 W1-W5 -> test 2022 W1-W9:
  M1 RMSE 0.9590; M2 0.9139.
  M2-M1 DeltaRMSE bootstrap 95% CI -0.0538 to -0.0353.
- No 2022 hyperparameter tuning.

Ecological pressure:
- 2022 W1-W5 OR 1.446 (95% CI 1.306-1.601).
- 2022 W6-W9 seen-player OR 1.449 (95% CI 1.311-1.602).

Important boundaries:
- 2022 archived plays lack the same official drive identifier available in the 2021 workflow.
  A reproducible contiguous-possession drive proxy was used.
- The original serialized 2021 GAM-M2 object was not present in the available package.
  Predictive replication therefore uses a fixed harmonized Ridge+spline architecture and
  must not be described as exact serialized GAM transport.
- The 2021 primary model selection, Bayesian inference, and W6-W8 locked evaluation remain unchanged.
- No physiological-fatigue, causal-recovery, or substitution-threshold claims are authorized.
