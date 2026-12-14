# Results log

Every run, including negative and inconvenient results.
Each entry: date, script + git commit, config, key numbers (copied from the script's output file), interpretation.

## 2026-12-14 | run_experiments.py @ f175828 | first full run (provisional decisions, see decisions.md)
Config: 70/10/20 split by flow count, seed 0, m=5, fixed XGBoost params; k, k_alerts, alpha chosen on val. Numbers from results/main/{all_features,no_ttl}/report.txt (all test flows).

| model | variant | PR-AUC | TPR@1% | false alerts@1% | TPR@0.1% | false alerts@0.1% |
|---|---|---|---|---|---|---|
| B1 global XGBoost | all | 0.9981 | 0.9849 | 4447 | 0.9407 | 430 |
| M stage 2 (k=5) | all | 0.9981 | 0.9849 | 4548 | 0.9459 | 574 |
| C1 shuffled ctx | all | 0.9981 | 0.9849 | 4513 | 0.9397 | 383 |
| C2 oracle ctx | all | 0.9988 | 0.9930 | 4531 | 0.9556 | 524 |
| B3 host EWMA | all | 0.9971 | 0.9797 | 4148 | 0.8969 | 532 |
| B1 global XGBoost | no_ttl | 0.9981 | 0.9844 | 4481 | 0.9404 | 441 |
| M stage 2 (k=20) | no_ttl | 0.9981 | 0.9842 | 4435 | 0.9461 | 616 |
| C1 shuffled ctx | no_ttl | 0.9980 | 0.9797 | 3874 | 0.9271 | 128 |

Negative results:
- M does not beat the global baseline B1 on PR-AUC (equal to 4 decimals) in either variant. At FPR 0.1% M has ~0.5 pt higher TPR but also more false alerts on test (574 vs 430), because the val-chosen threshold transfers differently. No clear win.
- Shuffled-order context (C1) is as good as M on PR-AUC: the order of a host's earlier scores adds nothing measurable.
- Context features take 75% (all) / 82% (no_ttl) of Stage 2's gain, yet add no accuracy: consistent with them standing in for host identity / the flow features, not adding new information.
- B2 sticky host rule (as defined) degenerates: once a host is flagged every flow scores 1, so it reproduces the srcip-prefix rule (B0) and cannot meet a 1% FPR budget (TPR 0 at both thresholds).
- Dropping sttl/dttl/ct_state_ttl barely changes B1 (PR-AUC 0.9981 both).
- Ceiling: even the oracle context only reaches 0.9988, so there is little room on this split. Single seed, no confidence intervals yet.
