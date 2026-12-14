# Design decisions

Each entry: date, decision, options considered, reason, who decided.
Decide before looking at test-split results.

## Open
- [ ] Host definition (srcip only?)
- [ ] Split rule: 70/10/20 by flow count or by time; handling of the two capture days
- [ ] Feature exclusions beyond IPs/ports/timestamps/labels (TTL features?)
- [ ] Label: binary `Label` for training, `attack_cat` for analysis only?
- [ ] Context window k (choose on validation only)
- [ ] Number of OOF blocks m

## Decided

## Provisional (picked by Claude on 2026-12-14 so the first runs could go ahead; confirm or change)
- Split: 70/10/20 by flow count over both capture days, ordered by (stime, ltime, seeded random, seed 0). Boundaries saved in results/main/*/split_boundaries.json. Reason: matches the planned design; day-2-only is a robustness check still to run.
- Host = srcip.
- Label: binary `label` for training; `attack_cat` only for per-category recall.
- Features: all except IDs/ports/timestamps/labels and the three fields with file-dependent missingness (is_ftp_login, ct_ftp_cmd, ct_flw_http_mthd). Every model is run twice: with and without sttl/dttl/ct_state_ttl.
- OOF blocks m = 5 (block 1 dropped from Stage 2 training).
- k in {5, 20, 100}, chosen by validation PR-AUC. Sticky k_alerts in {1, 5, 20}, EWMA alpha in {0.1, 0.3, 0.5}, both chosen on validation.
- XGBoost hyperparameters fixed (300 trees, depth 6, lr 0.1, subsample/colsample 0.8), not tuned.
