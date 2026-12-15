# Plan for baselines and the recurrent (stacked) XGBoost model

Draft by Claude, 2026-12-14, for Vladimir and teammate to approve or change.
Nothing below is implemented yet. Numbers quoted come from
`results/split_check/report.txt` (run `python -m src.split_check`).

## What the split check found (candidate 70/10/20 by flow count)

- **Base-rate shift.** Train attack rate 9.7%, val 19.5%, test 19.5%. All of
  day 1 (Jan 22, 1.09M flows, 2.0% attacks) lands in train; val and test are
  only Feb 18 afternoon. Category mix *within attacks* is stable
  (Generic 66-69%, Exploits 13-15%), so the shift is mostly in the rate.
  Thresholds chosen on val are fine because val and test look alike.
- **Boundaries are clean.** 13 and 37 flows share the cut second; 32 train
  flows and 50 val flows are still running at the next split's start.
  Negligible, but the context code must respect `ltime < stime_t`.
- **Hosts.** 43 source IPs; every val/test host is already in train.
  All 321k attacks come from 175.45.176.0-3. A rule "srcip in that /24"
  gives recall 1.0 and precision 0.89 on test. Any host-level model can
  score high just by learning who the attacker is.
- **Exact duplicates.** 8.5% of test flows (18.7% of test attacks, mostly
  Generic) have an identical feature vector in train; <1% of those disagree
  on the label. Not leakage in the "same row" sense (different times), but
  it inflates scores. Report results with and without them.
- **Shortcut features.**
  - `sttl`: 254 means 90% attack, 31 means 0% attack. TTL is a property of
    the sender's OS and network path, so it is close to a host ID.
    `dttl` and `ct_state_ttl` are derived from the same thing.
  - `is_ftp_login`, `ct_ftp_cmd`, `ct_flw_http_mthd`: missing in 38% of
    train but 98% of test, and missingness follows the source CSV file,
    not the traffic. Missing rows have a 21% attack rate vs 2% otherwise.
    That is a recording artefact the model can exploit.
  - The `ct_*_ltm` / `ct_srv_*` features are already per-host counts over the
    last 100 connections, i.e. a built-in context feature. I have not
    verified from the dataset paper whether they are computed causally.

## Decisions needed (go in notes/decisions.md)

1. **Split.** (a) keep 70/10/20 by flow count over both days, or
   (b) use day 2 only (homogeneous base rate, ~1.45M flows), or
   (c) day 1 + first part of day 2 train, rest val/test by time.
   My recommendation: (a) as the main split, (b) as a robustness check.
2. **Features.** Recommendation: drop IDs/ports/timestamps (rule), drop
   the three FTP/HTTP fields with file-dependent missingness, and run every
   model twice: with and without `sttl`/`dttl`/`ct_state_ttl`.
3. **Label.** Binary `label` for training, `attack_cat` for per-category
   recall only.
4. **Host = srcip** (only option that matches the method; dstip-based
   context is a possible extension).

## Models (in order of implementation)

| ID | Model | Purpose |
|----|-------|---------|
| B0 | "srcip in 175.45.176.0/24" rule | how far pure host identity gets you |
| B1 | Global XGBoost on flow features (= Stage 1) | the main baseline |
| B2 | Sticky host rule: alert all flows of a host after k Stage-1 alerts | no-learning context baseline |
| B3 | Per-host EWMA of p1, thresholded | no-learning context baseline |
| M  | Stage 2 XGBoost on [flow features + z_t] | our model |
| C1 | M with context from a shuffled flow order | does order matter? |
| C2 | M with context from true labels of earlier flows (oracle) | upper bound |

**Out-of-fold p1 for Stage 2.** Sort train by time, cut into m blocks
B1..Bm. For block Bj, train Stage 1 on B1..B(j-1), predict Bj. B1 has no
p1 and is dropped from Stage 2 training. For val/test, p1 comes from Stage 1
trained on all of train. Open: m (suggest 5).

**Context z_t** (same srcip, flows with ltime < stime_t, last k of them):
mean p1, max p1, count of p1 > 0.5, number of earlier flows available
(capped at k), seconds since the last finished flow. k chosen on val from
a small list, e.g. {5, 20, 100}.

**Evaluation** (thresholds from val only): PR-AUC, TPR at FPR 1% and 0.1%,
absolute false alerts on test, recall per attack category, and the same
table restricted to test flows without an exact duplicate in train.

**Extra check I suggest for the host-identity threat:** leave-one-attacker-
host-out. Train on 3 of the 4 attacker IPs, test on flows of the 4th
(plus normal traffic). If the context model only learned host identity,
its gain over B1 should disappear there.
