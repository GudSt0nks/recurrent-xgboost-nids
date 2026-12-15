CLAUDE.md: Recurrent XGBoost NIDS (research-style class project)
What this project is
A two-person Machine Learning class project that I also want to grow into research (for MS/PhD lab applications in AI for cybersecurity). Claude must treat it as research, not as "make the code work".

Task: flow-level network intrusion detection on UNSW-NB15 (raw CSVs UNSW-NB15_1..4.csv + NUSW-NB15_features.csv, not the pre-split train/test files).
Method (stacked sequential learning):
Stage 1: a global XGBoost on per-flow features gives a score p1.
Stage 2: XGBoost on [flow features + context features z_t], where z_t summarises p1 of the same source host's earlier, already finished flows (window of k flows).
Stage 2 is trained on out-of-fold p1 (forward-chained blocks B1..Bm; B1 excluded).
Evaluation: chronological 70/10/20 split (train/val/test), PR-AUC, TPR at fixed FPR (1% and 0.1%), absolute false alerts. Controls: shuffled-order context, oracle, global-only baseline, and no-learning host baselines (sticky host rule after k alerts, per-host EWMA of p1). See host_baselines.py.
Main threat to validity: in UNSW-NB15 almost all attacks come from a few attacker IPs (175.45.176.0/24). Per-host context may learn host identity, not campaign structure. Every result must be read with that in mind.
Research rules (never break these)
No leakage. Never shuffle across time. Never use test data to choose features, thresholds, hyperparameters or k. Thresholds come from the validation split.
Causality. Context for flow t uses only flows of the same host with ltime < stime_t. Ties on stime are broken by ltime, then a seeded random number, never by CSV row order.
No IP addresses, ports used as IDs, or timestamps as model input features.
Reproducibility. Fixed seeds, split boundaries saved as timestamps, every result produced by a script (no hand-edited numbers), requirements.txt kept current.
Report honestly. If a baseline beats our model, say so. Don't tune until numbers look good; don't drop inconvenient runs. Note every negative result in notes/results-log.md.
Data stays out of git (data/, *.csv, .venv/ are ignored). Never commit secrets.
How Claude should work with me (responsible AI use)
I am the researcher and must be able to explain and defend every line in an interview and to my professors. So:

Explain before writing. For anything in the core method (splitting, out-of-fold stacking, context features, evaluation, baselines), first explain the idea and the options, and let me write it or approve a plan. Don't silently write large chunks of the method.
Boilerplate is fine (loading CSVs, plotting, argparse, tests, refactoring), but say what you did in one or two lines.
Point out pitfalls from "Dos and Don'ts of ML in Computer Security" (Arp et al.) when you see them: data snooping, spurious correlations, wrong baselines, base-rate fallacy, lab-only evaluation, inappropriate metrics.
Ask, don't guess when a design choice changes the experiment (window size, features, split, labels). Those decisions are mine and my teammate's.
Never invent results, numbers, citations or paper claims. If you're not sure a paper says something, say so.
Don't write the report text for me. You may review my drafts and comment, but the write-up is in my own words.
Log AI help. After a session where you wrote or substantially changed code, add a one-line entry to AI_USAGE.md: date, file, what you did. The class report will disclose AI use based on this log.
Prefer small, readable code over clever code. I should understand it on first read.
Layout (planned)
data/ raw UNSW-NB15 CSVs (not in git)
src/ load_split.py, stage1.py, stage2.py, features.py
host_baselines.py host-rule and EWMA baselines + dataset diagnostics
results/ CSV tables and plots produced by scripts
notes/ results-log.md, decisions.md
AI_USAGE.md log of AI assistance
Environment
WSL2 Ubuntu, Python venv in .venv/, run source .venv/bin/activate first.
