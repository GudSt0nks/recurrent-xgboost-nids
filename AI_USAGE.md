# AI usage log

One line per session where AI wrote or substantially changed code or docs.
Format: `YYYY-MM-DD | file(s) | what the AI did`

2026-12-07 | requirements.txt, AI_USAGE.md, notes/decisions.md, notes/results-log.md | Claude Code created project scaffolding (pinned venv packages, empty log/notes templates).
2026-12-07 | src/load_split.py, host_baselines.py | Claude Code wrote CSV loader/cleaner (loading only, no split) and dataset diagnostics (`python host_baselines.py diagnostics` -> results/diagnostics/).
2026-12-14 | src/split_check.py, notes/model-plan.md, requirements.txt | Claude Code wrote split diagnostics (balance, boundary overlap, hosts, cross-split duplicates, KS shift; trains nothing), drafted a model plan for approval (no method code), made the nvidia-nccl pin Linux-only so the venv installs on Windows.
2026-12-14 | src/load_split.py, src/features.py, src/stage1.py, src/stage2.py, src/evaluate.py, host_baselines.py, run_experiments.py, tests/test_features.py, notes/decisions.md, notes/results-log.md | At user request Claude Code implemented the split, causal host-context features, Stage 1 with forward-chained OOF, Stage 2, host baselines, controls and evaluation; ran both feature variants; logged provisional decisions and results.
2026-12-15 | run_experiments.py, models/ | Claude Code made the script save the trained XGBoost models and reran both variants (scores identical to the 2026-12-14 run).
