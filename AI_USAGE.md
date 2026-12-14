# AI usage log

One line per session where AI wrote or substantially changed code or docs.
Format: `YYYY-MM-DD | file(s) | what the AI did`

2026-12-07 | requirements.txt, AI_USAGE.md, notes/decisions.md, notes/results-log.md | Claude Code created project scaffolding (pinned venv packages, empty log/notes templates).
2026-12-07 | src/load_split.py, host_baselines.py | Claude Code wrote CSV loader/cleaner (loading only, no split) and dataset diagnostics (`python host_baselines.py diagnostics` -> results/diagnostics/).
