# Research permissions

Global AGENTS.md governs workflow. Never launch experiments, read credentials, or edit/write EXPERIMENT_LOG.md. The user writes logs; the human-invoked launcher may append job links. These restrictions also apply to shell, SSH, wrappers, and alternate interpreters.

config.toml selects a workspace-based profile: .env access is denied and experiment logs are read-only. rules/research.rules blocks explicit launch command prefixes. Project config/rules load in trusted Codex projects at startup; restart the session to load them. Managed policy can impose additional restrictions.

Command-prefix rules cannot express arbitrary remote-shell substring matching. In particular, an SSH command containing a launch remains prohibited by the workflow even when its arguments do not match a literal prefix rule. Do not claim prefix rules provide a universal command-content filter.

Preserved source restrictions (each is enforced by the profile, command rules, and/or the workflow above):

- `Bash(sbatch:*)`
- `Bash(srun:*)`
- `Bash(salloc:*)`
- `Bash(python cluster/launch.py:*)`
- `Bash(uv run python cluster/launch.py:*)`
- `Bash(python -m src.run:*)`
- `Bash(uv run python -m src.run:*)`
- `Read(./.env)`
- `Edit(**/EXPERIMENT_LOG.md)`
- `Write(**/EXPERIMENT_LOG.md)`
