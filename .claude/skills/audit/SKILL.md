---
name: audit
description: Check this project and Claude Code setup for token waste and suggest fixes.
disable-model-invocation: true
---
Audit token use for this project. Be quick and cheap: use `wc`, `ls`, `du` and Grep, don't read big files whole.

Check and report, each as one line with a concrete fix:
1. `CLAUDE.md` files (project root, `.claude/`, `~/.claude/CLAUDE.md`, subfolders): line count. Over ~150 lines → suggest moving workflow-specific parts into skills that load only when needed.
2. Large files Claude tends to open (logs, checkpoints, CSV, datasets, `node_modules`, `venv`, `runs/`, `wandb/`) that are not in `.gitignore` or `.claudeignore`-style deny rules → suggest `permissions.deny` Read rules in `.claude/settings.json`, e.g. `"Read(./runs/**)"`.
3. Commands in the repo's docs/scripts that print a lot (training loops, pip install, tests) → suggest quiet flags, `| tail -n 50`, or logging to a file.
4. MCP servers enabled (`claude mcp list` if available) that this project doesn't use → suggest disabling them with `/mcp`.

Finish with the 3 changes that would save the most, and these habits:
- `/clear` between unrelated tasks; `/handoff` first if you want to continue later.
- `/usage` and `/context` to see where tokens go.
- Sonnet (`/model`) or lower `/effort` for routine work; keep Opus for hard problems.
- Specific prompts with file names instead of "look around the repo".
- Avoid long idle sessions with background commands or scheduled check-ins; each check-in resends the whole context.
