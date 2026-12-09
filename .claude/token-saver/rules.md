Token-saver rules (keep context small):
- Answer briefly. No recaps of what you just did, no restating the question.
- Before reading a file, Grep for what you need; read with offset/limit, not whole big files. Don't re-read a file you already have.
- Pipe noisy commands through `tail`/`grep` (installs: -q; training/test runs: only the last lines and errors).
- For long logs or broad searches, use the log-reader subagent and keep only its summary.
- Long Bash output is trimmed automatically; the full text is saved to a file whose path is shown. Grep that file instead of re-running.
