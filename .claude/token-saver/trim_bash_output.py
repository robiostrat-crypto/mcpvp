#!/usr/bin/env python3
"""PostToolUse hook for Bash: shrink what Claude sees of the command output.

Always: strip ANSI colour codes, collapse carriage-return progress bars (tqdm etc.)
to their final state, and fold runs of identical lines.
If the result is still longer than TOKEN_SAVER_MAX_CHARS (default 6000), keep the
head and tail and save the full output to a file whose path is shown to Claude.
Put `# full-output` anywhere in the command to skip trimming.
"""
import json, os, re, sys, tempfile, hashlib

MAX_CHARS = int(os.environ.get("TOKEN_SAVER_MAX_CHARS", "6000"))
HEAD_LINES = int(os.environ.get("TOKEN_SAVER_HEAD_LINES", "30"))
TAIL_LINES = int(os.environ.get("TOKEN_SAVER_TAIL_LINES", "60"))
MAX_LINE = 400  # a single line longer than this is cut in the middle

ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")


def clean(text):
    text = ANSI.sub("", text)
    out, prev, count = [], None, 0
    for line in text.split("\n"):
        if "\r" in line:  # progress bar: keep the last non-empty frame
            parts = [p for p in line.split("\r") if p.strip()]
            line = parts[-1] if parts else ""
        if len(line) > MAX_LINE:
            line = line[:200] + f" …[{len(line) - 350} chars]… " + line[-150:]
        if line == prev:
            count += 1
            continue
        if count:
            out.append(f"    [previous line repeated {count}x]")
        out.append(line)
        prev, count = line, 0
    if count:
        out.append(f"    [previous line repeated {count}x]")
    return "\n".join(out)


def save_full(raw, key):
    base = os.environ.get("CLAUDE_PLUGIN_DATA") or tempfile.gettempdir()
    d = os.path.join(base, "outputs")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{key}.log")
    with open(path, "w", encoding="utf-8", errors="replace") as f:
        f.write(raw)
    return path.replace("\\", "/")


def shorten(text, raw, key, name):
    if len(text) <= MAX_CHARS:
        return text
    lines = text.split("\n")
    if len(lines) > HEAD_LINES + TAIL_LINES:
        head, tail = lines[:HEAD_LINES], lines[-TAIL_LINES:]
        cut = len(lines) - HEAD_LINES - TAIL_LINES
    else:  # few but very long lines
        head, tail, cut = [text[: MAX_CHARS // 3]], [text[-MAX_CHARS // 2 :]], 0
    path = save_full(raw, f"{key}-{name}")
    note = (f"[token-saver: {cut} lines / {len(raw)} chars of {name} hidden. "
            f"Full output: {path} — grep or sed -n that file, don't re-run the command]")
    return "\n".join(head + [note] + tail)


def main():
    try:
        data = json.load(sys.stdin)
    except Exception:
        return
    resp = data.get("tool_response")
    cmd = (data.get("tool_input") or {}).get("command", "")
    if not isinstance(resp, dict) or resp.get("isImage") or "# full-output" in cmd:
        return
    key = data.get("tool_use_id") or hashlib.md5(cmd.encode()).hexdigest()[:12]
    key = re.sub(r"[^A-Za-z0-9_-]", "_", key)[-40:]
    new = dict(resp)
    changed = False
    for name in ("stdout", "stderr"):
        raw = resp.get(name)
        if not isinstance(raw, str) or not raw:
            continue
        short = shorten(clean(raw), raw, key, name)
        if len(short) < len(raw):
            new[name] = short
            changed = True
    if changed:
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PostToolUse", "updatedToolOutput": new}}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass  # never break the tool call
    sys.exit(0)
