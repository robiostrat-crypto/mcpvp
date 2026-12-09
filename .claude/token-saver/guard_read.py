#!/usr/bin/env python3
"""PreToolUse hook for Read: refuse a whole-file read of a big text file.

If Read is called with no offset/limit on a text file longer than
TOKEN_SAVER_READ_MAX_LINES (default 500) lines, the call is denied and Claude is
told to Grep first or read a range. Passing any `limit` lets the read through.
"""
import json, os, sys

MAX_LINES = int(os.environ.get("TOKEN_SAVER_READ_MAX_LINES", "500"))
SKIP_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".ipynb", ".svg", ".bmp"}


def main():
    try:
        data = json.load(sys.stdin)
    except Exception:
        return
    ti = data.get("tool_input") or {}
    path = ti.get("file_path")
    if not path or ti.get("limit") or ti.get("offset") or ti.get("pages"):
        return
    if os.path.splitext(path)[1].lower() in SKIP_EXT or not os.path.isfile(path):
        return
    size = os.path.getsize(path)
    if size < MAX_LINES * 20:  # too small to matter, skip counting
        return
    with open(path, "rb") as f:
        n = sum(1 for _ in f)
    if n <= MAX_LINES:
        return
    reason = (f"token-saver: {path} has {n} lines (~{size // 1024} KB, roughly {size // 4:,} tokens). "
              f"Grep for what you need first, then Read with offset/limit around it. "
              f"If you truly need it all, call Read again with limit={n}.")
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": reason}}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
