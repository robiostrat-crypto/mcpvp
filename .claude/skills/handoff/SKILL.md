---
name: handoff
description: Save the session's state to HANDOFF.md so the user can /clear and continue in a fresh, cheap context.
disable-model-invocation: true
argument-hint: "[optional focus]"
---
Write the current state of this work to `HANDOFF.md` in the project root so a fresh session can pick up with no other context. Focus: $ARGUMENTS

If `HANDOFF.md` exists, read it first and update it in place: keep its numbering, mark finished steps done, and drop details that no longer matter. Keep the whole file under ~80 lines.

Include only:
1. **Goal**: one or two lines.
2. **Done**: numbered steps finished, one line each, with the commit or branch if any.
3. **Now**: what is in progress, exact state (branch, running jobs, last result with numbers).
4. **Next**: numbered next steps, the first one concrete enough to start without questions.
5. **Gotchas**: decisions made and why, traps found, commands that work (exact).
6. **Key files**: paths with a few words each.

Don't paste code or logs; point to files and line numbers. Then tell the user in one line: "HANDOFF.md saved. Run /clear, then say: read HANDOFF.md and continue from Next 1."
