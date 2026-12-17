---
name: verify
description: Verify a change under knowledge/ by running the index check on the tree and on broken scratch copies of it. Use after editing a knowledge entry, knowledge/README.md or llms.txt.
---

A change under `knowledge/` has one runtime surface: `scripts/knowledge_index.py`.
Verifying the change means running that script against the tree and against copies of
the tree you broke on purpose.

1. Check the tree: `uv run scripts/knowledge_index.py --check`. The step is done when
   the command exits 0 with nothing on stdout. Whenever uv has to set up the script's
   environment it prints a line of its own on stderr, such as
   `Installed 1 package in 2ms`, so read the exit code and stdout: the script prints
   each violation on stdout and then exits 1. On `llms.txt: stale`, run it once without
   `--check`, confirm the diff of `llms.txt` shows only the lines your change accounts
   for, and check again.

2. Probe each rule the change leans on, in a scratch copy. Make a new folder outside the
   worktree (the session's scratchpad, or `mktemp -d`) and copy `knowledge/`, `llms.txt`
   and `pyproject.toml` into it. The check compares against `llms.txt` and resolves an
   entry's `extra` against `pyproject.toml`, so a copy without them fails for reasons
   that are not yours. For each probe, break one thing in the copy (a date, a `related`
   name, a link) and run
   `uv run scripts/knowledge_index.py --check --root <folder>`. The step is done when
   every probe printed the one violation you predicted before running it. Restore the
   copy between probes.

3. Keep every edit in the scratch copy while a check runs on the worktree.
   `scripts/check.sh`, and the gate that runs it, record a pass against the hash of the
   working tree and discard a pass when the tree changed during the run.

4. Request each source URL the change adds or moves:
   `curl -sL -o /dev/null -w '%{http_code} %{url_effective}\n' <url>`. The step is done
   when the report lists every such URL with its status and the address it ended on. A
   status other than 200 goes into the report as it came back.

Report what you ran and what each run printed: the check's exit code, each probe with
the violation it produced, and each URL with its status.
