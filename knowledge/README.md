# The knowledge base

Everything this repository has read about evaluating LLM applications, as one file per
topic, for agents and people to query. The query surface is [`llms.txt`](../llms.txt)
at the repository root: fetch it, pick a line, fetch that file.

## Shelves

- `methodology/`: what the practitioners whose work `axial` implements say to do, and
  where they disagree. Sources are their writing. Changes rarely.
- `procedures/`: a loop a team runs end to end, written as numbered steps, each with its
  trigger, its artifact and whether a human gates it. Cites landscape entries for the
  tools it uses and methodology entries for the numbers it quotes.
- `landscape/`: one tool per file. Claims decay, so every file carries the date its
  sources were read and the index shows it.

Nothing but this README and the three shelf directories may live under `knowledge/`,
and a shelf holds only Markdown files; the check fails on any other path. Dotfiles such
as `.DS_Store` are ignored.

## Frontmatter

Every file starts with YAML frontmatter. Required: `name` (equals the filename stem,
kebab-case, unique across shelves), `description` (one line, at most 160 characters, no
trailing period; it is the index line, so say what the file answers), `shelf` (equals
the directory), `updated` (date of the last substantive change), `sources` (a list of
`{url, read}`). Optional: `related` (names of other files), and for landscape entries
`license` (SPDX identifier, or `proprietary`) and `extra` (the optional-dependency
group in `pyproject.toml` through which `axial` depends on the tool; absent means no
dependency). `license` and `extra` are landscape-only: the check rejects either on
another shelf. Any other key is unknown and the check rejects it.

`read` is the day the whole source was fetched and read in full. A copy served from a
cache carries the day the copy was fetched. A keyword search of the source, or a read of
one section of a page, leaves the date as it was. For a source of many pages, such as a
repository or a docs site, the date covers the pages the file's claims rest on, each
read in full. A date written in the body, as in `(read 2026-10-07)`, means the same for
the pages it names. This meaning holds for dates added or moved from 2026-11-27 on.
Nothing records how the older dates were read. The check tests only that `read` is a
date and not a future one, so the commit message says how a source was read when it adds
or moves one.

A change that adds a dated Corrections note is substantive, even when all it corrects is
the description, and it moves `updated` to the note's date. The check fails an entry
whose newest note is dated later than `updated`. It reads notes only under the heading
`## Corrections`, so `landscape-overview`, which keeps its corrections in its prose, is
outside it. Notes dated 2026-11-25 and 2026-11-30 in five entries say `updated` keeps
its date. They were written before this rule, and each of those entries has a later note
that moved it.

The check refuses a `read` or `updated` date later than the day of the run. It reads that
day in the time zone furthest ahead of UTC, which is UTC+14, so the date on your own
calendar always passes, on a laptop and in CI alike. The cost is that a date passes from
the moment it begins there, which is up to 26 hours before it begins for the author.

Links between files are relative Markdown links so GitHub renders them. The check
resolves them.

Landscape entries, except `landscape-overview`, have the same seven headings in this
order: What it is, Core abstraction, Where it sits, Maturity, Biggest complaint,
Relation to axial, Corrections. A heading with nothing to say holds one line.
Corrections are dated notes, newest last; a corrected claim stays in the file. A note
opens its line with its date and a colon, as in `2026-12-04: ...`, which is how the
check finds it. The check refuses a line under Corrections where only a list marker,
emphasis marks (`*`, `_` or a backtick) or white space stand before that date or
between it and the colon, since the note would otherwise go unread. A quoted line,
which opens with `>`, is left alone.

## Commands

```bash
uv run scripts/knowledge_index.py            # rewrite llms.txt
uv run scripts/knowledge_index.py --check    # validate
```

Run this way, with no `python` after `uv run`, uv reads the dependencies the script
declares at its top and installs PyYAML alone, so a fresh worktree answers without
building the project's environment. CI and `scripts/check.sh` run the same script as
`uv run python scripts/knowledge_index.py --check`, inside that environment.

The check reports every violation before exiting and never writes an index for a broken
tree. A `related` name resolves against every Markdown file on the shelves, so an entry
that fails its own rules is reported once and the entries that link to it are not.

The rules above are the reader's version of
[`docs/superpowers/specs/2026-10-07-knowledge-base-layout-design.md`](../docs/superpowers/specs/2026-10-07-knowledge-base-layout-design.md);
when the schema changes, both change in the same commit.
