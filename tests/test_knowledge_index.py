"""Tests for scripts/knowledge_index.py, imported by path because it is not a package."""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
import tomllib
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "knowledge_index.py"
_spec = importlib.util.spec_from_file_location("knowledge_index", SCRIPT)
assert _spec is not None and _spec.loader is not None
ki = importlib.util.module_from_spec(_spec)
sys.modules["knowledge_index"] = ki
_spec.loader.exec_module(ki)

GOOD = """---
name: evidently
description: Open-source ML and LLM evaluation and monitoring; tests, LLM judges, tracing, scheduled evals
shelf: landscape
updated: 2026-10-07
sources:
  - url: https://docs.evidentlyai.com/llms.txt
    read: 2026-10-07
license: Apache-2.0
related: [landscape-overview]
---
# Evidently

Body.
"""


def write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_parse_entry_accepts_the_spec_example(tmp_path: Path) -> None:
    path = write(tmp_path, "knowledge/landscape/evidently.md", GOOD)
    entry = ki.parse_entry(path, tmp_path)
    assert entry.name == "evidently"
    assert entry.shelf == "landscape"
    assert entry.updated == date(2026, 10, 7)
    assert entry.sources == (ki.Source("https://docs.evidentlyai.com/llms.txt", date(2026, 10, 7)),)
    assert entry.related == ("landscape-overview",)
    assert entry.extra is None
    assert entry.license == "Apache-2.0"
    assert entry.body.startswith("# Evidently")


def violations(root: Path, rel: str, text: str) -> list[str]:
    path = write(root, rel, text)
    with pytest.raises(ki.KnowledgeError) as info:
        ki.parse_entry(path, root)
    return info.value.violations


@pytest.mark.parametrize(
    ("mutation", "fragment"),
    [
        (lambda s: s.replace("updated: 2026-10-07\n", ""), "updated: missing"),
        (lambda s: s.replace("name: evidently", "name: other"), "name: 'other' does not match filename stem 'evidently'"),
        (lambda s: s.replace("name: evidently", "name: Evidently"), "name: 'Evidently' is not kebab-case"),
        (lambda s: s.replace("shelf: landscape", "shelf: procedures"), "shelf: 'procedures' does not match directory 'landscape'"),
        (lambda s: s.replace("shelf: landscape", "shelf: notes"), "shelf: 'notes' is not one of methodology, procedures, landscape"),
        (lambda s: s.replace("scheduled evals\n", "scheduled evals.\n"), "description: ends with a period"),
        (lambda s: s.replace("description: Open", "description: |\n  Open\n  two lines\n  "), "description: must be one line"),
        (lambda s: s.replace("description: Open-source", "description: " + "x" * 161 + " Open-source"), "description: 255 characters, limit 160"),
        (lambda s: s.replace("updated: 2026-10-07", "updated: '2026-10-07'"), "updated: not an ISO date"),
        (lambda s: s.replace("updated: 2026-10-07", "updated: 7 Oct 2026"), "updated: not an ISO date"),
        (lambda s: s.replace("sources:\n  - url: https://docs.evidentlyai.com/llms.txt\n    read: 2026-10-07\n", "sources: []\n"), "sources: must list at least one source"),
        (lambda s: s.replace("    read: 2026-10-07\n", ""), "sources[0].read: missing"),
        (lambda s: s.replace("read: 2026-10-07", "read: 9999-12-31"), "sources[0].read: 9999-12-31 is later than the day of the run, "),
        (lambda s: s.replace("updated: 2026-10-07", "updated: 9999-12-31"), "updated: 9999-12-31 is later than the day of the run, "),
        (lambda s: s.replace("license: Apache-2.0\n", "license: 3\n"), "license: must be a string"),
        (lambda s: s.replace("related: [landscape-overview]\n", "related: landscape-overview\n"), "related: must be a list of names"),
        (lambda s: s.replace("license: Apache-2.0\n", "license: Apache-2.0\nfoo: bar\n"), "foo: unknown key"),
    ],
)
def test_parse_entry_rejects_schema_violations(tmp_path: Path, mutation, fragment: str) -> None:
    found = violations(tmp_path, "knowledge/landscape/evidently.md", mutation(GOOD))
    assert any(fragment in v for v in found), found


def test_parse_entry_reports_every_violation_in_one_file(tmp_path: Path) -> None:
    text = GOOD.replace("updated: 2026-10-07\n", "").replace("name: evidently", "name: other")
    found = violations(tmp_path, "knowledge/landscape/evidently.md", text)
    assert len(found) == 2


def test_parse_entry_rejects_missing_fence_and_bad_yaml(tmp_path: Path) -> None:
    assert violations(tmp_path, "knowledge/landscape/a.md", "# no frontmatter\n") == [
        "knowledge/landscape/a.md: no frontmatter block"
    ]
    assert violations(tmp_path, "knowledge/landscape/b.md", "---\nname: [\n---\nbody\n")[0].startswith(
        "knowledge/landscape/b.md: frontmatter is not valid YAML"
    )


def test_violation_messages_are_prefixed_with_the_relative_path(tmp_path: Path) -> None:
    found = violations(tmp_path, "knowledge/landscape/evidently.md", GOOD.replace("updated: 2026-10-07\n", ""))
    assert found == ["knowledge/landscape/evidently.md: updated: missing"]


RUN_DAY = date(2026, 12, 10)


def test_parse_entry_rejects_a_read_date_after_the_day_of_the_run(tmp_path: Path) -> None:
    path = write(tmp_path, "knowledge/landscape/evidently.md", GOOD.replace("read: 2026-10-07", "read: 2027-06-01"))
    with pytest.raises(ki.KnowledgeError) as info:
        ki.parse_entry(path, tmp_path, today=RUN_DAY)
    assert info.value.violations == [
        "knowledge/landscape/evidently.md: sources[0].read: 2027-06-01 is later than the day of the run, 2026-12-10 (UTC+14)"
    ]


def test_parse_entry_rejects_an_updated_date_after_the_day_of_the_run(tmp_path: Path) -> None:
    path = write(tmp_path, "knowledge/landscape/evidently.md", GOOD.replace("updated: 2026-10-07", "updated: 2026-12-11"))
    with pytest.raises(ki.KnowledgeError) as info:
        ki.parse_entry(path, tmp_path, today=RUN_DAY)
    assert info.value.violations == [
        "knowledge/landscape/evidently.md: updated: 2026-12-11 is later than the day of the run, 2026-12-10 (UTC+14)"
    ]


def test_parse_entry_accepts_dates_on_the_day_of_the_run(tmp_path: Path) -> None:
    path = write(tmp_path, "knowledge/landscape/evidently.md", GOOD.replace("2026-10-07", "2026-12-10"))
    entry = ki.parse_entry(path, tmp_path, today=RUN_DAY)
    assert entry.updated == RUN_DAY
    assert entry.sources[0].read == RUN_DAY


def test_day_of_run_is_the_day_in_the_time_zone_furthest_ahead() -> None:
    assert ki.day_of_run(datetime(2026, 12, 10, 9, 59, tzinfo=UTC)) == date(2026, 12, 10)
    assert ki.day_of_run(datetime(2026, 12, 10, 10, 0, tzinfo=UTC)) == date(2026, 12, 11)
    # Half past midnight on the 11th in Madrid is still the 10th in UTC.
    madrid = timezone(timedelta(hours=1))
    assert ki.day_of_run(datetime(2026, 12, 11, 0, 30, tzinfo=madrid)) == date(2026, 12, 11)


def with_corrections(notes: str, updated: str = "2026-12-02") -> str:
    """The spec example, last changed on `updated`, with `notes` under a Corrections heading."""
    return GOOD.replace("updated: 2026-10-07", f"updated: {updated}") + f"\n## Corrections\n\n{notes}"


def test_parse_entry_rejects_a_corrections_note_dated_after_updated(tmp_path: Path) -> None:
    notes = "2026-11-25: an older note.\n\n2026-12-04: the claim about tracing was wrong.\n"
    found = violations(tmp_path, "knowledge/landscape/evidently.md", with_corrections(notes))
    assert found == [
        "knowledge/landscape/evidently.md: updated: 2026-12-02 is earlier than the newest Corrections note, 2026-12-04"
    ]


def test_parse_entry_accepts_a_newest_corrections_note_dated_on_or_before_updated(tmp_path: Path) -> None:
    for notes in (
        "2026-11-25: an older note.\n\n2026-12-02: the note that moved the date.\n",
        "2026-11-25: the only note; a later change added none.\n",
        "None.\n",
    ):
        path = write(tmp_path, "knowledge/landscape/evidently.md", with_corrections(notes))
        assert ki.parse_entry(path, tmp_path).updated == date(2026, 12, 2)


def test_parse_entry_reads_note_dates_only_at_the_start_of_a_line_under_corrections(tmp_path: Path) -> None:
    text = GOOD.replace("updated: 2026-10-07", "updated: 2026-12-02").replace(
        "Body.\n",
        "2026-12-09: a dated line outside Corrections.\n\n"
        "## Corrections\n\n"
        "2026-12-02: the 2026-12-04 reading is named here, and\n"
        "2026-12-05 opens this line with no colon after it.\n"
        "See 2026-12-06: a date and a colon in the middle of a line.\n\n"
        "## Afterword\n\n"
        "2026-12-09: a dated line after the section ended.\n",
    )
    path = write(tmp_path, "knowledge/landscape/evidently.md", text)
    assert ki.parse_entry(path, tmp_path).updated == date(2026, 12, 2)


def test_parse_entry_counts_a_note_under_a_heading_nested_in_corrections(tmp_path: Path) -> None:
    notes = "### Second pass\n\n2026-12-04: found on a second read.\n"
    found = violations(tmp_path, "knowledge/landscape/evidently.md", with_corrections(notes))
    assert found == [
        "knowledge/landscape/evidently.md: updated: 2026-12-02 is earlier than the newest Corrections note, 2026-12-04"
    ]


def test_parse_entry_finds_corrections_under_a_heading_with_trailing_spaces(tmp_path: Path) -> None:
    text = with_corrections("2026-12-04: a later note.\n").replace("## Corrections\n", "## Corrections  \n")
    found = violations(tmp_path, "knowledge/landscape/evidently.md", text)
    assert found == [
        "knowledge/landscape/evidently.md: updated: 2026-12-02 is earlier than the newest Corrections note, 2026-12-04"
    ]


def test_parse_entry_rejects_a_corrections_note_whose_date_is_not_a_calendar_day(tmp_path: Path) -> None:
    found = violations(tmp_path, "knowledge/landscape/evidently.md", with_corrections("2026-11-31: a typo.\n"))
    assert found == ["knowledge/landscape/evidently.md: corrections: '2026-11-31' is not an ISO date"]


@pytest.mark.parametrize(
    ("line", "opening"),
    [
        ("- 2026-12-04: behind a list marker.", "- 2026-12-04:"),
        ("1. 2026-12-04: behind a number.", "1. 2026-12-04:"),
        ("1) 2026-12-04: behind a number with a bracket.", "1) 2026-12-04:"),
        ("+ 2026-12-04: behind a plus sign.", "+ 2026-12-04:"),
        ("_2026-12-04_: in underscores.", "_2026-12-04_:"),
        ("`2026-12-04`: in backticks.", "`2026-12-04`:"),
        ("**2026-12-04:** in bold.", "**2026-12-04:"),
        ("**2026-12-04**: in bold, with the colon outside.", "**2026-12-04**:"),
        ("  2026-12-04: indented.", "  2026-12-04:"),
        ("\t2026-12-04: behind a tab.", "\t2026-12-04:"),
        ("2026-12-04 : a space before the colon.", "2026-12-04 :"),
    ],
)
def test_parse_entry_rejects_a_corrections_line_that_wraps_its_date(tmp_path: Path, line: str, opening: str) -> None:
    # The date is later than `updated`, so a second violation would show it had been counted.
    found = violations(tmp_path, "knowledge/landscape/evidently.md", with_corrections(line + "\n"))
    wanted = f"corrections: a note opens its line with its date and a colon alone; found '{opening}'"
    assert found == [f"knowledge/landscape/evidently.md: {wanted}"]


@pytest.mark.parametrize(
    "line",
    [
        "2026-12-02: **bold after the colon** is part of the note.",
        "- a bullet that names the 2026-12-04 reading.",
        "- 2026-12-04 opens a bullet with no colon after it.",
        "- a bullet naming 2026-12-04: with a colon further in.",
        "  see 2026-12-04: an indented line with a date and a colon further in.",
        "2026-12-04 and 2026-12-05: two readings named before the colon.",
        "> 2026-12-04: a note quoted from another entry.",
    ],
)
def test_parse_entry_accepts_a_corrections_line_whose_marks_do_not_wrap_a_note_date(tmp_path: Path, line: str) -> None:
    path = write(tmp_path, "knowledge/landscape/evidently.md", with_corrections(line + "\n"))
    assert ki.parse_entry(path, tmp_path).updated == date(2026, 12, 2)


def test_parse_entry_reports_a_bad_note_date_beside_a_missing_updated(tmp_path: Path) -> None:
    text = with_corrections("2026-11-31: a typo.\n").replace("updated: 2026-12-02\n", "")
    found = violations(tmp_path, "knowledge/landscape/evidently.md", text)
    assert found == [
        "knowledge/landscape/evidently.md: updated: missing",
        "knowledge/landscape/evidently.md: corrections: '2026-11-31' is not an ISO date",
    ]


def entry_text(name: str, shelf: str, body: str = "Body.\n", **extra_keys: str) -> str:
    lines = [
        "---",
        f"name: {name}",
        f"description: About {name}",
        f"shelf: {shelf}",
        "updated: 2026-10-07",
        "sources:",
        "  - url: https://example.invalid/" + name,
        "    read: 2026-10-07",
    ]
    lines += [f"{k}: {v}" for k, v in extra_keys.items()]
    lines += ["---", f"# {name}", "", body]
    return "\n".join(lines)


def make_repo(tmp_path: Path, files: dict[str, str], pyproject: str = '[project]\nname = "x"\n') -> Path:
    write(tmp_path, "pyproject.toml", pyproject)
    write(tmp_path, "knowledge/README.md", "# rules\n")
    for rel, text in files.items():
        write(tmp_path, "knowledge/" + rel, text)
    return tmp_path


def test_load_tree_returns_entries_in_shelf_order_then_by_name(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "landscape/zeta.md": entry_text("zeta", "landscape"),
            "landscape/alpha.md": entry_text("alpha", "landscape"),
            "methodology/spine.md": entry_text("spine", "methodology"),
            "procedures/loop.md": entry_text("loop", "procedures"),
        },
    )
    assert [e.name for e in ki.load_tree(root)] == ["spine", "loop", "alpha", "zeta"]


def tree_violations(root: Path) -> list[str]:
    with pytest.raises(ki.KnowledgeError) as info:
        ki.load_tree(root)
    return info.value.violations


def test_load_tree_rejects_duplicate_names_across_shelves(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "landscape/same.md": entry_text("same", "landscape"),
            "procedures/same.md": entry_text("same", "procedures"),
        },
    )
    assert tree_violations(root) == [
        "knowledge/procedures/same.md: name: 'same' is also used by knowledge/landscape/same.md"
    ]


def test_load_tree_rejects_unknown_related_name(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"landscape/a.md": entry_text("a", "landscape", related="[ghost]")})
    assert tree_violations(root) == ["knowledge/landscape/a.md: related: no entry named 'ghost'"]


def test_load_tree_rejects_broken_relative_link_and_accepts_good_ones(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "landscape/a.md": entry_text(
                "a",
                "landscape",
                body="See [b](../procedures/b.md), [b again](../procedures/b.md#top), "
                "[site](https://example.invalid/), [anchor](#what-it-is), "
                "[missing](../procedures/c.md).\n",
            ),
            "procedures/b.md": entry_text("b", "procedures"),
        },
    )
    assert tree_violations(root) == [
        "knowledge/landscape/a.md: link: '../procedures/c.md' does not exist"
    ]


def test_load_tree_rejects_extra_absent_from_pyproject(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {"landscape/a.md": entry_text("a", "landscape", extra="evidently")},
        pyproject='[project]\nname = "x"\n[project.optional-dependencies]\nother = ["y"]\n',
    )
    assert tree_violations(root) == [
        "knowledge/landscape/a.md: extra: 'evidently' is not in [project.optional-dependencies]"
    ]


def test_load_tree_accepts_extra_present_in_pyproject(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {"landscape/a.md": entry_text("a", "landscape", extra="evidently")},
        pyproject='[project]\nname = "x"\n[project.optional-dependencies]\nevidently = ["evidently"]\n',
    )
    assert ki.load_tree(root)[0].extra == "evidently"


def test_load_tree_rejects_extra_outside_landscape(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {"procedures/a.md": entry_text("a", "procedures", extra="evidently")},
        pyproject='[project]\nname = "x"\n[project.optional-dependencies]\nevidently = ["evidently"]\n',
    )
    assert tree_violations(root) == ["knowledge/procedures/a.md: extra: only landscape entries may declare it"]


def test_load_tree_rejects_license_outside_landscape(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"procedures/a.md": entry_text("a", "procedures", license="MIT")})
    assert tree_violations(root) == ["knowledge/procedures/a.md: license: only landscape entries may declare it"]


def test_load_tree_ignores_dotfiles(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"landscape/a.md": entry_text("a", "landscape")})
    write(root, "knowledge/.DS_Store", "binary\n")
    write(root, "knowledge/landscape/.hidden", "hidden\n")
    assert [e.name for e in ki.load_tree(root)] == ["a"]


def test_load_tree_rejects_stray_paths(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"landscape/a.md": entry_text("a", "landscape")})
    write(root, "knowledge/notes.md", "stray\n")
    write(root, "knowledge/landscape/data.json", "{}")
    write(root, "knowledge/extra/x.md", entry_text("x", "extra"))
    assert tree_violations(root) == [
        "knowledge/extra: not a shelf; only methodology, procedures, landscape are allowed",
        "knowledge/landscape/data.json: not a Markdown file",
        "knowledge/notes.md: stray file; only README.md and shelf directories belong here",
    ]


def test_load_tree_collects_violations_from_several_files(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "landscape/a.md": entry_text("a", "landscape").replace("updated: 2026-10-07\n", ""),
            "landscape/b.md": entry_text("b", "landscape", related="[ghost]"),
        },
    )
    found = tree_violations(root)
    assert found == [
        "knowledge/landscape/a.md: updated: missing",
        "knowledge/landscape/b.md: related: no entry named 'ghost'",
    ]


def test_load_tree_resolves_related_against_an_entry_that_fails_validation(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "landscape/a.md": entry_text("a", "landscape").replace("About a", "About a."),
            "landscape/b.md": entry_text("b", "landscape", related="[a]"),
        },
    )
    assert tree_violations(root) == ["knowledge/landscape/a.md: description: ends with a period"]


def test_load_tree_fails_when_knowledge_dir_is_missing(tmp_path: Path) -> None:
    write(tmp_path, "pyproject.toml", '[project]\nname = "x"\n')
    assert tree_violations(tmp_path) == ["knowledge: directory does not exist"]


EXPECTED_INDEX = """# axial knowledge base

> Everything this repository has read about evaluating LLM applications, as one file
> per topic. Fetch a file by its path. Generated by scripts/knowledge_index.py; edit the
> files, not this index.

## methodology

- [spine](knowledge/methodology/spine.md): About spine (2026-10-07)

## procedures

- [loop](knowledge/procedures/loop.md): About loop (2026-10-07)

## landscape

- [alpha](knowledge/landscape/alpha.md): About alpha (2026-10-07)
- [zeta](knowledge/landscape/zeta.md): About zeta (2026-10-07)
"""


def three_shelf_repo(tmp_path: Path) -> Path:
    return make_repo(
        tmp_path,
        {
            "landscape/zeta.md": entry_text("zeta", "landscape"),
            "landscape/alpha.md": entry_text("alpha", "landscape"),
            "methodology/spine.md": entry_text("spine", "methodology"),
            "procedures/loop.md": entry_text("loop", "procedures"),
        },
    )


def test_render_index_matches_the_spec_format(tmp_path: Path) -> None:
    root = three_shelf_repo(tmp_path)
    assert ki.render_index(ki.load_tree(root)) == EXPECTED_INDEX


def test_render_index_omits_empty_shelves(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"landscape/alpha.md": entry_text("alpha", "landscape")})
    text = ki.render_index(ki.load_tree(root))
    assert "## methodology" not in text and "## procedures" not in text
    assert "## landscape" in text


def test_check_passes_when_index_matches(tmp_path: Path) -> None:
    root = three_shelf_repo(tmp_path)
    write(root, "llms.txt", EXPECTED_INDEX)
    assert ki.check(root) == []


def test_check_reports_a_stale_index(tmp_path: Path) -> None:
    root = three_shelf_repo(tmp_path)
    write(root, "llms.txt", EXPECTED_INDEX.replace("About zeta", "About zeta!"))
    assert ki.check(root) == ["llms.txt: stale; run scripts/knowledge_index.py"]


def test_check_reports_an_index_with_crlf_line_endings_as_stale(tmp_path: Path) -> None:
    root = three_shelf_repo(tmp_path)
    (root / "llms.txt").write_bytes(EXPECTED_INDEX.replace("\n", "\r\n").encode("utf-8"))
    assert ki.check(root) == ["llms.txt: stale; run scripts/knowledge_index.py"]


def test_check_reports_a_missing_index(tmp_path: Path) -> None:
    root = three_shelf_repo(tmp_path)
    assert ki.check(root) == ["llms.txt: missing; run scripts/knowledge_index.py"]


def test_check_reports_tree_violations_instead_of_index_state(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"landscape/a.md": entry_text("a", "landscape", related="[ghost]")})
    assert ki.check(root) == ["knowledge/landscape/a.md: related: no entry named 'ghost'"]


def test_write_index_writes_the_file_when_the_tree_is_valid(tmp_path: Path) -> None:
    root = three_shelf_repo(tmp_path)
    assert ki.write_index(root) == []
    assert (root / "llms.txt").read_text() == EXPECTED_INDEX


def test_write_index_leaves_the_file_alone_when_the_tree_is_broken(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"landscape/a.md": entry_text("a", "landscape", related="[ghost]")})
    write(root, "llms.txt", "old\n")
    assert ki.write_index(root) == ["knowledge/landscape/a.md: related: no entry named 'ghost'"]
    assert (root / "llms.txt").read_text() == "old\n"


def test_check_passes_the_day_of_the_run_down_to_every_entry(tmp_path: Path) -> None:
    root = three_shelf_repo(tmp_path)
    write(root, "llms.txt", EXPECTED_INDEX)
    assert ki.check(root, today=date(2026, 10, 7)) == []
    assert ki.check(root, today=date(2026, 10, 6)) == sorted(
        f"knowledge/{rel}.md: {key}: 2026-10-07 is later than the day of the run, 2026-10-06 (UTC+14)"
        for rel in ("landscape/alpha", "landscape/zeta", "methodology/spine", "procedures/loop")
        for key in ("sources[0].read", "updated")
    )


def test_write_index_refuses_a_date_after_the_day_of_the_run(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"landscape/a.md": entry_text("a", "landscape")})
    assert ki.write_index(root, today=date(2026, 10, 6)) == [
        "knowledge/landscape/a.md: sources[0].read: 2026-10-07 is later than the day of the run, 2026-10-06 (UTC+14)",
        "knowledge/landscape/a.md: updated: 2026-10-07 is later than the day of the run, 2026-10-06 (UTC+14)",
    ]
    assert not (root / "llms.txt").exists()


def test_main_check_exit_codes_and_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = three_shelf_repo(tmp_path)
    assert ki.main(["--check", "--root", str(root)]) == 1
    assert capsys.readouterr().out == "llms.txt: missing; run scripts/knowledge_index.py\n"
    assert ki.main(["--root", str(root)]) == 0
    assert ki.main(["--check", "--root", str(root)]) == 0
    assert capsys.readouterr().out == ""


def test_main_check_reads_the_clock_and_refuses_a_date_no_run_has_reached(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = three_shelf_repo(tmp_path)
    assert ki.main(["--root", str(root)]) == 0
    zeta = root / "knowledge/landscape/zeta.md"
    zeta.write_text(zeta.read_text().replace("read: 2026-10-07", "read: 9999-12-31"))
    assert ki.main(["--check", "--root", str(root)]) == 1
    assert capsys.readouterr().out.startswith(
        "knowledge/landscape/zeta.md: sources[0].read: 9999-12-31 is later than the day of the run, "
    )


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_the_repository_knowledge_tree_is_valid_and_indexed() -> None:
    assert ki.check(REPO_ROOT) == []


INLINE_METADATA_RE = re.compile(r"(?m)^# /// script$\s(?P<content>(^#(| .*)$\s)+)^# ///$")
DISTRIBUTION_OF = {"yaml": "pyyaml"}


def test_inline_script_metadata_names_every_third_party_import() -> None:
    """`uv run scripts/knowledge_index.py` installs only what the metadata block lists."""
    source = SCRIPT.read_text()
    block = INLINE_METADATA_RE.search(source)
    assert block is not None
    lines = block.group("content").splitlines()
    metadata = tomllib.loads("\n".join(line[2:] if line.startswith("# ") else line[1:] for line in lines))

    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module.split(".")[0])
    third_party = imported - sys.stdlib_module_names - {"__future__"}

    declared = {re.split(r"[<>=!~ \[;]", spec, maxsplit=1)[0].lower() for spec in metadata["dependencies"]}
    assert {DISTRIBUTION_OF[module] for module in third_party} == declared
    # tomllib entered the standard library in 3.11.
    assert metadata["requires-python"] == ">=3.11"
