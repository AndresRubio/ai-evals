"""The annotation page in a real browser: the shortcuts a person presses on it."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from browser_helpers import ALT, CTRL, META, SHIFT, Page, open_page

from axial.analysis.annotate.app import create_app
from axial.core.reviews import create_session, read_session
from axial.core.store import Store
from axial.core.traces import Trace

# Records each verdict the page sends, at the moment it sends it.
RECORD_SENDS = """
window.sent = [];
const send = window.fetch;
window.fetch = (url, options) => {
  if (options) sent.push(JSON.parse(options.body).verdict);
  return send(url, options);
};
"""


@contextmanager
def annotating(tmp_path: Path, traces: list[Trace] | None = None) -> Iterator[tuple[Page, Store]]:
    store = Store(tmp_path)
    traces = traces or [Trace(trace_id=f"t{i}", input=f"in{i}", output=f"out{i}") for i in range(4)]
    store.write_traces(traces)
    create_session(store, traces, name="s1")
    with open_page(create_app(store, "s1", "andres"), tmp_path / "chrome") as page:
        page.evaluate(RECORD_SENDS)
        yield page, store


def verdicts(store: Store) -> list[str | None]:
    return [review.verdict for review in read_session(store, "s1")]


def shows(page: Page, trace_id: str, annotated: int) -> None:
    progress = "document.getElementById('progress').textContent"
    page.wait_for(
        f"{progress}.startsWith('{trace_id} ') && {progress}.includes(' {annotated} annotated')"
    )


def focus(page: Page, element: str) -> None:
    page.evaluate(f"document.getElementById({element!r}).focus()")


@pytest.mark.parametrize("modifier", [META, CTRL, ALT], ids=["meta", "ctrl", "alt"])
def test_a_verdict_key_held_with_a_modifier_saves_nothing(tmp_path: Path, modifier: int):
    with annotating(tmp_path) as (page, store):
        page.press("f", modifier)
        page.press("p", modifier)

        assert page.evaluate("sent") == []
        assert verdicts(store) == [None] * 4


@pytest.mark.parametrize("modifier", [META, CTRL, ALT], ids=["meta", "ctrl", "alt"])
def test_an_arrow_held_with_a_modifier_stays_on_the_story(tmp_path: Path, modifier: int):
    with annotating(tmp_path) as (page, _):
        page.press("ArrowRight", modifier)

        shows(page, "t0", annotated=0)


def test_plain_keys_still_save_and_navigate(tmp_path: Path):
    with annotating(tmp_path) as (page, store):
        page.press("f")
        shows(page, "t1", annotated=1)
        page.press("p")
        shows(page, "t2", annotated=2)
        page.press("ArrowLeft")
        shows(page, "t1", annotated=2)
        page.press("ArrowRight")
        shows(page, "t2", annotated=2)

        assert verdicts(store) == ["fail", "pass", None, None]


@pytest.mark.parametrize("field", ["open_code", "critique"])
def test_typing_in_a_text_box_saves_nothing_and_stays(tmp_path: Path, field: str):
    with annotating(tmp_path) as (page, _):
        focus(page, field)
        for key in ("p", "f", "ArrowLeft", "ArrowRight", "Enter"):
            page.press(key)
        page.press("Enter", SHIFT)

        assert page.evaluate("sent") == []
        shows(page, "t0", annotated=0)


@pytest.mark.parametrize("key", ["f", "p"])
def test_a_held_verdict_key_saves_one_story(tmp_path: Path, key: str):
    with annotating(tmp_path) as (page, _):
        page.press(key)
        shows(page, "t1", annotated=1)
        for _ in range(3):
            page.press(key, repeat=True)

        assert len(page.evaluate("sent")) == 1


def test_a_held_arrow_keeps_navigating(tmp_path: Path):
    with annotating(tmp_path) as (page, _):
        page.press("ArrowRight")
        page.press("ArrowRight", repeat=True)

        shows(page, "t2", annotated=0)


@pytest.mark.parametrize("field", ["open_code", "critique"])
@pytest.mark.parametrize(
    ("modifiers", "verdict"),
    [(META, "fail"), (CTRL, "fail"), (META | SHIFT, "pass"), (CTRL | SHIFT, "pass")],
    ids=["meta", "ctrl", "meta-shift", "ctrl-shift"],
)
def test_the_chords_in_a_text_box_still_save(
    tmp_path: Path, field: str, modifiers: int, verdict: str
):
    with annotating(tmp_path) as (page, store):
        focus(page, field)
        page.press("Enter", modifiers)
        shows(page, "t1", annotated=1)

        assert verdicts(store)[0] == verdict


def test_a_held_chord_saves_one_story(tmp_path: Path):
    with annotating(tmp_path) as (page, _):
        focus(page, "critique")
        page.press("Enter", META)
        shows(page, "t1", annotated=1)
        for _ in range(3):
            page.press("Enter", META, repeat=True)

        assert page.evaluate("sent") == ["fail"]
