"""The annotation page in a real browser: the shortcuts a person presses on it, what it says
about a missing critique, and what fits in the window."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from browser_helpers import ALT, CTRL, META, SHIFT, Page, open_page

from axial.analysis.annotate.app import create_app
from axial.core.reviews import Review, create_session, read_session, write_session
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
def annotating(
    tmp_path: Path, traces: list[Trace] | None = None, *, saved: list[Review] | None = None
) -> Iterator[tuple[Page, Store]]:
    """The page on a session over `traces`, with the reviews in `saved` already done."""
    store = Store(tmp_path)
    traces = traces or [Trace(trace_id=f"t{i}", input=f"in{i}", output=f"out{i}") for i in range(4)]
    store.write_traces(traces)
    create_session(store, traces, name="s1")
    if saved:
        done = {review.trace_id: review for review in saved}
        write_session(store, "s1", [done.get(r.trace_id, r) for r in read_session(store, "s1")])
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


def tab_to(page: Page, button: str) -> None:
    """The focus on a button, as the Tab key leaves it."""
    page.evaluate(f"document.querySelector({button!r}).focus()")


# A focused button takes Enter and Space as a click.
@pytest.mark.parametrize("key", ["Enter", " "], ids=["enter", "space"])
def test_a_focused_button_still_takes_enter_and_space(tmp_path: Path, key: str):
    with annotating(tmp_path) as (page, store):
        tab_to(page, "button.pass")
        page.press(key)
        shows(page, "t1", annotated=1)

        assert verdicts(store)[0] == "pass"


@pytest.mark.parametrize("key", ["Enter", " "], ids=["enter", "space"])
def test_a_held_key_on_a_focused_button_saves_one_story(tmp_path: Path, key: str):
    with annotating(tmp_path) as (page, _):
        tab_to(page, "button.pass")
        page.press(key, release=False)
        for _ in range(3):
            page.press(key, repeat=True, release=False)
        page.press(key, repeat=True)
        shows(page, "t1", annotated=1)

        assert page.evaluate("sent") == ["pass"]


@pytest.mark.parametrize("key", ["Enter", " "], ids=["enter", "space"])
@pytest.mark.parametrize("modifier", [META, CTRL, ALT], ids=["meta", "ctrl", "alt"])
def test_a_chord_on_a_focused_button_saves_nothing(tmp_path: Path, modifier: int, key: str):
    with annotating(tmp_path) as (page, _):
        tab_to(page, "button.pass")
        page.press(key, modifier)

        assert page.evaluate("sent") == []


@pytest.mark.parametrize("key", ["Enter", " "], ids=["enter", "space"])
def test_a_key_after_a_mouse_click_saves_no_second_story(tmp_path: Path, key: str):
    with annotating(tmp_path) as (page, _):
        page.click("button.pass")
        shows(page, "t1", annotated=1)
        page.press(key)

        assert page.evaluate("sent") == ["pass"]


def test_a_press_dragged_off_a_button_leaves_no_key_to_grade_with(tmp_path: Path):
    with annotating(tmp_path) as (page, _):
        page.mouse("mousePressed", page.centre("button.pass"))
        page.mouse("mouseReleased", page.centre("header"))
        page.press(" ")

        assert page.evaluate("sent") == []


def test_a_mouse_click_takes_the_focus_off_a_button_tabbed_to(tmp_path: Path):
    with annotating(tmp_path) as (page, _):
        tab_to(page, "button.pass")
        page.click("button:nth-of-type(4)")  # Next
        shows(page, "t1", annotated=0)
        page.press(" ")

        assert page.evaluate("sent") == []


def test_a_double_click_saves_one_story(tmp_path: Path):
    with annotating(tmp_path) as (page, _):
        page.click("button.pass")
        # A person's second click comes after the next story is already on screen.
        shows(page, "t1", annotated=1)
        page.click("button.pass", count=2)

        assert page.evaluate("sent") == ["pass"]


# Keeps each reply to a save until the test lets it through.
HOLD_REPLIES = """
const record = window.fetch;
window.fetch = (url, options) => {
  const reply = record(url, options);
  return options ? new Promise(done => window.answer = () => done(reply)) : reply;
};
"""


def test_a_second_verdict_before_the_first_is_answered_is_ignored(tmp_path: Path):
    with annotating(tmp_path) as (page, _):
        page.evaluate(HOLD_REPLIES)
        page.press("p")
        page.press("f")
        page.evaluate("answer()")
        shows(page, "t1", annotated=1)

        assert page.evaluate("sent") == ["pass"]


def test_a_save_that_never_got_through_does_not_block_the_next(tmp_path: Path):
    with annotating(tmp_path) as (page, store):
        page.evaluate("window.online = window.fetch")
        page.evaluate("window.fetch = () => Promise.reject(new TypeError('offline'))")
        page.press("f")
        page.evaluate("window.fetch = window.online")
        page.press("f")
        shows(page, "t1", annotated=1)

        assert verdicts(store)[0] == "fail"


def test_a_held_chord_saves_one_story(tmp_path: Path):
    with annotating(tmp_path) as (page, _):
        focus(page, "critique")
        page.press("Enter", META)
        shows(page, "t1", annotated=1)
        for _ in range(3):
            page.press("Enter", META, repeat=True)

        assert page.evaluate("sent") == ["fail"]


def warning(page: Page) -> str:
    """What the page shows about reviews with no critique, or "" when it shows nothing."""
    return page.evaluate(
        "(e => e?.checkVisibility() ? e.innerText : '')(document.getElementById('no-critique'))"
    )


def test_saving_without_a_critique_warns_and_lists_the_story(tmp_path: Path):
    with annotating(tmp_path) as (page, store):
        page.press("f")
        shows(page, "t1", annotated=1)

        assert "Story 1 was saved without a critique" in warning(page)
        assert "1 fail" in warning(page)
        assert verdicts(store)[0] == "fail"

        page.press("p")
        shows(page, "t2", annotated=2)
        assert "Story 2 was saved without a critique" in warning(page)
        assert "1 fail" in warning(page) and "2 pass" in warning(page)

        page.press("ArrowRight")
        assert "was saved" not in warning(page)
        assert "1 fail" in warning(page)


def test_saving_with_a_critique_shows_no_warning(tmp_path: Path):
    with annotating(tmp_path) as (page, _):
        page.evaluate("document.getElementById('critique').value = 'two stories fused'")
        page.press("f")
        shows(page, "t1", annotated=1)

        assert warning(page) == ""


def test_a_listed_story_can_be_reopened_and_given_its_critique(tmp_path: Path):
    with annotating(tmp_path) as (page, store):
        page.press("f")
        shows(page, "t1", annotated=1)

        page.evaluate("document.querySelector('#no-critique button').click()")
        shows(page, "t0", annotated=1)
        page.evaluate("document.getElementById('critique').value = 'two stories fused'")
        focus(page, "critique")
        page.press("Enter", META)
        shows(page, "t1", annotated=1)

        assert warning(page) == ""
        assert read_session(store, "s1")[0].critique == "two stories fused"


def test_a_session_opened_later_still_lists_what_has_no_critique(tmp_path: Path):
    saved = [Review(trace_id="t0", verdict="pass", critique=" ", status="done")]
    with annotating(tmp_path, saved=saved) as (page, _):
        assert "1 pass" in warning(page)
        assert "was saved" not in warning(page)


def long_stories(count: int) -> list[Trace]:
    """Stories whose input and output are both far taller than the window."""
    words = "the council argued about the harbour budget again " * 2500
    return [
        Trace(trace_id=f"t{i}", input=f"{words}\nLAST LINE {i}", output="a claim\n" * 200)
        for i in range(count)
    ]


def in_view(page: Page, selector: str) -> bool:
    """Whether all of the element is on screen."""
    return page.evaluate(
        f"(r => r.height > 0 && r.top >= 0 && r.bottom <= innerHeight)"
        f"(document.querySelector({selector!r}).getBoundingClientRect())"
    )


WORK = ["#output-pane", "#open_code", "#critique", "button.pass", "button.fail"]


@pytest.mark.parametrize("unexplained", [0, 70], ids=["no-warning", "long-warning"])
def test_the_output_and_the_form_fit_beside_a_long_input(tmp_path: Path, unexplained: int):
    stories = long_stories(1) + [
        Trace(trace_id=f"u{i}", input="in", output="out") for i in range(unexplained)
    ]
    saved = [Review(trace_id=f"u{i}", verdict="fail", status="done") for i in range(unexplained)]
    with annotating(tmp_path, stories, saved=saved) as (page, _):
        assert [selector for selector in WORK if not in_view(page, selector)] == []
        assert page.evaluate("scrollY") == 0


def test_the_whole_of_a_long_input_can_be_searched_and_read(tmp_path: Path):
    stories = long_stories(1)
    with annotating(tmp_path, stories) as (page, _):
        assert page.evaluate("document.getElementById('input').textContent") == stories[0].input
        assert page.evaluate("find('LAST LINE 0')")
        # The browser's find bar scrolls to its match by itself; `find` only selects it.
        page.evaluate("document.getElementById('input-pane').scrollTop = 1e9")

        found = "getSelection().getRangeAt(0).getBoundingClientRect()"
        assert page.evaluate(f"(r => r.top >= 0 && r.bottom <= innerHeight)({found})")
        assert page.evaluate("scrollY") == 0
        assert [selector for selector in WORK if not in_view(page, selector)] == []


def test_the_next_story_starts_at_the_top(tmp_path: Path):
    with annotating(tmp_path, long_stories(2)) as (page, _):
        for text in ("input", "output"):
            page.evaluate(f"document.getElementById({text!r}).scrollIntoView(false)")
        page.press("f")
        shows(page, "t1", annotated=1)

        assert in_view(page, "#input-pane h3")
        for pane in ("input-pane", "output-pane"):
            assert page.evaluate(f"document.getElementById({pane!r}).scrollTop") == 0


def test_a_narrow_window_stacks_the_panes_and_caps_the_input(tmp_path: Path):
    with annotating(tmp_path, long_stories(1)) as (page, _):
        page.command(
            "Emulation.setDeviceMetricsOverride",
            width=700,
            height=800,
            deviceScaleFactor=1,
            mobile=False,
        )
        def box(pane: str) -> dict[str, float]:
            return page.evaluate(f"document.getElementById({pane!r}).getBoundingClientRect().toJSON()")

        assert box("input-pane")["height"] <= 400
        assert box("output-pane")["top"] < 800
