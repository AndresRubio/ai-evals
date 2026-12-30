from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from axial.analysis.annotate.app import create_app
from axial.analysis.dataset import check_labels, labels_from_reviews
from axial.core.reviews import create_session, read_session
from axial.core.store import Store
from axial.core.traces import Trace
from axial.errors import InvariantViolation


def build(tmp_path: Path) -> tuple[Store, TestClient]:
    store = Store(tmp_path)
    traces = [Trace(trace_id=f"t{i}", input=f"in{i}", output=f"out{i}") for i in range(3)]
    store.write_traces(traces)
    create_session(store, traces, name="s1")
    return store, TestClient(create_app(store, "s1", "andres"))


def test_index_serves_the_page(tmp_path: Path):
    _, client = build(tmp_path)
    response = client.get("/")
    assert response.status_code == 200
    assert "axial" in response.text.lower()


def test_session_endpoint_returns_traces_and_progress(tmp_path: Path):
    _, client = build(tmp_path)
    payload = client.get("/api/session").json()
    assert payload["total"] == 3
    assert payload["done"] == 0
    assert payload["items"][0]["input"] == "in0"


def test_posting_a_review_persists_it(tmp_path: Path):
    store, client = build(tmp_path)
    response = client.post(
        "/api/review/t1",
        json={"open_code": "merged two stories", "verdict": "fail", "critique": "both in one"},
    )
    assert response.status_code == 200
    saved = {r.trace_id: r for r in read_session(store, "s1")}["t1"]
    assert saved.open_code == "merged two stories"
    assert saved.verdict == "fail"
    assert saved.annotator == "andres"
    assert saved.status == "done"


def test_progress_reflects_completed_reviews(tmp_path: Path):
    _, client = build(tmp_path)
    client.post("/api/review/t0", json={"open_code": "x", "verdict": "pass", "critique": "fine"})
    assert client.get("/api/session").json()["done"] == 1


def test_posting_an_unknown_trace_is_a_404(tmp_path: Path):
    _, client = build(tmp_path)
    response = client.post("/api/review/nope", json={"open_code": "x", "verdict": "pass"})
    assert response.status_code == 404


def test_an_invalid_verdict_is_rejected(tmp_path: Path):
    _, client = build(tmp_path)
    response = client.post("/api/review/t0", json={"open_code": "x", "verdict": "maybe"})
    assert response.status_code == 422


def test_an_omitted_verdict_is_rejected(tmp_path: Path):
    _, client = build(tmp_path)
    response = client.post("/api/review/t0", json={"open_code": "x"})
    assert response.status_code == 422


def test_posting_an_unknown_trace_writes_nothing(tmp_path: Path):
    store, client = build(tmp_path)
    before = read_session(store, "s1")
    response = client.post("/api/review/nope", json={"open_code": "x", "verdict": "pass"})
    assert response.status_code == 404
    assert read_session(store, "s1") == before


def test_annotator_cannot_be_set_by_the_client(tmp_path: Path):
    store, client = build(tmp_path)
    response = client.post(
        "/api/review/t0",
        json={"open_code": "x", "verdict": "pass", "critique": "fine", "annotator": "someone-else"},
    )
    assert response.status_code == 200
    saved = {r.trace_id: r for r in read_session(store, "s1")}["t0"]
    assert saved.annotator == "andres"


def test_session_marks_an_item_whose_trace_is_missing_from_the_store(tmp_path: Path):
    store = Store(tmp_path)
    traces = [Trace(trace_id=f"t{i}", input=f"in{i}", output=f"out{i}") for i in range(3)]
    store.write_traces(traces)
    create_session(store, traces, name="s1")
    # Drop t1's trace from the store after the session was created, so its review
    # can no longer be resolved against a trace.
    store.write_traces([t for t in traces if t.trace_id != "t1"])
    client = TestClient(create_app(store, "s1", "andres"))

    payload = client.get("/api/session").json()

    by_id = {item["trace_id"]: item for item in payload["items"]}
    assert by_id["t1"]["missing"] is True
    assert by_id["t1"]["input"] == ""
    assert by_id["t1"]["output"] == ""
    assert by_id["t0"]["missing"] is False
    assert by_id["t2"]["missing"] is False


def test_the_chords_are_documented_in_the_visible_hint(tmp_path: Path):
    _, client = build(tmp_path)
    html = client.get("/").text

    # What they do is tested in a browser, in test_annotate_page.py.
    assert "⌘/Ctrl+Enter" in html
    assert "⌘/Ctrl+Shift+Enter" in html


@pytest.mark.parametrize("critique", ["", "  \n\t", "\x1c"])
def test_a_save_with_no_critique_is_kept_and_flagged(tmp_path: Path, critique: str):
    store, client = build(tmp_path)
    reply = client.post("/api/review/t0", json={"verdict": "fail", "critique": critique})

    assert reply.json()["needs_critique"] is True
    review = read_session(store, "s1")[0]
    assert (review.verdict, review.status) == ("fail", "done")
    # The flag is for what `label-from-reviews` will refuse.
    with pytest.raises(InvariantViolation, match="empty critique"):
        check_labels(labels_from_reviews([review])[0])


def test_a_save_with_a_critique_is_not_flagged(tmp_path: Path):
    store, client = build(tmp_path)
    reply = client.post("/api/review/t0", json={"verdict": "pass", "critique": " . "})

    assert reply.json()["needs_critique"] is False
    check_labels(labels_from_reviews(read_session(store, "s1")[:1])[0])


def test_the_session_flags_only_the_saved_reviews_with_no_critique(tmp_path: Path):
    _, client = build(tmp_path)
    client.post("/api/review/t0", json={"verdict": "fail"})
    client.post("/api/review/t1", json={"verdict": "pass", "critique": "one story"})

    items = client.get("/api/session").json()["items"]

    assert [item["needs_critique"] for item in items] == [True, False, False]
