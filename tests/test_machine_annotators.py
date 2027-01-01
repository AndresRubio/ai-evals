"""`machine_annotators`: a project that accepts a named model's labels as ground truth.

Every name and label here is made up. The commands run through the CLI on a promoted
judge with 26 dev and 100 test labels, some of them imported under a listed model's name.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Collection, Iterable
from pathlib import Path

import pytest
from cli_helpers import plain_output
from measure_helpers import MEASURE_MODE, build_promoted_judge, fake_judge_builder, write_batch
from promotion_helpers import stamp_run
from typer.testing import CliRunner, Result

from axial import cli
from axial.analysis.dataset import Label, add_labels, read_labels
from axial.core.config import load_config
from axial.core.reviews import create_session, read_session, write_session
from axial.core.store import Store
from axial.core.traces import Trace
from axial.errors import AxialError
from axial.judge.alignment import write_alignment
from axial.stats.align import align

MODEL = "acme-sonnet-9"
# Nothing in this name looks like a model to the name check.
UNFAMILIAR = "kestrel-2"
LISTED = f'machine_annotators = ["{MODEL}", "{UNFAMILIAR}"]\n'

runner = CliRunner()


def axial(repo: Path, *args: str) -> Result:
    result = runner.invoke(cli.app, [*args, "--repo", str(repo)])
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    return result


def configure(repo: Path, text: str) -> None:
    path = Store(repo).config_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def label_row(trace_id: str, label: bool, annotator: str) -> dict[str, object]:
    return {
        "trace_id": trace_id, "label": label, "critique": "made up", "annotator": annotator,
        "ts": "2026-01-01T00:00:00+00:00",
    }


def import_rows(repo: Path, rows: Iterable[dict[str, object]], *more: str) -> Result:
    path = repo / "labels-to-import.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return axial(repo, "label-import", MEASURE_MODE, "--path", str(path), *more)


def annotators(repo: Path) -> dict[str, str]:
    return {lbl.trace_id: lbl.annotator for lbl in read_labels(Store(repo), MEASURE_MODE)}


def labels_file(repo: Path) -> Path:
    return Store(repo).dataset_dir(MEASURE_MODE) / "labels.jsonl"


def drop_label(repo: Path, trace_id: str) -> None:
    """Take one row out of labels.jsonl, as an edit by hand does."""
    kept = [x for x in read_labels(Store(repo), MEASURE_MODE) if x.trace_id != trace_id]
    Store(repo).write_jsonl(labels_file(repo), [x.model_dump() for x in kept])


# --- the setting --------------------------------------------------------------------


def test_the_setting_is_a_list_of_names_and_empty_by_default(tmp_path: Path):
    assert load_config(Store(tmp_path)).machine_annotators == ()
    configure(tmp_path, LISTED)
    assert load_config(Store(tmp_path)).machine_annotators == (MODEL, UNFAMILIAR)


@pytest.mark.parametrize("value", [f'"{MODEL}"', "[1]", '[""]', '[" padded "]', "true"])
def test_a_setting_that_is_not_a_list_of_names_is_refused(tmp_path: Path, value: str):
    configure(tmp_path, f"machine_annotators = {value}\n")
    with pytest.raises(AxialError, match="machine_annotators must be a list of annotator names"):
        load_config(Store(tmp_path))


# --- recording labels ---------------------------------------------------------------


def test_a_listed_models_labels_are_recorded_and_counted_as_a_models(tmp_path: Path):
    configure(tmp_path, LISTED)
    result = import_rows(
        tmp_path,
        [label_row("a", True, MODEL), label_row("b", False, MODEL), label_row("c", True, "maria")],
    )
    assert result.exit_code == 0, result.output
    assert annotators(tmp_path) == {"a": MODEL, "b": MODEL, "c": "maria"}
    assert (
        f"3 labels recorded for {MEASURE_MODE}; 2 of 3 labels made by a model ({MODEL}), "
        "1 by a person" in plain_output(result)
    )


def test_two_models_are_counted_apart(tmp_path: Path):
    configure(tmp_path, LISTED)
    result = import_rows(
        tmp_path,
        [label_row("a", True, MODEL), label_row("b", False, MODEL), label_row("c", True, UNFAMILIAR)],
    )
    assert (
        f"3 of 3 labels made by models ({MODEL}: 2, {UNFAMILIAR}: 1)" in plain_output(result)
    )
    assert "by a person" not in plain_output(result)


@pytest.mark.parametrize("config", ["", "machine_annotators = []\n"])
def test_an_unlisted_model_is_refused_and_told_the_setting(tmp_path: Path, config: str):
    configure(tmp_path, config)
    result = import_rows(tmp_path, [label_row("c", True, "maria"), label_row("a", True, MODEL)])
    assert result.exit_code == 1
    assert (
        f"annotator '{MODEL}' looks like a model, not a human. Ground-truth labels must be human"
        in result.output
    )
    assert "`machine_annotators` in .axial/config.toml" in result.output
    assert not labels_file(tmp_path).exists()


def test_a_listed_name_admits_no_other_model(tmp_path: Path):
    configure(tmp_path, LISTED)
    result = import_rows(tmp_path, [label_row("a", True, "acme-opus-9")])
    assert result.exit_code == 1
    assert "annotator 'acme-opus-9' looks like a model" in result.output
    assert not labels_file(tmp_path).exists()


def test_a_listed_name_in_another_case_is_refused_rather_than_counted_as_a_person(tmp_path: Path):
    configure(tmp_path, LISTED)
    result = import_rows(tmp_path, [label_row("a", True, UNFAMILIAR.upper())])
    assert result.exit_code == 1
    assert f"differs only in case from {UNFAMILIAR!r}" in result.output
    assert not labels_file(tmp_path).exists()


def test_a_listed_models_label_still_needs_a_critique(tmp_path: Path):
    configure(tmp_path, LISTED)
    result = import_rows(tmp_path, [{**label_row("a", True, MODEL), "critique": " "}])
    assert result.exit_code == 1
    assert "empty critique" in result.output


def test_a_listed_models_reviews_become_labels(tmp_path: Path):
    configure(tmp_path, LISTED)
    store = Store(tmp_path)
    create_session(store, [Trace(trace_id="a", input="in", output="out")], name="pass-1")
    reviews = read_session(store, "pass-1")
    for review in reviews:
        review.verdict, review.critique = "fail", "made up"
        review.annotator, review.status = MODEL, "done"
    write_session(store, "pass-1", reviews)

    result = axial(tmp_path, "label-from-reviews", MEASURE_MODE, "pass-1")

    assert result.exit_code == 0, result.output
    assert f"1 of 1 labels made by a model ({MODEL})" in plain_output(result)


# --- a person and a model on the same trace -----------------------------------------


def test_a_persons_label_replaces_a_models(tmp_path: Path):
    configure(tmp_path, LISTED)
    import_rows(tmp_path, [label_row("a", True, MODEL), label_row("b", True, MODEL)])
    result = import_rows(tmp_path, [label_row("a", False, "maria")])
    assert result.exit_code == 0, result.output
    assert annotators(tmp_path) == {"a": "maria", "b": MODEL}


def test_a_models_label_never_replaces_a_persons_and_the_import_says_so(tmp_path: Path):
    configure(tmp_path, LISTED)
    import_rows(tmp_path, [label_row("a", False, "maria")])
    result = import_rows(tmp_path, [label_row("a", True, MODEL), label_row("b", True, MODEL)])
    assert result.exit_code == 0, result.output
    kept = {lbl.trace_id: (lbl.label, lbl.annotator) for lbl in read_labels(Store(tmp_path), MEASURE_MODE)}
    assert kept == {"a": (False, "maria"), "b": (True, MODEL)}
    assert f"1 labels recorded for {MEASURE_MODE}" in plain_output(result)
    assert "1 label(s) made by a model were not recorded" in plain_output(result)


@pytest.mark.parametrize("order", [(MODEL, "maria"), ("maria", MODEL)])
def test_a_persons_label_wins_inside_one_file_whichever_comes_first(
    tmp_path: Path, order: tuple[str, str]
):
    configure(tmp_path, LISTED)
    result = import_rows(tmp_path, [label_row("a", name == MODEL, name) for name in order])
    assert result.exit_code == 0, result.output
    assert annotators(tmp_path) == {"a": "maria"}
    assert f"1 labels recorded for {MEASURE_MODE}; 1 label(s) made by a model" in plain_output(result)
    assert "labels made by a model" not in plain_output(result)


def test_a_trace_labelled_twice_by_a_model_is_counted_once(tmp_path: Path):
    configure(tmp_path, LISTED)
    result = import_rows(tmp_path, [label_row("a", True, MODEL), label_row("a", False, MODEL)])
    assert f"1 of 1 labels made by a model ({MODEL})" in plain_output(result)


def test_add_labels_itself_keeps_a_persons_label(tmp_path: Path):
    store = Store(tmp_path)
    add_labels(store, "m", [Label.model_validate(label_row("a", False, "maria"))])
    add_labels(store, "m", [Label.model_validate(label_row("a", True, MODEL))], [MODEL])
    assert [(x.label, x.annotator) for x in read_labels(store, "m")] == [(False, "maria")]


# --- every number says who made the labels ------------------------------------------

# Dev ids are dev-00 to dev-25. On test, test-000 to test-029 are failures.
DEV_BY_MODEL = [f"dev-{i:02d}" for i in range(26)]
TEST_BY_MODEL = [f"test-{i:03d}" for i in range(60)]
DEV_LINE = f"dev: 26 of 26 labels made by a model ({MODEL})"
TEST_LINE = f"test: 60 of 100 labels made by a model ({MODEL}), 40 by a person"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A promoted judge whose dev labels and 60 of 100 test labels a listed model made,
    imported and promoted through the CLI."""
    store = Store(tmp_path)
    build_promoted_judge(store)
    monkeypatch.setattr(cli, "build_judge_model", fake_judge_builder())
    configure(tmp_path, LISTED)
    label_again(tmp_path, [*DEV_BY_MODEL, *TEST_BY_MODEL])
    return tmp_path


def label_again(repo: Path, by_model: Collection[str]) -> None:
    """Drop the labels, import the same values again with `by_model` under the model's name
    and the rest under a person's, and promote."""
    rows = [
        label_row(lbl.trace_id, lbl.label, MODEL if lbl.trace_id in by_model else "maria")
        for lbl in read_labels(Store(repo), MEASURE_MODE)
    ]
    labels_file(repo).unlink()
    assert import_rows(repo, rows).exit_code == 0
    assert axial(repo, "promote", MEASURE_MODE, "1").exit_code == 0


def by_a_person(repo: Path) -> None:
    """Make every label one person's, with no model listed."""
    configure(repo, "")
    label_again(repo, [])


def judge_fails_dev_01(repo: Path) -> None:
    """Make the judge disagree with the label of dev-01, which is a pass."""
    store = Store(repo)
    path = store.judge_dir(MEASURE_MODE, 1) / "verdicts.jsonl"
    store.write_jsonl(
        path,
        [
            {**r, "verdict": True} if r["trace_id"] == "dev-01" else r
            for r in store._read_jsonl(path)
        ],
    )


def dev_01_heading(repo: Path) -> str:
    """The line of alignment.md that says whose label the judge disagreed with."""
    assert axial(repo, "align", MEASURE_MODE, "1").exit_code == 0
    text = (Store(repo).judge_dir(MEASURE_MODE, 1) / "alignment.md").read_text()
    [line] = [x for x in text.splitlines() if x.startswith("**") and "(annotator" in x]
    return line


def run_measure(repo: Path, name: str = "week-1") -> Result:
    batch = write_batch(repo / f"{name}.jsonl", ["BAD"] * 5 + ["GOOD"] * 95)
    return axial(
        repo, "measure", MEASURE_MODE, "--version", "1", "--traces", str(batch), "--name", name
    )


def measure_then_gate(repo: Path) -> Result:
    assert run_measure(repo).exit_code == 0
    return axial(repo, "gate", MEASURE_MODE, "--batch", "week-1")


def lowered_bar(repo: Path) -> Result:
    """Promote against a bar no judge clears, so the refusal prints the rates."""
    path = Store(repo).config_path
    path.write_text(path.read_text() + "[thresholds]\nmin_tpr = 0.99\n")
    result = axial(repo, "promote", MEASURE_MODE, "1")
    assert result.exit_code == 1
    assert "below the bar" in result.output
    return result


COMMANDS: dict[str, Callable[[Path], Result]] = {
    "align": lambda repo: axial(repo, "align", MEASURE_MODE, "1"),
    "promote": lambda repo: axial(repo, "promote", MEASURE_MODE, "1"),
    "promote-refused": lowered_bar,
    "measure": run_measure,
    "gate-version": lambda repo: axial(repo, "gate", MEASURE_MODE, "--version", "1"),
    "gate-batch": measure_then_gate,
}


@pytest.mark.parametrize("command", COMMANDS)
def test_a_command_says_how_many_labels_a_model_made(project: Path, command: str):
    output = plain_output(COMMANDS[command](project))
    assert DEV_LINE in output
    assert TEST_LINE in output


def test_a_refusal_over_a_missing_label_does_not_ask_for_a_persons(project: Path):
    store = Store(project)
    path = store.judge_dir(MEASURE_MODE, 1) / "verdicts.jsonl"
    store.write_jsonl(path, [{k: v for k, v in r.items() if k != "truth"} for r in store._read_jsonl(path)])
    for command in ("align", "promote"):
        result = axial(project, command, MEASURE_MODE, "1")
        assert result.exit_code == 1
        assert "have no label" in result.output
        assert "human" not in result.output
    (store.judge_dir(MEASURE_MODE, 1) / "PROMOTED").unlink()
    result = COMMANDS["gate-version"](project)
    assert "has not been promoted" in result.output
    assert "human" not in result.output


@pytest.mark.parametrize("command", COMMANDS)
def test_a_command_says_nothing_new_when_people_made_every_label(project: Path, command: str):
    by_a_person(project)
    output = plain_output(COMMANDS[command](project))
    assert "made by" not in output
    marker = (Store(project).judge_dir(MEASURE_MODE, 1) / "PROMOTED").read_text()
    assert "label_sources" not in marker


def test_split_says_who_made_each_split_and_keeps_its_json_apart(tmp_path: Path):
    configure(tmp_path, LISTED)
    import_rows(tmp_path, [label_row(f"t{i:02d}", i % 2 == 0, MODEL) for i in range(60)])
    result = axial(tmp_path, "split", MEASURE_MODE)
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    for name in ("train", "dev", "test"):
        size = report[name]["fail"] + report[name]["pass"]
        assert f"{name}: {size} of {size} labels made by a model ({MODEL})" in result.stderr


def test_checks_says_who_made_the_labels_its_slices_are_scored_on(project: Path):
    # Only 80 test traces carry the key: the 60 a model labelled and 20 a person did.
    store = Store(project)
    sliced = {f"test-{i:03d}" for i in range(80)} | set(DEV_BY_MODEL)
    store.write_traces(
        [
            t.model_copy(update={"metadata": {"lang": "es"}}) if t.trace_id in sliced else t
            for t in store.read_traces()
        ]
    )
    output = plain_output(axial(project, "checks", MEASURE_MODE, "1", "--slice-by", "lang"))
    assert "lang=es: n=80" in output
    assert f"test: 60 of 80 labels made by a model ({MODEL}), 20 by a person" in output
    assert "dev:" not in output
    assert "made by" not in plain_output(axial(project, "checks", MEASURE_MODE, "1"))


def test_tune_threshold_says_who_made_the_dev_labels(tmp_path: Path):
    from test_cli import _SEPARABLE, _seed_jev_judge

    store = Store(tmp_path)
    _seed_jev_judge(store, _SEPARABLE)
    configure(tmp_path, LISTED)
    dev = [
        row for row in store._read_jsonl(store.judge_dir("m", 1) / "verdicts.jsonl")
        if row["split"] == "dev"
    ]
    path = tmp_path / "labels-to-import.jsonl"
    path.write_text(
        "".join(json.dumps(label_row(r["trace_id"], r["truth"], MODEL)) + "\n" for r in dev)
    )
    store_labels = store.dataset_dir("m") / "labels.jsonl"
    store_labels.unlink(missing_ok=True)
    assert axial(tmp_path, "label-import", "m", "--path", str(path)).exit_code == 0

    result = axial(tmp_path, "tune-threshold", "m", "1")

    assert result.exit_code == 0, result.output
    assert f"dev: {len(dev)} of {len(dev)} labels made by a model ({MODEL})" in plain_output(result)
    assert "test:" not in plain_output(result)


def test_the_alignment_report_never_calls_a_models_label_human(project: Path):
    assert axial(project, "align", MEASURE_MODE, "1").exit_code == 0
    directory = Store(project).judge_dir(MEASURE_MODE, 1)
    text = (directory / "alignment.md").read_text()
    assert DEV_LINE in text
    assert TEST_LINE in text
    assert "human" not in text.lower()
    assert json.loads((directory / "alignment.json").read_text())["label_sources"] == {
        "dev": {"total": 26, "by_model": {MODEL: 26}, "unknown": 0},
        "test": {"total": 100, "by_model": {MODEL: 60}, "unknown": 0},
    }


def test_a_disagreement_names_whose_label_it_was(project: Path):
    # A wrong verdict on one trace of each kind of labeller.
    store = Store(project)
    assert import_rows(project, [label_row("dev-03", False, "maria")]).exit_code == 0
    path = store.judge_dir(MEASURE_MODE, 1) / "verdicts.jsonl"
    store.write_jsonl(
        path,
        [
            {**r, "verdict": not r["verdict"]} if r["trace_id"] in ("dev-01", "dev-03") else r
            for r in store._read_jsonl(path)
        ],
    )
    assert axial(project, "align", MEASURE_MODE, "1").exit_code == 0
    text = (store.judge_dir(MEASURE_MODE, 1) / "alignment.md").read_text()
    assert f"**Model label** (annotator `{MODEL}`): made up" in text
    assert "**Human** (annotator `maria`): made up" in text


def test_a_person_confirming_a_label_is_counted_once_the_judge_is_promoted_again(project: Path):
    assert import_rows(project, [label_row("test-000", True, "maria")]).exit_code == 0
    # The promotion record still counts what it was earned on.
    assert TEST_LINE in plain_output(COMMANDS["gate-version"](project))
    assert axial(project, "promote", MEASURE_MODE, "1").exit_code == 0
    assert (
        f"test: 59 of 100 labels made by a model ({MODEL}), 41 by a person"
        in plain_output(COMMANDS["gate-version"](project))
    )


def test_a_label_changed_since_the_judge_ran_is_not_counted_as_a_persons(project: Path):
    # The verdict was scored against the model's label, so the person's new one did not
    # make this number.
    result = import_rows(project, [label_row("test-000", False, "maria")], "--withdraw-promotions")
    assert result.exit_code == 0, result.output
    assert (
        f"test: 59 of 100 labels made by a model ({MODEL}), 40 by a person, "
        "1 changed or removed since the judge ran"
        in plain_output(axial(project, "align", MEASURE_MODE, "1"))
    )


def test_a_changed_label_stays_in_the_total_after_the_list_is_emptied(project: Path):
    # The one test label a model made is the one that changed. Only dev still holds any.
    label_again(project, [*DEV_BY_MODEL, "test-000"])
    configure(project, "")
    import_rows(project, [label_row("test-000", False, "maria")], "--withdraw-promotions")
    output = plain_output(axial(project, "align", MEASURE_MODE, "1"))
    assert DEV_LINE in output
    assert (
        "test: 0 of 100 labels made by a model, 99 by a person, "
        "1 changed or removed since the judge ran" in output
    )


@pytest.mark.parametrize("config", [LISTED, ""])
def test_a_changed_label_is_never_listed_as_the_persons_who_changed_it(
    project: Path, config: str
):
    # The model said dev-01 passes and the judge disagreed; the person sides with the judge.
    judge_fails_dev_01(project)
    configure(project, config)
    import_rows(project, [label_row("dev-01", True, "maria")], "--withdraw-promotions")
    assert dev_01_heading(project).startswith(
        "**Label** (annotator `maria`): (label changed since this run"
    )


@pytest.mark.parametrize("config", [LISTED, ""])
def test_a_removed_label_is_never_listed_as_a_persons(project: Path, config: str):
    judge_fails_dev_01(project)
    configure(project, config)
    drop_label(project, "dev-01")
    assert dev_01_heading(project).startswith("**Label** (annotator `(unknown)`)")


def test_a_removed_label_is_listed_as_before_where_no_model_made_any(project: Path):
    by_a_person(project)
    judge_fails_dev_01(project)
    drop_label(project, "dev-01")
    assert dev_01_heading(project).startswith("**Human** (annotator `(unknown)`)")


def test_a_changed_label_is_not_reported_as_a_models_when_no_model_made_one(project: Path):
    by_a_person(project)
    configure(project, LISTED)
    import_rows(project, [label_row("test-000", False, "maria")], "--withdraw-promotions")
    output = plain_output(axial(project, "align", MEASURE_MODE, "1"))
    assert "test: 0 of 100 labels made by a model, 99 by a person, 1 changed or removed" in output
    text = (Store(project).judge_dir(MEASURE_MODE, 1) / "alignment.md").read_text()
    assert "Not every label here is known to be a person's." in text


def test_a_changed_label_says_nothing_new_where_no_model_is_listed(project: Path):
    by_a_person(project)
    import_rows(project, [label_row("test-000", False, "maria")], "--withdraw-promotions")
    assert "made by" not in plain_output(axial(project, "align", MEASURE_MODE, "1"))
    text = (Store(project).judge_dir(MEASURE_MODE, 1) / "alignment.md").read_text()
    assert "Agreement between this judge and the human labels." in text


def test_a_name_taken_off_the_list_is_still_not_a_person(project: Path):
    configure(project, "")
    assert TEST_LINE in plain_output(axial(project, "align", MEASURE_MODE, "1"))
    import_rows(project, [label_row("test-000", False, "maria")], "--withdraw-promotions")
    assert (
        f"test: 59 of 100 labels made by a model ({MODEL}), 40 by a person, 1 changed or removed"
        in plain_output(axial(project, "align", MEASURE_MODE, "1"))
    )


def test_a_name_listed_after_promotion_counts_once_the_judge_is_promoted_again(project: Path):
    by_a_person(project)
    configure(project, 'machine_annotators = ["maria"]\n')
    assert "made by" not in plain_output(COMMANDS["gate-version"](project))
    assert axial(project, "promote", MEASURE_MODE, "1").exit_code == 0
    assert (
        "judge v1 test: 100 of 100 labels made by a model (maria)"
        in plain_output(COMMANDS["gate-version"](project))
    )


def test_gate_says_who_made_the_labels_behind_the_baseline_too(project: Path):
    store = Store(project)
    shutil.copytree(store.judge_dir(MEASURE_MODE, 1), store.judge_dir(MEASURE_MODE, 2))
    spec = store.judge_dir(MEASURE_MODE, 2) / "judge.yaml"
    spec.write_text(spec.read_text().replace("version: 1", "version: 2"))
    stamp_run(store, MEASURE_MODE, 2)
    assert import_rows(project, [label_row("test-000", True, "maria")]).exit_code == 0
    assert axial(project, "promote", MEASURE_MODE, "2").exit_code == 0
    result = axial(project, "gate", MEASURE_MODE, "--version", "2", "--baseline", "1")
    assert result.exit_code == 0, result.output
    assert f"judge v1 {TEST_LINE}" in plain_output(result)
    assert f"judge v2 test: 59 of 100 labels made by a model ({MODEL})" in plain_output(result)


def test_the_calibration_paragraph_never_calls_a_models_label_human(tmp_path: Path):
    from axial.analysis.label_sources import LabelSources

    scored = align([True, False] * 5, [True, False] * 5, probabilities=[0.9, 0.1] * 5)
    sources = {"dev": LabelSources(total=10, by_model={MODEL: 10})}
    path = write_alignment(Store(tmp_path), "m", 1, scored, None, 0, label_sources=sources)
    assert "failure and the label (1 for a failure" in path.read_text()


def test_a_name_with_an_unusual_line_break_survives_the_promotion_record(project: Path):
    name = "kestrel\u20282"
    configure(project, f'machine_annotators = ["{MODEL}", "kestrel\\u20282"]\n')
    assert import_rows(project, [label_row("test-000", True, name)]).exit_code == 0
    labels = read_labels(Store(project), MEASURE_MODE)
    labels_file(project).unlink()
    rows = [
        label_row(x.trace_id, x.label, name if x.trace_id == "test-000" else x.annotator)
        for x in labels
    ]
    assert import_rows(project, rows).exit_code == 0
    assert axial(project, "promote", MEASURE_MODE, "1").exit_code == 0
    assert COMMANDS["gate-version"](project).exit_code == 0


def test_a_models_label_that_loses_to_a_persons_withdraws_no_promotion(project: Path):
    # test-099 is a person's pass. Writing this fail would leave the promotion stale.
    result = import_rows(project, [label_row("test-099", True, MODEL)])
    assert result.exit_code == 0, result.output
    assert (Store(project).judge_dir(MEASURE_MODE, 1) / "PROMOTED").exists()
    assert annotators(project)["test-099"] == "maria"


def test_the_measurement_itself_records_who_made_the_labels(project: Path):
    assert run_measure(project).exit_code == 0
    path = Store(project).measurement_dir(MEASURE_MODE, "week-1") / "measurement.json"
    assert any(TEST_LINE in note for note in json.loads(path.read_text())["notes"])


def both_splits(counts: str) -> str:
    return f'{{"dev": {counts}, "test": {counts}}}'


@pytest.mark.parametrize(
    "value",
    [
        "not json",
        "[]",
        "{}",
        '{"test": {"total": 10, "by_model": {"m": 1}}}',
        both_splits('{"total": "many", "by_model": {}}'),
        both_splits('{"total": 10, "by_model": {"m": 50}}'),
        both_splits('{"total": 10, "by_model": {"m": -1}}'),
        both_splits('{"total": 10, "by_model": {"m": 0}}'),
        '{"dev": {"total": 10, "by_model": {"m": 1}}, "holdout": {"total": 10, "by_model": {"m": 1}}}',
    ],
)
@pytest.mark.parametrize("command", ["measure", "gate-version"])
def test_a_damaged_label_count_in_the_promotion_record_is_refused(
    project: Path, command: str, value: str
):
    marker = Store(project).judge_dir(MEASURE_MODE, 1) / "PROMOTED"
    lines = [
        f"label_sources={value}" if line.startswith("label_sources=") else line
        for line in marker.read_text().splitlines()
    ]
    marker.write_text("\n".join(lines) + "\n")
    result = COMMANDS[command](project)
    assert result.exit_code == 1
    assert "'label_sources'" in result.output
    assert f"axial promote {MEASURE_MODE} 1" in result.output
