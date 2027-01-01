"""Who made the labels behind a number: a person, or a model the project accepts.

A project lists the models whose labels it takes as ground truth under
`machine_annotators` in config.toml. A rate measured against such labels shows agreement
with that model, so every command that prints one also prints the counts made here.
Nothing is printed when people made every label.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt, model_validator

from axial.analysis.dataset import Label, made_by_model


class LabelSources(BaseModel):
    """How many of `total` labels each model made. The rest are a person's, apart from
    `unknown`: labels that changed or went after the judge was scored against them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total: NonNegativeInt
    by_model: dict[str, PositiveInt]
    unknown: NonNegativeInt = 0

    @model_validator(mode="after")
    def _parts_fit_the_total(self) -> Self:
        if sum(self.by_model.values()) + self.unknown > self.total:
            raise ValueError("more labels are accounted for than there are")
        return self

    @property
    def all_human(self) -> bool:
        return not self.by_model and not self.unknown

    def describe(self) -> str:
        made = sum(self.by_model.values())
        text = f"{made} of {self.total} labels made by a model"
        if len(self.by_model) == 1:
            text += f" ({next(iter(self.by_model))})"
        elif self.by_model:
            named = ", ".join(f"{name}: {n}" for name, n in self.by_model.items())
            text = f"{made} of {self.total} labels made by models ({named})"
        people = self.total - made - self.unknown
        if people:
            text += f", {people} by a person"
        if self.unknown:
            text += f", {self.unknown} changed or removed since the judge ran"
        return text


def label_sources(
    labels: Iterable[Label], machine_annotators: Collection[str], *, unknown: int = 0
) -> LabelSources:
    """Count `labels`, the last one for each trace, by who made them, beside `unknown`
    more nobody can attribute."""
    counted = {label.trace_id: label for label in labels}.values()
    models = Counter(
        label.annotator.strip() for label in counted if made_by_model(label, machine_annotators)
    )
    return LabelSources(
        total=len(counted) + unknown, by_model=dict(sorted(models.items())), unknown=unknown
    )


def split_label_sources(
    splits: Mapping[str, Collection[str]],
    labels: Iterable[Label],
    machine_annotators: Collection[str],
) -> dict[str, LabelSources]:
    """The sources of each split's labels. `splits` gives each split's trace ids."""
    by_id = {label.trace_id: label for label in labels}
    return {
        name: label_sources([by_id[i] for i in ids if i in by_id], machine_annotators)
        for name, ids in splits.items()
    }


def a_model_may_have_labelled(labels: Iterable[Label], machine_annotators: Collection[str]) -> bool:
    """Whether a label of this mode that changed or went may have been a model's: a model
    is listed, or made one of the `labels` still there. Anywhere else `add_labels` let
    only people in."""
    return bool(machine_annotators) or any(
        made_by_model(label, machine_annotators) for label in labels
    )


def verdict_label_sources(
    verdicts: Iterable[Mapping[str, Any]],
    labels: Iterable[Label],
    machine_annotators: Collection[str],
    splits: Collection[str] = ("dev", "test"),
) -> dict[str, LabelSources]:
    """The sources of the labels the verdicts of each split in `splits` were scored
    against, leaving out a split with no verdicts.

    A verdict row keeps the label's value and not its maker, so the maker is read from
    `labels`, which holds every label of the mode. Where the value there is another one
    now, or is gone, the maker of the label that was scored is unknown. That is only
    counted where `a_model_may_have_labelled` says it could have been a model.
    """
    by_id = {label.trace_id: label for label in labels}
    a_model_may_have = a_model_may_have_labelled(by_id.values(), machine_annotators)
    found: dict[str, LabelSources] = {}
    for split in splits:
        rows = {str(row["trace_id"]): row for row in verdicts if row.get("split") == split}
        if not rows:
            continue
        scored = [
            label
            for trace_id, row in rows.items()
            if (label := by_id.get(trace_id)) is not None and label.label == row.get("truth")
        ]
        unknown = len(rows) - len(scored) if a_model_may_have else 0
        found[split] = label_sources(scored, machine_annotators, unknown=unknown)
    return found


def source_lines(sources: Mapping[str, LabelSources], prefix: str = "") -> list[str]:
    """One line per split, or none at all when people made every label."""
    if all(s.all_human for s in sources.values()):
        return []
    return [f"{prefix}{split}: {s.describe()}" for split, s in sources.items()]
