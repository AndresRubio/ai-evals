# Accepting a named model's labels as ground truth

Approved by the owner on 2026-12-31.

## Why

axial refuses a label whose annotator looks like a model. A project may still decide that
a model's labels are its ground truth. It needs a way to say so that leaves the refusal in
place for everyone else, and that keeps anyone from reading the resulting rates as
agreement with a person.

## Approaches

1. A list of accepted names in `.axial/config.toml`. Who made a label is read from its
   `annotator`, so the label format stays as it is and a set can mix a person's labels
   with a model's. This is the one the owner chose.
2. A flag on `label-import` and a source field on each label. It has the same effect and
   changes a stored format.
3. Labels kept outside axial. The project would have to write its own split and agreement
   code, and would lose `promote` and `measure`.

## Decisions

- The setting is `machine_annotators`, a top-level list of names, empty by default. Names
  match exactly. A name that differs from a listed one only in case is refused, because
  one the name check does not recognise would otherwise be counted as a person.
- A judge measured on a model's labels can be promoted and can gate a build. The promotion
  record holds the counts for dev and test, and `measure` and `gate` print them from there.
  The alternative was for `promote` to refuse.
- A person's label wins over a model's for the same trace, whichever came first.
- The counts come from the labels as they are now, so a person confirming a label shows up
  without judging again. A label whose value changed since the judge ran is counted as
  changed, because the rate was not measured against it.
- Nothing new is printed or stored when people made every label. Labels that changed or
  went since the judge ran are the exception where the project lists a model or the mode
  still holds a label one made, because a model may have made the ones it was scored
  against.

## Limits

The list says which names a project accepts. It cannot tell who really made a label, and
an edit by hand to a labels file or a promotion record can hide a model's part, as such
edits could before. Once the list is empty and the last of a model's labels in a mode has
been replaced, nothing on file shows that a model made any, and the labels read as people's.
