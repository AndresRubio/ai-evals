---
name: wandb-weave
description: Weights & Biases tracing and evaluation SDK, usable only with a W&B account for storage and the UI
shelf: landscape
updated: 2026-09-17
sources:
  - url: https://github.com/wandb/weave
    read: 2026-09-17
  - url: https://pypi.org/project/weave/
    read: 2026-09-17
license: Apache-2.0
related: [landscape-overview]
---

# W&B Weave

## What it is

Python SDK/toolkit from Weights & Biases for tracing + evaluation, tightly coupled to the W&B platform

## Core abstraction

`@weave.op` decorated functions + a `weave.Evaluation(dataset, scorers=[...])`

## Where it sits

Application evals

Requires a W&B account for the UI/storage; instrumentation is local

## Maturity

As of 2026-09-17: Active, regularly updated on PyPI/GitHub

## Biggest complaint

Fundamentally an "observability platform with evals bolted on" — evaluation runs and dashboards are only useful once you're logged into W&B, so it doesn't function as a standalone local eval tool

## Relation to axial

- **LangSmith / Langfuse / Opik / Weave / Braintrust / Phoenix**: excellent at storing traces, running datasets and wiring up "an" LLM-as-judge. Their judge-authoring path is almost always "write a judge prompt and ship it"; deriving the judge's rubric from a labelled sample and measuring judge/human agreement (Cohen's kappa, TPR/TNR) before trusting it is rare. A few (Langfuse, Opik) let you attach human annotation queues and LLM judges *side by side*. LangSmith goes further with Align Evals (2025-07), which runs a judge prompt over human-labelled examples, reports the share it agrees on and lists the disagreements to iterate on. Its docs describe raw agreement on the examples the prompt was tuned on, with no held-out split and no bar a judge must clear ([LangSmith](langsmith.md)). The *alignment* step (comparing judge verdicts to human labels, flagging disagreement, iterating the rubric) is what EvalGen's research prototype demonstrated and what practitioners otherwise do by hand in spreadsheets and notebooks.

No dependency.

## Corrections

2026-11-25: Relation to axial said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith's Align Evals has done so since 2025-07-29; see [LangSmith](langsmith.md). Only that claim was rechecked. This entry's own sources were not read again, so `updated` keeps its date.
