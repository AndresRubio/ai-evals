---
name: langfuse
description: Open-source LLM engineering platform for tracing, datasets, evals and annotation queues; MIT since June 2025
shelf: landscape
updated: 2026-09-17
sources:
  - url: https://langfuse.com/blog/2025-06-04-open-sourcing-langfuse-product
    read: 2026-09-17
  - url: https://github.com/langfuse/langfuse
    read: 2026-09-17
license: MIT
related: [landscape-overview]
---

# Langfuse

## What it is

Open-source LLM engineering platform: tracing + datasets + evals + prompt management, self-hostable

## Core abstraction

A `Dataset` of examples + evaluators defined via SDK/UI (LLM-as-judge, code evaluators) or run through experiments

## Where it sits

Application evals

Self-hosted is fully local/OSS (as of June 2025 **all product features, including evals, are MIT-licensed**); only a few enterprise governance features (SCIM, audit log, RBAC) are commercial

## Maturity

As of 2026-09-17: Very active — now backed by ClickHouse (since Jan 2026), Python SDK rewritten (v4, Mar 2026)

## Biggest complaint

Self-hosting Langfuse (ClickHouse + Postgres + Redis + S3-compatible storage) is nontrivial ops overhead for a team that just wants "run eval, see score"

## Relation to axial

- **LangSmith / Langfuse / Opik / Weave / Braintrust / Phoenix**: excellent at storing traces, running datasets and wiring up "an" LLM-as-judge. Their judge-authoring path is almost always "write a judge prompt and ship it"; deriving the judge's rubric from a labelled sample and measuring judge/human agreement (Cohen's kappa, TPR/TNR) before trusting it is rare. A few (Langfuse, Opik) let you attach human annotation queues and LLM judges *side by side*. LangSmith goes further with Align Evals (2025-07), which runs a judge prompt over human-labelled examples, reports the share it agrees on and lists the disagreements to iterate on. Its docs describe raw agreement on the examples the prompt was tuned on, with no held-out split and no bar a judge must clear ([LangSmith](langsmith.md)). The *alignment* step (comparing judge verdicts to human labels, flagging disagreement, iterating the rubric) is what EvalGen's research prototype demonstrated and what practitioners otherwise do by hand in spreadsheets and notebooks.

No dependency.

## Corrections

2026-11-25: Relation to axial said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith's Align Evals has done so since 2025-07-29; see [LangSmith](langsmith.md). Only that claim was rechecked. This entry's own sources were not read again, so `updated` keeps its date.
