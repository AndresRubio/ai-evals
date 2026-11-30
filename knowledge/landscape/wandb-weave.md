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
  - url: https://docs.coreweave.com/llms-full.txt
    read: 2026-11-30
  - url: https://docs.coreweave.com/forge-whats-moved
    read: 2026-11-30
  - url: https://docs.coreweave.com/products/wandb/weave/guides/tracking/feedback
    read: 2026-11-30
  - url: https://docs.coreweave.com/products/wandb/weave/guides/tracking/create-custom-signal
    read: 2026-11-30
  - url: https://docs.coreweave.com/products/agent-lens/what-is-agent-lens
    read: 2026-11-30
  - url: https://docs.coreweave.com/products/agent-lens/tags/create-tag
    read: 2026-11-30
  - url: https://www.coreweave.com/news/coreweave-forge-launches-turning-the-ai-loop-production-run-into-a-better-model-and-agent
    read: 2026-11-30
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

Weave stores traces, runs evaluations with scorers, and collects human annotations through annotation scorers and queues, beside LLM judges that tag agent turns (signals). On 2026-11-30 no Weave docs page described judge alignment, the step `axial judge` and `axial align` perform. In the docs' full-text export, none of the 352 Weave pages contains "alignment" or "agreement", and "calibrat" appears only in two notes on how W&B calibrated its own built-in scorers. The W&B documentation moved to docs.coreweave.com on 2026-09-30, when W&B's products became part of CoreWeave Forge.

A sibling product has the feature. CoreWeave Agent Lens, announced on 2026-09-30 and in public preview, comes from the team that builds Weave and reads the same trace data. Its docs recommend it for tracing and monitoring agents and leave evaluations and guardrails to Weave. An Agent Lens tag is a label that an LLM judge applies to agent turns when written criteria clearly apply. The tag's Alignment tab tests that judge before it runs on live traffic: you add turns, set for each whether the tag should apply, edit a scratch copy of the criteria and run the test. Each turn shows Pass or Fail with the judge's one-sentence reasoning, and a footer shows the pass rate across the labelled turns. When the pass rate is where you want it, you copy the criteria into the tag's configuration by hand and turn on Apply with AI. Weave's page on custom signals, its counterpart to tags, links to the Agent Lens page and describes no test step of its own.

axial differs from the Alignment tab in three ways. The pass rate is raw agreement, with no TPR, TNR or kappa; axial prints TPR and TNR beside raw agreement because at a 5% failure rate a judge that always passes scores 95%. The page does say to include turns where the tag should not apply. The criteria are tuned and scored on the same turns; axial freezes a dev and test split and promotes on test. The page describes no bar the pass rate must reach before the tag can be enabled; `axial promote` refuses a judge whose test TPR or TNR falls below the threshold.

No dependency.

## Corrections

2026-11-25: Relation to axial said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith's Align Evals has done so since 2025-07-29; see [LangSmith](langsmith.md). Only that claim was rechecked. This entry's own sources were not read again, so `updated` keeps its date.

2026-11-30: Relation to axial said that Weave, like the other platforms it named, leaves the alignment step to be done by hand, and the 2026-11-25 note left that unchecked for Weave. Checked on 2026-11-30: no Weave docs page describes scoring a judge against human labels, so the claim still holds for Weave itself. CoreWeave Agent Lens, a sibling product announced on 2026-09-30 that shares Weave's trace data, has an Alignment tab that does. Relation to axial was a paragraph shared with five other entries; it is now specific to Weave. Only the judge-alignment claim was checked, against the seven sources dated 2026-11-30. This entry's two earlier sources were not read again, so `updated` keeps its date, and the rest of the entry does not yet reflect the move to CoreWeave Forge.
