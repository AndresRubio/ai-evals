---
name: wandb-weave
description: W&B's tracing and evaluation SDK, now under CoreWeave Forge and tied to a W&B deployment; judge alignment is in its successor, Agent Lens
shelf: landscape
updated: 2026-12-02
sources:
  - url: https://github.com/wandb/weave
    read: 2026-12-02
  - url: https://pypi.org/project/weave/
    read: 2026-12-02
  - url: https://docs.coreweave.com/forge-whats-moved
    read: 2026-12-02
  - url: https://www.coreweave.com/news/coreweave-forge-launches-turning-the-ai-loop-production-run-into-a-better-model-and-agent
    read: 2026-12-02
  - url: https://docs.coreweave.com/_llms/en/forge.txt
    read: 2026-12-02
  - url: https://docs.coreweave.com/_llms/en/forge/weights-and-biases.txt
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/concepts/what-is-weave
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/platform/weave-self-managed
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/core-types/evaluations
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/agent-evals
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/tutorial-eval
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/tutorial-rag
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/evaluation/evaluation_logger
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/evaluation/export_eval
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/evaluation/compare_evals
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/core-types/datasets
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/tools/column-mapping
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/tools/evaluation_playground
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/evaluation/scorers
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/evaluation/builtin_scorers
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/evaluation/weave_local_scorers
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/evaluation/remote-scorers
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/evaluation/guardrails
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/evaluation/automations
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/tracking/create-custom-signal
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/tracking/view-agent-signals
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/tracking/remote-scorer-signals
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/core-types/leaderboards
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/evaluation/dynamic_leaderboards
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/tracking/feedback
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/tracking/annotation-queues
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/guides/tracking/annotation-review
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/wandb/weave/cookbooks/feedback_prod
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/agent-lens
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/agent-lens/what-is-agent-lens
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/agent-lens/tags/create-tag
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/agent-lens/conversations/annotate-turns
    read: 2026-12-02
  - url: https://docs.coreweave.com/products/agent-lens/insights
    read: 2026-12-02
license: Apache-2.0
related: [landscape-overview]
---

# W&B Weave

## What it is

SDK from Weights & Biases for tracing and evaluating agents and LLM applications, in Python and TypeScript, with a hosted backend and UI. The Python package is Apache-2.0. Its docs call Weave "an observability and evaluation platform for building reliable agents and LLM applications". W&B's app and docs moved into CoreWeave Forge on 2026-09-30, and Weave's docs now call CoreWeave Agent Lens, in public preview, "the successor to Weights & Biases Weave".

## Core abstraction

`weave.init()` points the SDK at a project. An `Evaluation` holds a dataset (a `Dataset` or a list of dictionaries) and one or more scorer functions, and `evaluate()` runs it against a `Model` or any function decorated with `@weave.op`. Tracing has two paths that land in separate parts of the UI: `@weave.op` functions (Ops and Calls), and agent conversations built on OpenTelemetry's GenAI conventions.

## Where it sits

Application evals

The SDK logs to a W&B deployment. The docs' setup starts with a CoreWeave Forge account and an API key; the repository README still asks for a Weights & Biases account and says a free tier is available. The docs name two other deployments, Dedicated Cloud and Self-Managed. On Self-Managed, Weave runs on Kubernetes with ClickHouse and S3-compatible storage beside an installed W&B Platform and needs a Weave-enabled licence from W&B Support. No page read describes running an evaluation without one of the three. The README says the trace server is developed in a separate repository, `wandb/core`.

## Maturity

As of 2026-12-02: active. PyPI `weave` is at 0.54.1, released on 2026-11-05, requires Python 3.10 or later and is classified as beta. The GitHub repository has 1,153 stars and was last pushed on 2026-12-01. The README says the older "Weave engine" and "Weave boards" code is on pause while the team works on tracing and evaluations. The product's place is shifting: the docs recommend Agent Lens for tracing, monitoring and analyzing agents, and say Weave continues to cover evaluations, tracing with Ops and Calls, and guardrails, which Agent Lens does not support yet.

## Biggest complaint

This entry's own judgment; no user complaint is sourced. Weave does not work as a standalone local eval tool. The docs' evaluation examples call `weave.init()` on a project and send you to the W&B UI for the results, so trying it means an account or a W&B deployment of your own. Since 2026-09-30 a newcomer also meets two overlapping products. The Evaluations page opens by telling people new to Forge to start with Agent Lens, and the page that introduces Agent Lens lists evaluations among the workflows it does not support yet.

## Relation to axial

Weave stores traces, runs evaluations with scorers, and collects human annotations through annotation scorers and queues, beside LLM judges that rate or tag agent turns (signals). None of the 25 Weave docs pages on evaluations, scorers, signals, feedback and annotation (read 2026-12-02) describes judge alignment, the step `axial judge` and `axial align` perform. Scorers on those pages score the application's output, some against expected values, and annotation queues collect labels and export them to datasets. No page compares a judge's verdicts with human labels.

Agent Lens has the feature. Announced on 2026-09-30 and in public preview, it comes from the team that builds Weave and reads the same trace data. Its docs recommend it for tracing and monitoring agents and say Weave still covers evaluations and guardrails. An Agent Lens tag is a label that an LLM judge applies to agent turns when written criteria clearly apply. The tag's Alignment tab tests that judge before it runs on live traffic: you add turns, set for each whether the tag should apply, edit a scratch copy of the criteria and run the test. Each turn shows Pass or Fail with the judge's one-sentence reasoning, and a footer shows the pass rate across the labelled turns. When the pass rate is where you want it, you copy the criteria into the tag's configuration by hand and turn on Apply with AI. Weave's page on custom signals, its counterpart to tags, links to the Agent Lens page and describes no test step of its own. Agent Lens also has an Insights tab, which classifies every turn, groups similar turns into clusters and gives each cluster a generated name and description. That stands where axial has open coding and the taxonomy, with a model doing the reading.

axial differs from the Alignment tab in three ways. The pass rate is raw agreement, with no TPR, TNR or kappa; axial prints TPR and TNR beside raw agreement because at a 5% failure rate a judge that always passes scores 95%. The page does say to include turns where the tag should not apply. The criteria are tuned and scored on the same turns; axial freezes the test split and promotes on it. The page describes no bar the pass rate must reach before the tag can be enabled; `axial promote` refuses a judge whose test TPR or TNR falls below the threshold.

No dependency.

## Corrections

2026-11-25: Relation to axial said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith's Align Evals has done so since 2025-07-29; see [LangSmith](langsmith.md). Only that claim was rechecked. This entry's own sources were not read again, so `updated` keeps its date.

2026-11-30: Relation to axial said that Weave, like the other platforms it named, leaves the alignment step to be done by hand, and the 2026-11-25 note left that unchecked for Weave. Checked on 2026-11-30: no Weave docs page describes scoring a judge against human labels, so the claim still holds for Weave itself. CoreWeave Agent Lens, a sibling product announced on 2026-09-30 that shares Weave's trace data, has an Alignment tab that does. Relation to axial was a paragraph shared with five other entries; it is now specific to Weave. Only the judge-alignment claim was checked, against the seven sources dated 2026-11-30. This entry's two earlier sources were not read again, so `updated` keeps its date, and the rest of the entry does not yet reflect the move to CoreWeave Forge.

2026-12-02: every source now listed was read in full on this date, the two from 2026-09-17 included, so `updated` moves. Three things changed.

The 2026-11-30 claim that no Weave docs page describes judge alignment rested on a keyword search of the docs' full-text export (`docs.coreweave.com/llms-full.txt`), which found "alignment" and "agreement" in none of the 352 Weave pages. A keyword search does not count as reading a source, so that file is no longer listed and the sentence has left Relation to axial. The claim now covers the 25 Weave pages on evaluations, scorers, signals, feedback and annotation that were read in full, and goes no further than those.

Relation to axial called Agent Lens a sibling product. Weave's own docs call it Weave's successor. The Agent Lens docs say Weave continues to cover evaluations and guardrails, which Agent Lens does not support yet, and that many of these workflows are coming to Agent Lens.

The older sections were rewritten for the move to CoreWeave Forge. What it is said "tightly coupled to the W&B platform" and named no licence or TypeScript SDK. Where it sits said "Requires a W&B account for the UI/storage; instrumentation is local"; it now names the Forge account, Dedicated Cloud and the self-managed route with its licence. Biggest complaint put "observability platform with evals bolted on" in quotation marks, and no listed source carries that phrase, so the section now gives the judgment as this entry's own.

Not covered: Braintrust, Opik and Phoenix publish judge-alignment methods as agent skills outside their docs. The `SKILL.md` files of W&B's skill repositories, `wandb/skills` and `wandb/weave-integration-skills`, were searched by keyword for judge alignment and error analysis on this date and had no match. They were not read, so they are not listed as sources and this entry makes no claim about them.
