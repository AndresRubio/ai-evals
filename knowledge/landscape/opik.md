---
name: opik
description: Comet's open-source observability and evaluation platform with pytest integration and a prompt optimizer
shelf: landscape
updated: 2026-09-17
sources:
  - url: https://github.com/comet-ml/opik
    read: 2026-09-17
  - url: https://pypi.org/project/opik/
    read: 2026-09-17
  - url: https://www.comet.com/docs/opik/evaluation/judge_alignment
    read: 2026-11-30
  - url: https://www.comet.com/docs/opik/evaluation/custom_llm_judge_metrics
    read: 2026-11-30
  - url: https://www.comet.com/docs/opik/evaluation/annotation_queues
    read: 2026-11-30
  - url: https://github.com/comet-ml/opik/commits/main/apps/opik-documentation/documentation/fern/docs-v2/evaluation/judge_alignment.mdx
    read: 2026-11-30
  - url: https://www.comet.com/docs/opik/development/optimization-runs/optimization/define_datasets
    read: 2026-11-30
  - url: https://www.comet.com/docs/opik/development/optimization-runs/algorithms/metaprompt_optimizer
    read: 2026-11-30
license: Apache-2.0
related: [landscape-overview]
---

# Opik (Comet)

## What it is

Open-source LLM observability + evaluation platform, self-hostable, with pytest integration

## Core abstraction

A `Dataset` + `evaluate()` call using built-in or custom **metrics** (hallucination, moderation, RAG); Opik Agent Optimizer SDK for prompt optimization

## Where it sits

Application evals

Self-hostable fully free; also offers Comet-hosted cloud

## Maturity

As of 2026-09-17: Very active, 20k+ stars, positioned as a leading "true open source" alternative to Langfuse/LangSmith

## Biggest complaint

Younger platform relative to LangSmith/Langfuse — smaller integration ecosystem and community answers, even though the OSS story is arguably cleaner

## Relation to axial

Opik stores traces, runs datasets and experiments, and runs LLM judges as metrics and as online evaluation rules, beside annotation queues. Two linked tutorials for judge alignment, the step `axial judge` and `axial align` perform, were added to its docs on 2026-10-22.

The first, "Defining and evaluating custom LLM-as-a-judge metrics", has reviewers score an experiment's traces in an annotation queue, shows the judge and human scores as columns side by side, and gives a snippet that prints the mean absolute gap between the two and how many traces fall within 0.25. The second, "Aligning judge metrics with human scores", builds a dataset from the queue and hands the judge's rubric to the `opik-optimizer` package. Its `MetaPromptOptimizer` has a model propose rewrites of the rubric and scores each candidate by `1 - |judge - human|`. The tutorial saves the rewritten rubric as a new prompt version only if agreement went up, scores the logged experiment again with it, and has you create an online evaluation rule from it by hand. The annotation queue page adds that a custom annotator view can hide judge scores behind a Reveal button, so annotators give their own verdict first.

axial differs in three ways. Scores in the tutorials are numbers from 0 to 1 and the measure is the gap between them, with no TPR, TNR or kappa; an axial judge answers one binary question per trace, and axial prints TPR and TNR beside raw agreement because at a 5% failure rate a judge that always passes scores 95%. The optimizer scores candidates on the same 10 items it learns from, and the page warns that a gain there does not show the judge generalizes. The optimizer's own docs describe a validation dataset for ranking candidates and a held-out test set for a final check, which the tutorial does not use; axial freezes a dev and test split and promotes on test. The tutorial saves a rubric whenever agreement improved on the starting prompt and its placeholders survived, and no page read describes a bar a judge must clear before a rule uses it; `axial promote` refuses a judge whose test TPR or TNR falls below the threshold.

No dependency.

## Corrections

2026-11-25: Relation to axial said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith's Align Evals has done so since 2025-07-29; see [LangSmith](langsmith.md). Only that claim was rechecked. This entry's own sources were not read again, so `updated` keeps its date.

2026-11-30: Relation to axial said the most Opik offers is annotation queues and LLM judges side by side, and that people otherwise do the alignment step by hand. Opik's docs have carried a judge-alignment tutorial since 2026-10-22, after this entry was written, so the claim went out of date then. Relation to axial was a paragraph shared with five other entries; it is now specific to Opik. Only the judge-alignment claim was checked, against the six sources dated 2026-11-30. This entry's two earlier sources were not read again, so `updated` keeps its date.
