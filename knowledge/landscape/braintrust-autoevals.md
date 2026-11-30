---
name: braintrust-autoevals
description: Braintrust's closed eval platform and autoevals, its open scorer library for heuristic, embedding and LLM-judge scores
shelf: landscape
updated: 2026-09-17
sources:
  - url: https://github.com/braintrustdata/autoevals
    read: 2026-09-17
  - url: https://pypi.org/project/autoevals/
    read: 2026-09-17
  - url: https://docs.braintrust.dev/llms.txt
    read: 2026-11-30
  - url: https://docs.braintrust.dev/best-practices/scorers
    read: 2026-11-30
  - url: https://docs.braintrust.dev/evaluate/write-scorers
    read: 2026-11-30
  - url: https://docs.braintrust.dev/evaluate/llm-as-a-judge
    read: 2026-11-30
  - url: https://docs.braintrust.dev/evaluate/playgrounds
    read: 2026-11-30
  - url: https://docs.braintrust.dev/evaluate/best-practices
    read: 2026-11-30
  - url: https://docs.braintrust.dev/annotate/human-review
    read: 2026-11-30
  - url: https://docs.braintrust.dev/annotate/human-review/multiple-reviewers
    read: 2026-11-30
  - url: https://docs.braintrust.dev/changelog
    read: 2026-11-30
  - url: https://www.braintrust.dev/encyclopedia/alignment
    read: 2026-11-30
license: proprietary
related: [landscape-overview]
---

# Braintrust / autoevals

## What it is

Braintrust = proprietary SaaS eval/observability platform; `autoevals` = its OSS scorer library (Python + TS). autoevals itself is MIT; the licence above is the platform's.

autoevals, the standalone OSS scorer library, is covered here with the platform it ships with.

## Core abstraction

An `Eval()` function: `data`, `task`, `scores[]` (autoevals scorers or custom)

## Where it sits

Application evals

`autoevals` is local-first OSS; full Braintrust experience requires an account

## Maturity

As of 2026-09-17: `autoevals` active, e.g. release Apr 2026, Python ≥3.10

## Biggest complaint

The genuinely open part (`autoevals`) is just a scorer library — the actual eval-running, dataset, and dashboard experience people mean when they say "Braintrust" is proprietary and pushes you toward their paid platform

## Relation to axial

- **DeepEval / Ragas / autoevals / Evidently**: ship a fixed catalog of pre-named metrics (faithfulness, toxicity, hallucination, relevance…). This is useful, but it *presupposes* your failure modes match their taxonomy. Ragas's RAG metrics won't surface "the agent apologized instead of escalating" as a failure mode; DeepEval's catalog won't surface a domain-specific policy violation unless you already knew to name it.

The Braintrust platform stores traces, runs evals with scorers, and collects human review scores on the same rows. On 2026-11-30 its docs had no feature that reports how far a judge agrees with human labels, the step `axial judge` and `axial align` perform. They give the parts to assemble one: a way to run a scorer over labelled examples, advice, and a prompt for Loop, the agent built into Braintrust.

The Playgrounds page lets a scorer run as a task over a dataset whose `expected` field holds the verdict it should give, so that other scorers can score its output, and the scorer editor can test a scorer on one dataset record at a time. The Scorer design page has a step named "Develop and align LLM-based scorers": test the scorer on a small, representative dataset, compare the results with human spot checks, and repeat the calibration later on more examples. The page on writing scorers suggests asking Loop to review a scorer against representative traces and any human review scores, identify disagreements, test a revised rubric on the same examples and show the differences before it updates the saved scorer. The LLM-as-a-judge page says to compare candidate judge models on examples with human-assigned scores. None of these pages names an agreement metric, a held-out split or a bar a scorer must clear. Braintrust's glossary defines alignment as calibrating an LLM judge until its scores match human judgment, and cites a customer, Navan, that tuned an evaluator to a macro F1 above 0.9. Human review has a blind mode that hides other reviewers' scores, which the docs suggest for measuring agreement between annotators.

In Braintrust the comparison is whatever the user or Loop works out in a session. `axial align` writes a report with raw agreement, TPR and TNR on a frozen dev and test split, and `axial promote` refuses a judge whose test TPR or TNR falls below the threshold.

No dependency.

## Corrections

2026-11-25: Relation to axial said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith's Align Evals has done so since 2025-07-29; see [LangSmith](langsmith.md). Only that claim was rechecked. This entry's own sources were not read again, so `updated` keeps its date.

2026-11-30: Relation to axial said that Braintrust, like the other platforms it named, leaves the alignment step to be done by hand, and the 2026-11-25 note left that unchecked for Braintrust. Checked on 2026-11-30 against the docs index, the pages on scorers, LLM judges and human review, the changelog and the glossary: Braintrust documents a way to run a scorer over a dataset of expected verdicts, advice, and a Loop prompt for comparing a scorer with human review scores. It documents no feature with a defined agreement metric, split or bar, so the step is still assembled by hand there. The paragraph on platforms was shared with five other entries; it is now specific to Braintrust. Only the judge-alignment claim was checked, against the ten sources dated 2026-11-30. This entry's two earlier sources were not read again, so `updated` keeps its date.
