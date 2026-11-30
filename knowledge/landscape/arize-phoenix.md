---
name: arize-phoenix
description: Arize's OpenTelemetry-based observability and eval library; the server and evals library are source-available under Elastic License 2.0, the client Apache-2.0
shelf: landscape
updated: 2026-11-17
sources:
  - url: https://github.com/arize-ai/phoenix
    read: 2026-11-11
  - url: https://arize.com/docs/phoenix/self-hosting/license
    read: 2026-11-16
  - url: https://github.com/Arize-ai/phoenix/issues/9890
    read: 2026-11-11
  - url: https://pypi.org/project/arize-phoenix/
    read: 2026-11-11
  - url: https://pypi.org/project/arize-phoenix-client/
    read: 2026-11-11
  - url: https://pypi.org/project/arize-phoenix-evals/
    read: 2026-11-17
  - url: https://pypi.org/project/arize-phoenix-otel/
    read: 2026-11-17
  - url: https://arize.com/docs/phoenix/llms.txt
    read: 2026-11-30
  - url: https://arize.com/docs/phoenix/cookbook/evaluation/creating-a-custom-llm-evaluator-with-a-benchmark-dataset
    read: 2026-11-30
  - url: https://arize.com/docs/phoenix/cookbook/human-in-the-loop-workflows-annotations/aligning-llm-evals-with-human-annotations-typescript
    read: 2026-11-30
  - url: https://arize.com/docs/phoenix/cookbook/prompt-engineering/llm-as-a-judge-prompt-optimization
    read: 2026-11-30
  - url: https://arize.com/docs/phoenix/cookbook/evaluation/code-readability-evaluation
    read: 2026-11-30
  - url: https://arize.com/docs/phoenix/evaluation/server-evals/llm-evaluators
    read: 2026-11-30
license: Elastic-2.0
related: [landscape-overview]
---

# Arize Phoenix

## What it is

Python observability + eval library from Arize, with OpenTelemetry-based tracing. The server (`arize-phoenix`) and the evals library (`arize-phoenix-evals`) are source-available under Elastic License 2.0; the client (`arize-phoenix-client`) and the OpenTelemetry package (`arize-phoenix-otel`) are Apache-2.0. The frontmatter `license` field covers the server and the evals library.

## Core abstraction

`arize-phoenix-evals`: composable eval **functions over a dataframe of traces**, e.g. `llm_classify()`

## Where it sits

Application evals (relevance, hallucination, toxicity, retrieval quality)

Local-first: it can run entirely on your machine, with no account required

## Maturity

As of 2026-11-11: very active, about 12k stars, directional. The server package `arize-phoenix` is at 21.0.0 (2026-10-30) and the client `arize-phoenix-client` at 3.7.0 (2026-11-05).

## Biggest complaint

License confusion: people call it open source, but the server and the evals library ship under Elastic License 2.0, which isn't OSI-approved. Arize's licence page still gives Phoenix as a whole as ELv2 and names no package. A request to relicense the client for compatibility with open-source projects (issue #9890) was closed on 2025-11-19, and PyPI now lists `arize-phoenix-client` as Apache-2.0, and `arize-phoenix` and `arize-phoenix-evals` as ELv2.

## Relation to axial

Phoenix stores traces, takes human annotations on spans, and runs LLM evaluators from the `arize-phoenix-evals` library or server-side on datasets. It documents judge alignment, the step `axial judge` and `axial align` perform, as cookbook tutorials built on datasets and experiments. The docs index read on 2026-11-30 lists no product page for it, and the page on server-side LLM evaluators does not mention human labels.

"Creating a Custom LLM Evaluator with a Benchmark Dataset" (Python) has you annotate spans in the UI, build a dataset from the annotated spans, and run the judge prompt over it as an experiment whose evaluator checks the judge's label against the annotation. You then edit the prompt and compare the runs. "Aligning LLM Evals with Human Feedback" (TypeScript) does the same over three labels, with an evaluator that scores 1 when the judge matches the annotation and 0 when it does not. In both, each run reports how often the judge matched the human label, and the mismatches are there to inspect. "LLM-as-a-Judge Prompt Optimization" tries prompt techniques on a dataset of 30 responses with ground-truth scores out of 10, and counts a judge score within 2 of the ground truth as correct. A fourth cookbook, "Code Readability Evaluation", tunes nothing: it runs a judge over a benchmark with human readability labels and prints a classification report and a normalized confusion matrix.

axial differs in three ways. The alignment tutorials report raw agreement. Only the readability cookbook goes further, with a classification report and a normalized confusion matrix for its two classes, and none reports kappa; axial prints TPR and TNR beside raw agreement because at a 5% failure rate a judge that always passes scores 95%. The alignment tutorials tune the prompt and score it on the same examples; axial freezes a dev and test split and promotes on test. The Python tutorial says there is no universal pass mark and that a judge should not be trusted in production until it agrees with the benchmark, which is advice that nothing in the flow enforces; `axial promote` refuses a judge whose test TPR or TNR falls below the threshold.

No dependency. Code that reads traces out of a running Phoenix server needs only the Apache-2.0 client as a dependency. The server it talks to stays ELv2, and so does `arize-phoenix-evals`, Phoenix's own judge library.

## Corrections

2026-11-17: the 2026-09-17 version said the issue asking Arize to relicense the client was open, and gave the whole project as Elastic License 2.0. The issue was closed on 2025-11-19. The client and the OpenTelemetry package are Apache-2.0, and the server and the evals library are ELv2. The description, What it is, Biggest complaint and Relation to axial now say so.

2026-11-25: Relation to axial said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith's Align Evals has done so since 2025-07-29; see [LangSmith](langsmith.md). Only that claim was rechecked. This entry's own sources were not read again, so `updated` keeps its date.

2026-11-30: Relation to axial said that Phoenix, like the other platforms it named, leaves the alignment step to be done by hand, and the 2026-11-25 note left that unchecked for Phoenix. Checked on 2026-11-30: Phoenix's docs carry cookbook tutorials that score a judge against human annotations as an experiment and iterate on the prompt, and no product feature for it. Relation to axial was a paragraph shared with five other entries; it is now specific to Phoenix. Only the judge-alignment claim was checked, against the six sources dated 2026-11-30. This entry's seven earlier sources were not read again, so `updated` keeps its date.
