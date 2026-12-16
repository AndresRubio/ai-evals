---
name: arize-phoenix
description: Arize's AI observability platform; server and evals library under Elastic License 2.0, client Apache-2.0; agent skills cover judge alignment and error analysis
shelf: landscape
updated: 2026-12-10
sources:
  - url: https://github.com/arize-ai/phoenix
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/self-hosting/license
    read: 2026-12-10
  - url: https://www.elastic.co/blog/elastic-license-v2
    read: 2026-12-10
  - url: https://github.com/Arize-ai/phoenix/issues/9890
    read: 2026-12-02
  - url: https://pypi.org/project/arize-phoenix/
    read: 2026-12-02
  - url: https://pypi.org/project/arize-phoenix-client/
    read: 2026-12-02
  - url: https://pypi.org/project/arize-phoenix-evals/
    read: 2026-12-02
  - url: https://pypi.org/project/arize-phoenix-otel/
    read: 2026-12-02
  - url: https://github.com/Arize-ai/phoenix/blob/main/packages/phoenix-evals/src/phoenix/evals/__init__.py
    read: 2026-12-02
  - url: https://github.com/Arize-ai/phoenix/tree/main/skills/phoenix-judge-alignment
    read: 2026-12-02
  - url: https://github.com/Arize-ai/phoenix/commits/main/skills/phoenix-judge-alignment
    read: 2026-12-02
  - url: https://github.com/Arize-ai/phoenix/blob/main/skills/phoenix-error-analysis/SKILL.md
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/llms.txt
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/cookbook/evaluation/creating-a-custom-llm-evaluator-with-a-benchmark-dataset
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/cookbook/human-in-the-loop-workflows-annotations/aligning-llm-evals-with-human-annotations-typescript
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/cookbook/human-in-the-loop-workflows-annotations/using-human-annotations-for-eval-driven-development
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/cookbook/prompt-engineering/llm-as-a-judge-prompt-optimization
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/cookbook/evaluation/code-readability-evaluation
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/evaluation/server-evals/llm-evaluators
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/evaluation/llm-evals
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/evaluation/concepts-evals/llm-as-a-judge
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/evaluation/how-to-evals/custom-llm-evaluators
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/evaluation/how-to-evals/using-evals-with-phoenix
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/evaluation/pre-built-metrics
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/evaluation/pre-built-metrics/precision-recall-fscore
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/datasets-and-experiments/how-to-experiments/splits
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/datasets-and-experiments/tutorial/run-experiments-with-llm-judge
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/tracing/concepts-tracing/annotations-concepts
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/integrations/developer-tools/skills
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/release-notes/09-2025/09-27-2025-dataset-splits
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/release-notes/10-2025/10-20-2025-splits
    read: 2026-12-02
  - url: https://arize.com/docs/phoenix/release-notes/12-2025/12-01-2025-splits-on-experiments-table
    read: 2026-12-02
license: Elastic-2.0
related: [landscape-overview]
---

# Arize Phoenix

## What it is

Arize's AI observability platform, with OpenTelemetry-based tracing, a server and UI, and an evals library, in Python and TypeScript packages. The server (`arize-phoenix`) and the evals library (`arize-phoenix-evals`) are source-available under Elastic License 2.0; the client (`arize-phoenix-client`) and the OpenTelemetry package (`arize-phoenix-otel`) are Apache-2.0. The frontmatter `license` field covers the server and the evals library.

## Core abstraction

`arize-phoenix-evals`: evaluators built with `create_classifier()` and run **over a dataframe of traces** with `evaluate_dataframe()`

## Where it sits

Application evals (relevance, hallucination, toxicity, retrieval quality)

Local-first: `pip install arize-phoenix` and `phoenix serve` run it on your own machine. The README says basic web analytics are collected by default, with no trace data or evaluation results, and that `PHOENIX_TELEMETRY_ENABLED=false` turns them off.

## Maturity

As of 2026-12-02: very active. The repository has 12,525 stars and was pushed that day. On PyPI the server package `arize-phoenix` is at 22.1.0 (2026-11-26), the client `arize-phoenix-client` at 3.8.0 (2026-11-23), `arize-phoenix-evals` at 3.10.0 (2026-11-10) and `arize-phoenix-otel` at 0.17.3 (2026-11-06).

## Biggest complaint

This entry's own reading: the licence is easy to misread. Arize's licence page says Phoenix "is released under the Elastic License 2.0 (ELv2)" and also calls it "a fully open-source platform". Elastic's announcement of that licence, dated 2021-02-02, says Elastic is "not claiming that either SSPL or the Elastic License are OSI-approved licenses". It gives the licence "only three high-level limitations", worded for Elastic's own products: a licensee cannot provide the products to others as a managed service, circumvent the licence-key functionality or remove or obscure features protected by licence keys, or remove or obscure any licensing, copyright or other notices. A request to relicense the client for compatibility with open-source projects (issue #9890) was closed on 2025-11-19, and PyPI now lists `arize-phoenix-client` as Apache-2.0, and `arize-phoenix` and `arize-phoenix-evals` as ELv2. Arize's licence page names no package.

## Relation to axial

Phoenix stores traces, takes human annotations on spans, and runs LLM evaluators from the `arize-phoenix-evals` library or server-side on datasets. For judge alignment, the step `axial judge` and `axial align` perform, it has cookbook tutorials built on datasets and experiments and, since 2026-11-25, an agent skill in its repository. The docs index lists no product page for the step, the docs' Skills page still counts five skills and leaves this one out, and the page on server-side LLM evaluators does not mention human labels.

"Creating a Custom LLM Evaluator with a Benchmark Dataset" (Python) has you annotate spans in the UI, build a dataset from the annotated spans, and run the judge prompt over it as an experiment whose evaluator checks the judge's label against the annotation. You then edit the prompt and compare the runs, and the page says each run reports how often the judge's label matched the human one. "Aligning LLM Evals with Human Feedback" (TypeScript) uses three labels kept in each dataset example's metadata, with an evaluator that scores 1 when the judge matches the label and 0 when it does not. "LLM-as-a-Judge Prompt Optimization" tries prompt techniques on a dataset of 30 responses with ground-truth scores out of 10, and counts a judge score within 2 of the ground truth as correct. A fourth cookbook, "Code Readability Evaluation", runs a judge over a benchmark with human readability labels and prints a classification report and a normalized confusion matrix. The page on custom evaluators gives the same loop in three lines: test the judge on a labelled ground-truth set, work out F1, precision and recall, then change the prompt and test again. None of these pages holds examples out, although Phoenix datasets have splits and the splits page names a use for them: one split for few-shot examples and a disjoint one for evaluation.

The `phoenix-judge-alignment` skill is a set of instructions for a coding agent. It sits in the repository's `skills/` folder and again under the server's MCP skills folder, `src/phoenix/server/mcp/skills`. It has the agent join human annotations and judge verdicts on the same record, treat the failure as the positive class by default, and report recall, false-positive rate, precision and the false-discovery share with the counts behind each. It warns that accuracy alone hides a judge that flags almost nothing when failures are rare. When a judge is being improved, it says to separate tuning records from the final check before looking at judge output, to keep held-out records out of the prompt, and to score the holdout once. It calls a stratified holdout of 20% to 33% common when the dataset is large enough and suggests cross-validation for a small one. For the decision it uses the tolerance the user states and reports an interval with the estimate (its Python reference gives a 95% Wilson interval). Without a stated tolerance it has the agent choose a bar from the cost of misses and wrong flags, and offers recall and precision of 80% on held-out records as "a starting benchmark, not a universal gate", and it says "'Not yet' is a valid answer". Kappa appears only as agreement between two reviewers.

With the skill, Phoenix describes the method axial implements: failure as the positive class, rates beyond raw agreement, a held-out set scored once, and a bar chosen before the judge is trusted. The two differ in enforcement. In Phoenix the method is advice to an agent, and nothing read stops a judge that falls short from being used. The alignment tutorials still report raw agreement on the examples the prompt was tuned on, and the Python one says there is no universal pass mark. In axial the method is code: `axial align` reports TPR and TNR beside raw agreement, `axial split` freezes the test split, and `axial promote` refuses a judge whose test TPR or TNR falls below the threshold.

A second skill, `phoenix-error-analysis`, covers the steps before a judge exists, which `axial sample`, `axial annotate` and `axial taxonomy` perform. The agent reads sampled traces, spans or sessions and writes one note for each problem to the Phoenix server, marked as an LLM annotation, until new notes stop turning up. It then groups the notes into a few annotations, each asking one question with two to four labels, and counts the labels. Here the agent writes the open codes itself, where Langfuse's skill leaves that reading to the user (see [Langfuse](langfuse.md)).

No dependency. Code that reads traces out of a running Phoenix server needs only the Apache-2.0 client as a dependency. The server it talks to stays ELv2, and so does `arize-phoenix-evals`, Phoenix's own judge library.

## Corrections

2026-11-17: the 2026-09-17 version said the issue asking Arize to relicense the client was open, and gave the whole project as Elastic License 2.0. The issue was closed on 2025-11-19. The client and the OpenTelemetry package are Apache-2.0, and the server and the evals library are ELv2. The description, What it is, Biggest complaint and Relation to axial now say so.

2026-11-25: Relation to axial said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith's Align Evals has done so since 2025-07-29; see [LangSmith](langsmith.md). Only that claim was rechecked. This entry's own sources were not read again, so `updated` keeps its date.

2026-11-30: Relation to axial said that Phoenix, like the other platforms it named, leaves the alignment step to be done by hand, and the 2026-11-25 note left that unchecked for Phoenix. Checked on 2026-11-30: Phoenix's docs carry cookbook tutorials that score a judge against human annotations as an experiment and iterate on the prompt, and no product feature for it. Relation to axial was a paragraph shared with five other entries; it is now specific to Phoenix. Only the judge-alignment claim was checked, against the six sources dated 2026-11-30. This entry's seven earlier sources were not read again, so `updated` keeps its date.

2026-12-02: every source was read again in full on this date and eighteen were added, so `updated` moves. The 2026-11-30 note said Phoenix has "no product feature" for judge alignment. Phoenix's repository has carried a `phoenix-judge-alignment` agent skill since 2026-11-25, five days before that check. The check read the docs index, which does not list the skill, and did not read the repository README, which does. Relation to axial now describes the skill, drops "axial differs in three ways", which held only against the tutorials, and adds the `phoenix-error-analysis` skill. It also corrects two details about the TypeScript tutorial: its labels sit in dataset metadata, and its page shows a 1 or 0 per example without stating a rate. It no longer says the readability cookbook "tunes nothing": the notebook behind the page, which was opened and is not a listed source, invites changes to its template. The description called Phoenix a library and now says platform, as What it is does.

Three older claims changed. Core abstraction gave `llm_classify()` as the example; `arize-phoenix-evals` 3.10.0 does not export it, and its README builds evaluators with `create_classifier()`. Where it sits said "with no account required", which no source read states, and now mentions the default telemetry. Maturity carried versions from 2026-11-11. Not changed: Biggest complaint says Elastic License 2.0 "isn't OSI-approved", which no listed source states.

2026-12-10: Biggest complaint said Elastic License 2.0 "isn't OSI-approved", and the 2026-12-02 note recorded that no listed source states it. Elastic's announcement of the licence is now a source, read in full on this date. It says Elastic is not claiming the licence is OSI-approved, which is as far as Biggest complaint now goes, and it lists the three limits the section repeats. The section also opened "License confusion: people call it open source, but the server and the evals library ship under Elastic License 2.0". It named nobody, and its "but" set open source against the licence, which no source read does. It now quotes Arize's licence page, read again in full on this date, for both the licence and the words "fully open-source", and marks the judgment that the licence is easy to misread as this entry's own. The sentence that the licence page gives Phoenix as a whole as ELv2 and names no package is cut to "names no package" and moved to the end of the section, since the opening now quotes the page for the licence. No other source was read again. `updated` moves because the body changed.

The description left out the two agent skills that fill most of Relation to axial. It now names them, and to stay within 160 characters it drops "OpenTelemetry-based" and the OpenTelemetry package, both of which What it is still carries.
