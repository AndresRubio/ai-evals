---
name: opik
description: Comet's open-source observability and evaluation platform with pytest integration and a prompt optimizer
shelf: landscape
updated: 2026-12-04
sources:
  - url: https://github.com/comet-ml/opik
    read: 2026-12-02
  - url: https://pypi.org/project/opik/
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/llms.txt
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/evaluation/judge_alignment
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/evaluation/custom_llm_judge_metrics
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/evaluation/annotation_queues
    read: 2026-12-02
  - url: https://github.com/comet-ml/opik/commits/main/apps/opik-documentation/documentation/fern/docs-v2/evaluation/judge_alignment.mdx
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/evaluation/concepts
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/evaluation/metrics/llm_juries
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/production/online-evaluation/rules
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/tracing/advanced/annotate_traces
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/administration/workspace-settings/feedback_definitions
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/development/optimization-runs/optimization/define_datasets
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/development/optimization-runs/optimization/define_metrics
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/development/optimization-runs/optimization/optimize_prompts
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/development/optimization-runs/optimization/concepts
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/development/optimization-runs/algorithms/overview
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/development/optimization-runs/algorithms/metaprompt_optimizer
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/development/optimization-runs/faq
    read: 2026-12-02
  - url: https://www.comet.com/docs/opik/development/optimization-runs/optimization_studio
    read: 2026-12-02
  - url: https://github.com/comet-ml/opik-skills
    read: 2026-12-02
  - url: https://github.com/comet-ml/opik-skills/commits/main
    read: 2026-12-02
  - url: https://github.com/comet-ml/opik-skills/blob/main/skills/opik-evaluate/SKILL.md
    read: 2026-12-02
  - url: https://github.com/comet-ml/opik-skills/blob/main/skills/opik-evaluate/references/validate-evaluator.md
    read: 2026-12-02
  - url: https://github.com/comet-ml/opik-skills/blob/main/skills/opik-evaluate/references/error-analysis.md
    read: 2026-12-02
  - url: https://github.com/comet-ml/opik-skills/blob/main/skills/opik-verify/SKILL.md
    read: 2026-12-02
  - url: https://github.com/comet-ml/opik-skills/commits/main/skills/evaluate/references/error-analysis.md
    read: 2026-12-04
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

Free to self-host as the full platform under Apache-2.0, by its README; Comet also runs it as a cloud service

## Maturity

As of 2026-12-02: very active. The repository has 23,550 stars and was pushed that day, and PyPI `opik` 2.4.4 was released that day. The README sets Opik against "closed platforms whose self-hosted deployment requires an Enterprise plan" and says Opik "can be deployed without a commercial license".

## Biggest complaint

This entry's own judgment from 2026-09-17, which no listed source carries and which was not checked again: a younger platform than LangSmith and Langfuse, with a smaller integration ecosystem and fewer community answers, though its open-source licensing is simpler.

## Relation to axial

Opik stores traces, runs datasets and experiments, and runs LLM judges as metrics and as online evaluation rules, beside annotation queues. For judge alignment, the step `axial judge` and `axial align` perform, it has two linked docs tutorials and, in a separate repository, an agent skill. The tutorials were added to the docs on 2026-10-22, in one commit titled "[NA] [DOCS] Add judge metric and judge alignment tutorials (#8993)".

The first, "Defining and evaluating custom LLM-as-a-judge metrics", has reviewers score an experiment's traces in an annotation queue, shows the judge and human scores as columns side by side, and gives a snippet that prints the mean absolute gap between the two and how many traces fall within 0.25. The second, "Aligning judge metrics with human scores", builds a dataset from the queue and hands the judge's rubric to the `opik-optimizer` package. Its `MetaPromptOptimizer` has a model propose rewrites of the rubric and scores each candidate by `1 - |judge - human|`. The tutorial saves the rewritten rubric as a new prompt version only if agreement went up, scores the logged experiment again with it, and has you create an online evaluation rule from it by hand. The annotation queue page adds that a custom annotator view can hide judge scores behind a Reveal button, so annotators give their own verdict first.

axial differs from the tutorials in three ways. Scores in the tutorials are numbers from 0 to 1 and the measure is the gap between them, with no TPR, TNR or kappa; an axial judge answers one binary question per trace, and axial prints TPR and TNR beside raw agreement because at a 5% failure rate a judge that always passes scores 95%. The optimizer scores candidates on the same 10 items it learns from, and the page warns that a gain there does not show the judge generalizes. The optimizer's own docs describe a validation dataset for ranking candidates and an optional held-out test set for a final check, neither of which the tutorial uses. The optimizer's FAQ says that without a validation dataset it uses the same data for training and validation, "which may lead to overfitting"; axial freezes the test split and promotes on it. The tutorial saves a rubric whenever agreement improved on the starting prompt and its placeholders survived, and none of the 16 docs pages read describes a bar a judge must clear before a rule uses it; `axial promote` refuses a judge whose test TPR or TNR falls below the threshold.

The skill is in `comet-ml/opik-skills` (Apache-2.0), which its README calls the "Official Opik skill pack for coding agents" and says is generated from `comet-ml/opik-mcp`. None of the 16 docs pages read mentions it, though the docs index and the main repository's README both point to Opik skills for coding agents. Since 2026-08-25 the pack has carried a `validate-evaluator` reference, in the skill now named `opik-evaluate`. That file starts from about 100 traces with binary Pass or Fail labels from a domain expert, balanced between the two. The agent splits them into train (10 to 20%, the source of the judge prompt's few-shot examples), dev and test (40 to 45% each), tunes the judge on dev and runs it "exactly once" on the held-out test set. The measure is TPR and TNR, with Pass as the positive class; the file rules out raw accuracy and keeps Cohen's kappa for agreement between two human annotators. Its stopping criteria for the tuning are a target above 90% for both rates and a minimum above 80%. As an optional step it corrects a pass rate measured on production traces for the judge's errors, with the Rogan-Gladen formula, and it puts a bootstrap interval on the result.

An `error-analysis` reference, in the same skill since 2026-08-25, covers the steps `axial sample`, `axial annotate` and `axial taxonomy` perform. The agent presents about 100 traces to the user, who judges each one pass or fail and says what went wrong. Grouping starts after 30 to 50 reviewed traces, a model may propose groups only from that point, and the agent is told "Do NOT start with a pre-defined failure list." The skill's main file is looser than its reference and has the agent itself read the traces: "Categorize what goes wrong and how often". A third piece, the `opik-verify` skill, in the pack since 2026-09-21, turns a comparison of two runs into a verdict under a policy file. The policy's `judge_validated` flag defaults to false, and while it is false a run that passes every other criterion gets `needs_review` and never `ship`. The skill calls the flag "deliberately a human edit, never something this skill sets on its own". No TPR or TNR figure is attached to it.

With the skill, Opik describes the method axial implements: binary verdicts, TPR and TNR, a test set scored once, and a judge that does not gate a release until it has been validated. The two differ in enforcement. The skill is instructions to a coding agent, the flag is set by hand, and nothing in the files read checks that a validation happened or what it showed. `axial promote` works from the test figures and refuses a judge whose test TPR or TNR falls below the threshold.

No dependency.

## Corrections

2026-11-25: Relation to axial said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith's Align Evals has done so since 2025-07-29; see [LangSmith](langsmith.md). Only that claim was rechecked. This entry's own sources were not read again, so `updated` keeps its date.

2026-11-30: Relation to axial said the most Opik offers is annotation queues and LLM judges side by side, and that people otherwise do the alignment step by hand. Opik's docs have carried a judge-alignment tutorial since 2026-10-22, after this entry was written, so the claim went out of date then. Relation to axial was a paragraph shared with five other entries; it is now specific to Opik. Only the judge-alignment claim was checked, against the six sources dated 2026-11-30. This entry's two earlier sources were not read again, so `updated` keeps its date.

2026-12-02: every source was read again in full on this date and eighteen were added, so `updated` moves. The 2026-11-30 note described the docs tutorials and nothing else. The `comet-ml/opik-skills` repository has carried a reference for validating a judge against human labels since 2026-08-25, before this entry was first written. Relation to axial now describes it, with the pack's error-analysis reference and the `judge_validated` flag in `opik-verify`. What the entry said about the tutorials held. Two points were made more exact: the held-out test set in the optimizer's docs is optional, and the optimizer's FAQ is now cited for what happens without a validation dataset.

Three older claims changed. Maturity gave "20k+ stars", which is the README's own figure; the repository had 23,550 on this date. Maturity also put "true open source" in quotation marks and called Opik a "leading" alternative, and the README uses neither phrase, so the section now quotes what the README does say. Biggest complaint has no source and could not be checked, and now says so.

2026-12-04: Relation to axial gave no date for the `error-analysis` reference, and the [overview entry](landscape-overview.md) says the reference is older than the overview's update of 2026-10-29. The commit list for the file's first path, `skills/evaluate/references/error-analysis.md`, shows it reached the pack on 2026-08-25 and moved to `skills/opik-evaluate/` on 2026-08-28. Only those dates were checked, against the one source dated 2026-12-04. The other sources were not read again. `updated` moves because the body changed.
