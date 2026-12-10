---
name: langfuse
description: Tracing and eval platform, MIT except its ee folders; Score Analytics can compare judge and human scores; agent skill for judge calibration and error analysis
shelf: landscape
updated: 2026-12-10
sources:
  - url: https://langfuse.com/blog/2025-06-04-open-sourcing-langfuse-product
    read: 2026-12-02
  - url: https://github.com/langfuse/langfuse
    read: 2026-12-02
  - url: https://github.com/langfuse/langfuse-python
    read: 2026-12-02
  - url: https://pypi.org/project/langfuse/
    read: 2026-12-02
  - url: https://pypi.org/project/langfuse/4.0.0/
    read: 2026-12-02
  - url: https://langfuse.com/self-hosting
    read: 2026-12-02
  - url: https://langfuse.com/llms.txt
    read: 2026-12-02
  - url: https://langfuse.com/docs/evaluation/scores/score-analytics
    read: 2026-12-02
  - url: https://langfuse.com/changelog/2025-11-07-score-analytics-multi-score-comparison
    read: 2026-12-02
  - url: https://langfuse.com/docs/evaluation/evaluation-methods/llm-as-a-judge
    read: 2026-12-02
  - url: https://langfuse.com/docs/evaluation/evaluation-methods/annotation-queues
    read: 2026-12-02
  - url: https://langfuse.com/docs/evaluation/more/agentic-access
    read: 2026-12-02
  - url: https://langfuse.com/resources/engineering/llm-evaluation-strategy
    read: 2026-12-02
  - url: https://langfuse.com/guides/llm-as-a-judge-calibration-skill
    read: 2026-12-02
  - url: https://langfuse.com/guides/cookbook/error-analysis-llm-applications
    read: 2026-12-02
  - url: https://github.com/langfuse/skills/blob/main/skills/langfuse/SKILL.md
    read: 2026-12-02
  - url: https://github.com/langfuse/skills/blob/main/skills/langfuse/references/judge-calibration.md
    read: 2026-12-02
  - url: https://github.com/langfuse/skills/blob/0dcae1e/skills/langfuse/references/judge-calibration.md
    read: 2026-12-02
  - url: https://github.com/langfuse/skills/commits/main/skills/langfuse/references/judge-calibration.md
    read: 2026-12-02
  - url: https://github.com/langfuse/skills/blob/main/skills/langfuse/references/error-analysis.md
    read: 2026-12-02
  - url: https://github.com/langfuse/skills/commits/main/skills/langfuse/references/error-analysis.md
    read: 2026-12-02
  - url: https://github.com/langfuse/langfuse-docs/commits/main/content/guides/llm-as-a-judge-calibration-skill.mdx
    read: 2026-12-02
license: MIT
related: [landscape-overview]
---

# Langfuse

## What it is

Open-source platform for tracing, datasets, evals and prompt management, self-hostable. Its README calls it an "open source AI engineering platform for agent evals and observability".

## Core abstraction

A `Dataset` of examples + evaluators defined via SDK/UI (LLM-as-judge, code evaluators) or run through experiments

## Where it sits

Application evals

Self-hosted Langfuse depends only on open-source components and can run locally, in your cloud or on-premises, with internet access optional. As of June 2025 **all product features, including evals, are MIT-licensed**. Commercially licensed code is limited to features for enterprise security and platform teams, of which the announcement names SCIM, audit logs and data retention policies. The README says the repository is MIT licensed except for its `ee` folders.

## Maturity

As of 2026-12-02: very active. The repository has 38,124 stars and was pushed that day. The README says Langfuse has been part of ClickHouse since January 2026. The Python SDK's README says v4 was the rewrite, released in March 2026 (4.0.0 reached PyPI on 2026-03-10), and that v5 is the current major version; PyPI has 5.3.0, released on 2026-12-02.

## Biggest complaint

This entry's own judgment; no user complaint is sourced. A production self-hosted Langfuse is a lot to run for a team that only wants to run an eval and see a score: two application containers, PostgreSQL, ClickHouse, Redis or Valkey, and S3-compatible blob storage. The README says Docker Compose brings it up on one machine in five minutes, and the self-hosting page lists that option for local use and testing, without high availability, scaling or backups. The docs index names two lighter routes: Langfuse Cloud, whose Hobby plan is free, and langfuse-lite, a local emulator in beta that runs without Docker.

## Relation to axial

Langfuse stores traces, runs datasets and experiments, and runs LLM-as-a-judge evaluators beside human annotation queues. For judge alignment, the step `axial judge` and `axial align` perform, it has an analytics view in the product and a workflow in its agent skill. Its annotation queue page lists judge alignment as a use of queues and links to both.

Score Analytics (beta, launched 2025-11-07) compares two scores of the same type attached to the same traces, observations, sessions or dataset run items. Its docs give a human annotation score against a judge score as a use case. For boolean and categorical scores it shows a confusion matrix, Cohen's kappa, an F1 score and overall agreement; for numeric scores, Pearson and Spearman correlation, MAE and RMSE. The page lists no TPR or TNR, although both can be worked out from the 2×2 matrix. It compares whatever objects carry both scores, has no notion of a split, and nothing in it stops a judge from running.

The calibration workflow is a reference file in the Langfuse agent skill, added on 2026-05-21, with a guide on langfuse.com from 2026-05-26. A coding agent such as Claude Code, Cursor or Codex runs it, using the Langfuse CLI and the Experiments SDK. A dataset holds examples with the label you expect, the judge prompt is stored in Prompt Management, and the agent runs the prompt over every dataset item as an experiment. It then reports accuracy, shows every mismatch in a table, proposes a prompt change for the user to approve, and runs again. The skill file as read on 2026-12-02, last revised on 2026-09-24, reports accuracy only. It tells the agent to treat 85% overall as quite good when accuracy is also acceptable in every category, and to deploy the judge only after the user approves it. The guide still describes the skill as first published. That version offered a simple mode (accuracy) and an advanced mode with a confusion matrix, precision, recall, F1, TPR and TNR, kept train, dev and test apart when the dataset carried split labels, and set a target of TPR and TNR above 0.90, which the guide's sample report checks. The 0.90 target left the skill file on 2026-08-07 and the two modes on 2026-09-24. The guide ends with a check that continues after deployment: reviewers score a sample of the judged observations in an annotation queue, and Score Analytics compares their scores with the judge's.

axial differs in three ways. The current skill reports accuracy, and kappa sits in a separate view; axial prints TPR and TNR beside raw agreement because at a 5% failure rate a judge that always passes scores 95%. The skill does ask for calibration data with a good distribution across every possible outcome, which limits that problem. The current skill tunes the prompt and scores it on the same dataset; axial freezes the test split and promotes on it. The check before deployment is the user's approval, written as an instruction to an agent; `axial promote` refuses a judge whose test TPR or TNR falls below the threshold.

The same skill covers the steps before a judge exists, which `axial sample`, `axial annotate` and `axial taxonomy` perform. Its error-analysis reference, in the skill since 2026-04-17, sends the agent to Langfuse's error-analysis guide, which the reference sums up as sample selection, open coding, clustering, labelling and deciding what to fix. The agent creates the score configs, a sample and an annotation queue. The user reads the traces: the reference has them write what they observe in an `open_coding` field and set pass or fail, starting with about 50 examples, and tells the agent not to do that review on their behalf. The guide lets an LLM propose the first grouping of the notes and tells the user to review it. axial runs sampling, open coding and grouping as commands over local files, with a model proposing the taxonomy, and `axial taxonomy` refuses to run until 30 traces carry an open code, the default floor.

No dependency.

## Corrections

2026-11-25: Relation to axial said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith's Align Evals has done so since 2025-07-29; see [LangSmith](langsmith.md). Only that claim was rechecked. This entry's own sources were not read again, so `updated` keeps its date.

2026-11-30: Relation to axial said the most Langfuse offers is annotation queues and LLM judges side by side, and that people otherwise do the alignment step by hand. Langfuse has had Score Analytics since 2025-11-07 and a judge calibration workflow in its agent skill since 2026-05-21, so the claim was already wrong for Langfuse when it was written on 2026-09-17. Relation to axial was a paragraph shared with five other entries; it is now specific to Langfuse. Only the judge-alignment claim was checked, against the eight sources dated 2026-11-30. This entry's two earlier sources were not read again, so `updated` keeps its date.

2026-12-02: every source was read again in full on this date and twelve were added, so `updated` moves. Relation to axial gains two things: the error-analysis reference in the agent skill, which the 2026-11-30 check did not read, and the guide's advice to keep comparing a deployed judge with reviewers, which that check read and did not report. Its claims about Score Analytics and the calibration workflow held.

Five older passages changed or gained a source. Where it sits listed RBAC among the commercial features; the June 2025 announcement names SCIM, audit logs and data retention policies, and no source read mentions RBAC. Maturity said Langfuse was "backed by ClickHouse", where the README says it is part of ClickHouse. Maturity's "Python SDK rewritten (v4, Mar 2026)" was right and had no source; the SDK's README now carries it, and the section adds that v5 is current. Biggest complaint had no source: the self-hosting page now carries the list of components, and the judgment is marked as this entry's own. The description and What it is said "LLM engineering platform", a name the README no longer uses, and the description now mentions the `ee` folders that the MIT licence leaves out.

2026-12-04: Relation to axial dated its reading of the calibration skill file 2026-11-30. The source list dates the full read of that file 2026-12-02, and the sentence now gives that date. No source was read again for this note. `updated` moves because the body changed.

2026-12-09: the 2026-12-02 note said "Three older claims changed" and then listed five passages. It now counts five, two of which gained a source. No source was read again for this note. `updated` moves because the body changed.

2026-12-10: the description left out Score Analytics and the agent skill's judge-calibration and error-analysis references, which fill most of Relation to axial. It now names them. To stay within 160 characters it drops "Open-source AI engineering", "datasets", "annotation queues" and "since June 2025", all of which the body still carries. No source was read again for this note. `updated` moves because the description changed.
