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
  - url: https://langfuse.com/docs/evaluation/scores/score-analytics
    read: 2026-11-30
  - url: https://langfuse.com/changelog/2025-11-07-score-analytics-multi-score-comparison
    read: 2026-11-30
  - url: https://langfuse.com/guides/llm-as-a-judge-calibration-skill
    read: 2026-11-30
  - url: https://github.com/langfuse/skills/blob/main/skills/langfuse/references/judge-calibration.md
    read: 2026-11-30
  - url: https://github.com/langfuse/skills/blob/0dcae1e/skills/langfuse/references/judge-calibration.md
    read: 2026-11-30
  - url: https://github.com/langfuse/skills/commits/main/skills/langfuse/references/judge-calibration.md
    read: 2026-11-30
  - url: https://github.com/langfuse/langfuse-docs/commits/main/content/guides/llm-as-a-judge-calibration-skill.mdx
    read: 2026-11-30
  - url: https://langfuse.com/docs/evaluation/evaluation-methods/annotation-queues
    read: 2026-11-30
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

Langfuse stores traces, runs datasets and experiments, and runs LLM-as-a-judge evaluators beside human annotation queues. For judge alignment, the step `axial judge` and `axial align` perform, it has an analytics view in the product and a workflow in its agent skill. Its annotation queue page lists judge alignment as a use of queues and links to both.

Score Analytics (beta, launched 2025-11-07) compares two scores of the same type attached to the same traces, observations, sessions or dataset run items. Its docs give a human annotation score against a judge score as a use case. For boolean and categorical scores it shows a confusion matrix, Cohen's kappa, an F1 score and overall agreement; for numeric scores, Pearson and Spearman correlation, MAE and RMSE. The page lists no TPR or TNR, although both can be worked out from the 2×2 matrix. It compares whatever objects carry both scores, has no notion of a split, and nothing in it stops a judge from running.

The calibration workflow is a reference file in the Langfuse agent skill, added on 2026-05-21, with a guide on langfuse.com from 2026-05-26. A coding agent such as Claude Code, Cursor or Codex runs it, using the Langfuse CLI and the Experiments SDK. A dataset holds examples with the label you expect, the judge prompt is stored in Prompt Management, and the agent runs the prompt over every dataset item as an experiment. It then reports accuracy, shows every mismatch in a table, proposes a prompt change for the user to approve, and runs again. The skill file as read on 2026-11-30, last revised on 2026-09-24, reports accuracy only. It tells the agent to treat 85% overall as quite good when accuracy is also acceptable in every category, and to deploy the judge only after the user approves it. The guide still describes the skill as first published. That version offered a simple mode (accuracy) and an advanced mode with a confusion matrix, precision, recall, F1, TPR and TNR, kept train, dev and test apart when the dataset carried split labels, and set a target of TPR and TNR above 0.90, which the guide's sample report checks. The 0.90 target left the skill file on 2026-08-07 and the two modes on 2026-09-24.

axial differs in three ways. The current skill reports accuracy, and kappa sits in a separate view; axial prints TPR and TNR beside raw agreement because at a 5% failure rate a judge that always passes scores 95%. The skill does ask for calibration data with a good distribution across every possible outcome, which limits that problem. The current skill tunes the prompt and scores it on the same dataset; axial freezes a dev and test split and promotes on test. The check before deployment is the user's approval, written as an instruction to an agent; `axial promote` refuses a judge whose test TPR or TNR falls below the threshold.

No dependency.

## Corrections

2026-11-25: Relation to axial said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith's Align Evals has done so since 2025-07-29; see [LangSmith](langsmith.md). Only that claim was rechecked. This entry's own sources were not read again, so `updated` keeps its date.

2026-11-30: Relation to axial said the most Langfuse offers is annotation queues and LLM judges side by side, and that people otherwise do the alignment step by hand. Langfuse has had Score Analytics since 2025-11-07 and a judge calibration workflow in its agent skill since 2026-05-21, so the claim was already wrong for Langfuse when it was written on 2026-09-17. Relation to axial was a paragraph shared with five other entries; it is now specific to Langfuse. Only the judge-alignment claim was checked, against the eight sources dated 2026-11-30. This entry's two earlier sources were not read again, so `updated` keeps its date.
