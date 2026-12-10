---
name: langsmith
description: LangChain's closed tracing and eval platform; Align Evals scores a judge against human labels, and Engine clusters trace failures into issues
shelf: landscape
updated: 2026-12-04
sources:
  - url: https://docs.langchain.com/langsmith/evaluation
    read: 2026-12-02
  - url: https://docs.langchain.com/langsmith/improve-judge-evaluator-feedback
    read: 2026-11-25
  - url: https://www.langchain.com/blog/introducing-align-evals
    read: 2026-11-25
  - url: https://docs.langchain.com/langsmith/tuned-evaluators
    read: 2026-11-25
  - url: https://docs.langchain.com/langsmith/insights
    read: 2026-11-25
  - url: https://docs.langchain.com/langsmith/engine
    read: 2026-11-25
  - url: https://docs.langchain.com/langsmith/engine-issues
    read: 2026-11-25
  - url: https://www.langchain.com/blog/introducing-langsmith-engine
    read: 2026-11-25
  - url: https://www.langchain.com/blog/new-in-langsmith-engine-2x-better-issue-detection
    read: 2026-11-25
  - url: https://www.langchain.com/blog/introducing-context-hub
    read: 2026-11-25
  - url: https://www.langchain.com/pricing
    read: 2026-11-25
  - url: https://github.com/langchain-ai/openevals
    read: 2026-12-02
  - url: https://pypi.org/project/langsmith/
    read: 2026-11-25
  - url: https://pypi.org/project/openevals/
    read: 2026-11-25
  - url: https://pypi.org/project/agentevals/
    read: 2026-11-25
  - url: https://www.braintrust.dev/articles/langsmith-alternatives-2026
    read: 2026-12-02
license: proprietary
related: [landscape-overview]
---

# LangSmith

## What it is

LangChain's proprietary platform for tracing, evaluating and deploying LLM applications and agents. It is sold as a hosted service, with hybrid and self-hosted deployment on the Enterprise plan. The frontmatter `license` field covers the platform.

Two open packages sit beside it, both MIT on PyPI. `langsmith` is the client. `openevals` is a library of prebuilt evaluators. Among the evaluators its README documents are LLM-as-judge with prebuilt prompts, structured-output and code checks, agent trajectory match, exact match, Levenshtein distance, embedding similarity, RAG evaluators and simulated multi-turn conversations. Its quickstart sets an OpenAI API key and does not mention LangSmith. A later section shows how to log evaluator results to LangSmith to track experiments over time.

Three platform features bear on error analysis. Align Evals (2025-07-29) scores a judge against human labels, Insights sorts traces into categories, and Engine (public beta from 2026-05-13) is an agent that finds recurring failures in traces and proposes fixes. Context Hub (2026-05-13) stores and versions agent context files such as `AGENTS.md` and skills, and has no eval function.

## Core abstraction

An evaluator scores a run. The docs list four kinds: human review, code rules, LLM-as-judge and pairwise comparison. Offline, evaluators run over a `Dataset` to produce an experiment, through the `evaluate` function or the pytest, Vitest and Jest integrations. Online, they run on production traces under filters and a sampling rate.

Engine adds a second unit, the issue: a group of traces that share a failure pattern, with a diagnosis, the traces as evidence, a failure category and a proposed fix.

## Where it sits

Application evals, and since Engine, automated triage of production failures.

Everything except the two open packages needs a LangSmith account. The Developer plan is free for one seat and includes 5,000 base traces a month; tracing, online and offline evals, datasets and annotation queues are on every plan. Plus costs $39 per seat per month and adds Insights and Engine. Self-hosted and hybrid deployment are Enterprise only. Engine is billed by usage at $1 per LangChain Standard Unit, with a default cap of 750 units a month for an organisation until an admin changes it.

## Maturity

As of 2026-11-25: very active. `langsmith` 0.16.2 was released on 2026-11-24 and `openevals` 0.2.5 on 2026-11-12. `agentevals`, which the `openevals` README points to for evals specific to agents, last released 0.0.9 on 2025-07-24.

Engine launched in public beta on 2026-05-13. LangChain's post of 2026-08-25 says it had by then scanned over 60 million traces and found more than 20,000 issues, and that it reached self-hosted deployments with that release; those are the vendor's figures. The docs mark its fix validation and red teaming as beta and LangSmith Cloud only.

## Biggest complaint

The open parts are a client and an evaluator library. Datasets, annotation queues, Align Evals, Insights and Engine all run inside the platform, and running the platform on your own infrastructure takes an Enterprise contract.

Braintrust, a competitor, lists further limits in its article of 2026-06-21. It says LangSmith is built around LangChain, so other stacks need more instrumentation work, although the article's own comparison table calls LangSmith framework-agnostic with OpenTelemetry support and gives LangChain and LangGraph only the deepest zero-config integration. It also says cost rises with seats, and that evaluation results appear in dashboards without blocking a deploy. The same article says teams must connect production failures to test datasets by hand, which Engine's proposed dataset examples now cover in part.

## Relation to axial

LangSmith has a counterpart for several steps of axial's loop: annotation queues for labelling, Align Evals for judge alignment, and Insights and Engine where axial has open coding and the taxonomy.

Align Evals (the docs call the feature Align Evaluator) is a guided judge-alignment flow. You pick experiments or runs, label them in an annotation queue, run a judge prompt over the labelled examples in an evaluator playground, read an alignment score, inspect the examples where judge and human disagree, edit the prompt and run it again. LangChain's launch post credits Eugene Yan's AlignEval article. This is the step `axial judge` and `axial align` perform, and the docs page differs from axial in three ways. The alignment score is the percentage of examples where the judge matches the human label, with no TPR, TNR or interval; axial prints TPR and TNR beside raw agreement because at a 5% failure rate a judge that always passes scores 95%. The docs do ask for labels balanced between 0 and 1, which limits that problem. The prompt is tuned and scored on the same labelled examples, and the page's answer to overfitting is to add more labelled examples and test again; axial freezes the test split and promotes on it. The page describes no bar a judge must clear before it is saved and used; `axial promote` refuses a judge whose test TPR or TNR falls below the threshold. The docs suggest starting with at least 20 labelled examples. The launch post listed analytics on evaluator performance over time and automatic prompt optimisation as next steps, and the alignment docs page describes neither.

Tuned Evaluators (public beta, Plus and Cloud Enterprise plans in the US) are judges whose prompt and model LangChain writes and maintains. The first, Perceived Error, flags threads where the user appears to perceive a mistake. Its docs page gives no figures for agreement with human labels.

Insights and Engine stand where axial has open coding and the taxonomy, and in both a model names the failure modes. Insights summarises a sample of recent traces (up to 500 from the last 7 days by default), groups the summaries into categories and subcategories, and assigns new conversations to them; the top-level categories can be suggested by the model or set by hand, up to 10. Engine scans a tracing project on a schedule, clusters failures into issues and diagnoses them, reading the source code when a repository is connected. It proposes a fix, as a pull request when a repository is connected, and dataset examples whose reference outputs are assertions a person can edit in an annotation queue. The launch post says it also proposes an online evaluator for each issue. People feed Engine before a scan and judge it after. Annotation-queue scores, user ratings and traces flagged by hand with a note are among the signals it uses to pick traces, and closing an issue, changing its priority or marking it Incorrectly Flagged becomes a rule for later scans. axial expects a person to write the open codes during review, though it does not check who wrote them, and `axial taxonomy` only proposes failure modes from those codes, after at least 30. The Insights and Engine docs describe no measurement, against human labels on your own traces, of how often the categories or issues are right. LangChain measures Engine's detection on IssueBench, a benchmark of its own.

Traces leave LangSmith for axial as JSONL or CSV through `axial ingest`. No dependency.

## Corrections

2026-11-25: the 2026-09-17 version said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith has shipped one, Align Evals, since 2025-07-29, so the claim was already wrong for LangSmith when it was written. That version also left out Insights and Engine, and Relation to axial was a paragraph shared with five other entries; it is now specific to LangSmith. The earlier Biggest complaint said LangSmith's docs imply it can be used as a self-contained local open-source tool. No source read on 2026-11-25 says that, and the section now states what the pricing page and Braintrust's article say. The earlier description placed the open evaluators in the client libraries; this version names `openevals`, and the evaluator classes in `langchain` were not rechecked.

2026-12-04: Relation to axial said axial freezes a dev and test split. Only the test split is write-once: `Splits.save` refuses a test list that differs from the saved one, and it does not guard the train or dev lists. The sentence now says the test split, as the other platform entries do. This corrects a claim about axial, and no source was read again. `updated` moves because the body changed.
