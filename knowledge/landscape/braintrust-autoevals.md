---
name: braintrust-autoevals
description: Braintrust's closed eval platform and autoevals, its open scorer library for heuristic, embedding and LLM-judge scores
shelf: landscape
updated: 2026-12-09
sources:
  - url: https://github.com/braintrustdata/autoevals
    read: 2026-12-02
  - url: https://pypi.org/project/autoevals/
    read: 2026-12-02
  - url: https://docs.braintrust.dev/llms.txt
    read: 2026-12-02
  - url: https://docs.braintrust.dev/_llms/guides.txt
    read: 2026-12-02
  - url: https://docs.braintrust.dev/changelog
    read: 2026-12-02
  - url: https://docs.braintrust.dev/best-practices/scorers
    read: 2026-12-02
  - url: https://docs.braintrust.dev/best-practices/agents
    read: 2026-12-02
  - url: https://docs.braintrust.dev/evaluate
    read: 2026-12-02
  - url: https://docs.braintrust.dev/evaluate/write-scorers
    read: 2026-12-02
  - url: https://docs.braintrust.dev/evaluate/llm-as-a-judge
    read: 2026-12-02
  - url: https://docs.braintrust.dev/evaluate/autoevals
    read: 2026-12-02
  - url: https://docs.braintrust.dev/evaluate/playgrounds
    read: 2026-12-02
  - url: https://docs.braintrust.dev/evaluate/best-practices
    read: 2026-12-02
  - url: https://docs.braintrust.dev/evaluate/score-online
    read: 2026-12-02
  - url: https://docs.braintrust.dev/evaluate/compare-experiments
    read: 2026-12-02
  - url: https://docs.braintrust.dev/evaluate/interpret-results
    read: 2026-12-02
  - url: https://docs.braintrust.dev/annotate
    read: 2026-12-02
  - url: https://docs.braintrust.dev/annotate/labels
    read: 2026-12-02
  - url: https://docs.braintrust.dev/annotate/human-review
    read: 2026-12-02
  - url: https://docs.braintrust.dev/annotate/human-review/multiple-reviewers
    read: 2026-12-02
  - url: https://docs.braintrust.dev/annotate/human-review/score-traces
    read: 2026-12-02
  - url: https://docs.braintrust.dev/annotate/human-review/manage-review-work
    read: 2026-12-02
  - url: https://docs.braintrust.dev/annotate/datasets/use-in-evaluations
    read: 2026-12-02
  - url: https://docs.braintrust.dev/observe/topics/act-on-findings
    read: 2026-12-02
  - url: https://docs.braintrust.dev/loop
    read: 2026-12-02
  - url: https://docs.braintrust.dev/loop/get-started
    read: 2026-12-02
  - url: https://docs.braintrust.dev/cookbook/recipes/PrecisionRecall
    read: 2026-12-02
  - url: https://docs.braintrust.dev/cookbook/recipes/Loop
    read: 2026-12-02
  - url: https://docs.braintrust.dev/kb/scorer-overwriting-human-review-data-with
    read: 2026-12-02
  - url: https://www.braintrust.dev/encyclopedia/alignment
    read: 2026-12-02
  - url: https://github.com/braintrustdata/eval-library
    read: 2026-12-02
  - url: https://github.com/braintrustdata/eval-library/commits/main
    read: 2026-12-02
  - url: https://github.com/braintrustdata/eval-library/blob/main/skills/README.md
    read: 2026-12-02
  - url: https://github.com/braintrustdata/eval-library/blob/main/skills/braintrust-validate-eval-scorer/SKILL.md
    read: 2026-12-02
  - url: https://github.com/braintrustdata/eval-library/blob/main/skills/braintrust-validate-eval-scorer/references/validation-recipe.md
    read: 2026-12-02
  - url: https://github.com/braintrustdata/eval-library/blob/main/skills/braintrust-define-eval-release-gate/SKILL.md
    read: 2026-12-02
  - url: https://github.com/braintrustdata/eval-library/blob/main/skills/braintrust-discover-agent-failures/SKILL.md
    read: 2026-12-02
  - url: https://github.com/braintrustdata/eval-library/commits/main/discover-agent-failures
    read: 2026-12-04
license: proprietary
related: [landscape-overview]
---

# Braintrust / autoevals

## What it is

Braintrust = proprietary eval/observability platform; `autoevals` = its OSS scorer library (Python + TS). autoevals itself is MIT; the licence above is the platform's.

autoevals, the standalone OSS scorer library, is covered here with the platform it ships with.

## Core abstraction

An `Eval()` function: `data`, `task`, `scores[]` (autoevals scorers or custom)

## Where it sits

Application evals

`autoevals` is an open-source library that runs in your own code, and its README calls logging results to Braintrust optional. Its LLM scorers send requests to `OPENAI_BASE_URL` when that is set, then to `BRAINTRUST_AI_GATEWAY_URL`, and otherwise default to the Braintrust-hosted gateway, which authenticates with `BRAINTRUST_API_KEY`. The platform is a hosted service; the docs index lists SaaS and bring-your-own-cloud deployments. Both cookbooks read list a Braintrust account among what you need.

## Maturity

As of 2026-12-02: `autoevals` is active. Version 0.6.0 was released on 2026-11-27 and requires Python 3.10 or later; the README still says 3.9 or higher. The repository has 1,093 stars and was pushed on 2026-11-30.

## Biggest complaint

This entry's own judgment; no user complaint is sourced. The open part, `autoevals`, is a scorer library. Running evals, keeping datasets and reading dashboards, which is what people mean by "Braintrust", happen on the hosted platform, and the docs limit unlimited human review scorers and playground annotations to the Pro and Enterprise plans.

## Relation to axial

`autoevals` ships a catalogue of pre-named scorers. Its README lists LLM-as-a-judge scorers such as Factuality, Moderation, Security and Summarization, RAG scorers such as Faithfulness and Context precision, and heuristic ones such as Levenshtein distance and exact match. This is useful, but it presupposes that your failure modes are among the ones the catalogue names. The README also documents custom evaluation prompts, where you supply the prompt and the scoring yourself. axial starts before a scorer is named: open codes are written in `axial annotate` while reading traces, and `axial taxonomy` proposes failure modes from them.

The Braintrust platform stores traces, runs evals with scorers, and collects human review scores on the same rows. As read on 2026-12-02, its docs have no feature that reports how far a judge agrees with human labels, the step `axial judge` and `axial align` perform. They give the parts to assemble one: a way to run a scorer over labelled examples, advice, and a prompt for Loop, the agent built into Braintrust. The method itself is published outside the docs, as agent skills in Braintrust's `eval-library` repository.

The Playgrounds page lets a scorer run as a task over a dataset whose `expected` field holds the verdict it should give, so that other scorers can score its output, and the scorer editor can test a scorer on one dataset record at a time. The Scorer design page has a step named "Develop and align LLM-based scorers": test the scorer on a small, representative dataset, compare the results with human spot checks, and repeat the calibration later on more examples. The page on writing scorers suggests asking Loop to review a scorer against representative traces and any human review scores, identify disagreements, test a revised rubric on the same examples and show the differences before it updates the saved scorer. The LLM-as-a-judge page says to compare candidate judge models on examples with human-assigned scores. None of the 24 docs pages read names an agreement metric for a scorer against human labels, a held-out split or a bar a scorer must clear, and the changelog, read from June 2023 to December 2026, has no entry for one. Two features sit close to this and do something else. A pass threshold marks a single result as passing when its score reaches a set minimum, which is a bar on the scorer's output. Human review shows, for each score, how many reviews match the base value and how many diverge, which compares reviewers with each other. Braintrust's glossary defines alignment as calibrating an LLM judge until its scores match human judgment, and cites a customer, Navan, that tuned an evaluator to a macro F1 above 0.9. Human review has a blind mode that hides other reviewers' scores, which the docs suggest for measuring agreement between annotators.

The `eval-library` repository (Apache-2.0, 17 stars, last pushed on 2026-08-18) holds two runnable eval studies and 24 skills, each a `SKILL.md` file of instructions for a coding agent such as Claude Code or Codex CLI. Neither docs index nor the changelog mentions the repository. `braintrust-validate-eval-scorer` was first committed on 2026-07-30 and has been at its current path since 2026-08-17, the day a commit restructured the repository "for public release". It has the agent line a scorer's output up with human labels and report Cohen's kappa or Krippendorff's alpha with its uncertainty, and it rules out raw accuracy on its own because with skewed classes "it is high and meaningless". False acceptances and false rejections are reported separately, with the most dangerous cases listed one by one, errors are broken down by severity and subgroup, and the agent is told "Do not validate on the same examples used to tune the scorer." The skill's reference file asks for a reference set of 100 or more traces labelled by two or more experts with disagreements adjudicated, and gives bands for agreement with that set: below 0.4 for exploration only, 0.4 to 0.7 perhaps for trend monitoring, and about 0.7 or more as a candidate for release gating. It calls these "defaults to justify, not laws" and adds that a scorer above the bar that misses a severe class is still unfit. The run is a Braintrust experiment over a versioned dataset, with kappa worked out "in custom columns or an exported notebook". A second skill, `braintrust-define-eval-release-gate`, tells the agent not to gate on "a scorer not validated for gating" and to leave such a scorer off the gate.

`braintrust-discover-agent-failures` covers the steps before a judge exists, which `axial sample`, `axial annotate` and `axial taxonomy` perform. It was first committed on 2026-07-30 as `discover-agent-failures` and has had its current name and path since 2026-08-17. The agent searches traces for failures no scorer was written for, clusters them with Braintrust's trace classifications, sends candidates to a review queue where a person decides which are real failures, names a taxonomy by root cause and freezes each confirmed failure mode as a dataset item. The skill gives the search and the clustering to the agent and a classifier and brings a person in at triage. In axial a person writes the open codes before a model proposes any grouping.

With these skills Braintrust describes much of the method axial implements, and on two points asks for more: two expert labellers and a breakdown by severity. The skill's measure is kappa or alpha. axial prints TPR and TNR first, beside kappa and raw agreement, because at a 5% failure rate a judge that always passes scores 95%. The larger difference is enforcement. The skills are instructions to a coding agent: the skill files read hold templates and no code, the agent works the figures out in a notebook or in custom columns, and the release gate is one the agent is told to build. `axial align` computes the figures, `axial split` freezes the test split they are reported on, and `axial promote` refuses a judge whose test TPR or TNR falls below the threshold.

No dependency.

## Corrections

2026-11-25: Relation to axial said that none of LangSmith, Langfuse, Opik, Weave, Braintrust and Phoenix scaffolds the alignment step as a guided workflow. LangSmith's Align Evals has done so since 2025-07-29; see [LangSmith](langsmith.md). Only that claim was rechecked. This entry's own sources were not read again, so `updated` keeps its date.

2026-11-30: Relation to axial said that Braintrust, like the other platforms it named, leaves the alignment step to be done by hand, and the 2026-11-25 note left that unchecked for Braintrust. Checked on 2026-11-30 against the docs index, the pages on scorers, LLM judges and human review, the changelog and the glossary: Braintrust documents a way to run a scorer over a dataset of expected verdicts, advice, and a Loop prompt for comparing a scorer with human review scores. It documents no feature with a defined agreement metric, split or bar, so the step is still assembled by hand there. The paragraph on platforms was shared with five other entries; it is now specific to Braintrust. Only the judge-alignment claim was checked, against the ten sources dated 2026-11-30. This entry's two earlier sources were not read again, so `updated` keeps its date.

2026-12-02: every source was read again in full on this date, the changelog from its first entry to its last, and 25 sources were added, so `updated` moves. The 2026-11-30 note said the alignment step is still assembled by hand in Braintrust. That check read only the docs. Braintrust's `eval-library` repository holds a skill for validating a scorer against human labels, first committed on 2026-07-30. A commit of 2026-08-17 restructured the repository for public release, a month before this entry was first written; the day it became public is not confirmed. Relation to axial now describes the skill with the skills for release gates and failure discovery. What the entry said about the docs held, and that paragraph now names the two features nearest to a bar and an agreement measure. The 2026-11-30 note said the changelog had been checked; it had been searched by keyword, which does not count as reading it.

These older claims changed. Maturity said "release Apr 2026"; that was 0.2.0, and 0.3.0 had been out since 2026-06-09 when the entry was written on 2026-09-17. Where it sits called `autoevals` "local-first"; the README has LLM scorers default to the Braintrust-hosted gateway unless a base URL is set. Where it sits also said the full Braintrust experience requires an account, and now gives what the sources carry on that: both cookbooks read list a Braintrust account among what you need, and the gateway authenticates with a Braintrust API key. What it is called the platform SaaS; the docs index also lists a bring-your-own-cloud deployment, so the word is gone. Biggest complaint has no source and is marked as this entry's own judgment; its claim about plan limits now comes from the human review and playgrounds pages. Not changed: "proprietary" and "closed" for the platform appear in no source read, and rest on the absence of any published licence or source.

2026-12-04: Relation to axial gave no date for `braintrust-discover-agent-failures`, and the [overview entry](landscape-overview.md) says the skill is older than the overview's update of 2026-10-29. The commit list for the skill's first path, `discover-agent-failures`, shows three commits: the skill was added on 2026-07-30 with 20 others, changed on 2026-08-17, and moved to `skills/braintrust-discover-agent-failures` the same day. Only those dates were checked, against the one source dated 2026-12-04. The other sources were not read again. `updated` moves because the body changed.

2026-12-09: Relation to axial still opened with a bullet shared with the [overview](landscape-overview.md), about DeepEval, Ragas, autoevals and Evidently, although the 2026-11-30 note said the paragraph on platforms was now specific to Braintrust. The section's opening bullet was still the shared one. The paragraph that replaces it speaks of `autoevals` alone and names scorers from the README's list of supported evaluation methods. The sentences about Ragas and DeepEval are gone from this entry and remain in the overview. That section of the README was read on 2026-12-09; the README was not read again in full, so its `read` date stays. `updated` moves because the body changed.
