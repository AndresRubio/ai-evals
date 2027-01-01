# axial

From raw traces to an LLM judge you have actually measured.

The eval libraries and harnesses surveyed here assume you already know your metrics
before you open them. promptfoo wants an assertion. DeepEval and Ragas ship a catalogue
of pre-named metrics. Pydantic Evals wants a rubric. Inspect AI will run any dataset,
agent or model-graded scorer you give it, but the scorer arrives already written;
lm-evaluation-harness starts from a fixed benchmark whose ground truth is handed to
you. The observability platforms store traces beautifully, and they will run a judge
prompt whether or not anyone has checked it against labels.

Whether any of it works depends on the work around the metric: reading real failures,
deciding what "good" means for your system, and proving your automated judge agrees
with your humans before you trust it. The platforms have started to cover that ground.
The five under [Prior art](#prior-art) each document some way to check a judge against
labelled examples, and four publish agent skills that cover error analysis. In the
sources read for them, a person still decides whether the judge is good enough, and
where an agent skill sets an agreement bar, it is advice to a coding agent. `axial` is
those steps as code. Its state lands in your repository as plain text, and
`axial promote` refuses a judge that, on the held-out test split, misses more real
failures or flags more real passes than the bar in your config allows.

## Install

`axial` is not on PyPI. Install it straight from this repository, pinned to a release
tag:

```bash
uv tool install git+https://github.com/AndresRubio/ai-evals@v0.1.0
# or: pip install git+https://github.com/AndresRubio/ai-evals@v0.1.0
```

It needs Python 3.13 or newer. `uv tool install` fetches one if needed; with pip, run
it from a 3.13+ interpreter. The package is named `axial-evals`, because the name
`axial` belongs to an unrelated PyPI package. The command and the import are both
`axial`.

The quickstart below uses the example traces in this repository, so for that, work
from a clone:

```bash
uv sync
```

Every command below is written as `uv run axial ...`, which runs it from that clone.
With the installed tool, drop the `uv run`.

### Credentials

```bash
cp .env.example .env    # then fill in the keys you need
```

`axial taxonomy`, `axial judge` and `axial measure` read `.env` from the directory
given by `--repo`, which defaults to the current one. It never overrides a variable
already exported in your shell, and this repository gitignores it.
[`.env.example`](https://github.com/AndresRubio/ai-evals/blob/main/.env.example) lists
which key each model path needs and why; with the installed tool, copy it from there.
Most of the pipeline calls no model at all and needs no key: `init`, `ingest`,
`sample`, `annotate`, `label-from-reviews`, `split`, `align`, `promote` and `gate`.

## The pipeline

Each command's output is the next one's input. Everything lands in `.axial/` as plain
text, so in your own repo, your eval state is reviewable in a pull request like any
other source. (This repo gitignores its own `.axial/` — it's generated fresh by the
example, not committed, so nothing here demonstrates that directly.)

| Command | Consumes | Produces |
|---|---|---|
| `axial ingest` | JSONL or CSV | normalised traces |
| `axial sample` | traces | a review batch (`random`, `outlier`, `longest`, `perplexity`); targeted strategies mix in a random slice (30% by default, `--random-fraction`) |
| `axial annotate` | a batch | open codes, verdicts and critiques |
| `axial taxonomy` | your open codes | a failure taxonomy with prevalence |
| `axial label-from-reviews` | one or more annotated review sessions + a failure mode | labels, converted from `verdict`/`critique`/`annotator` |
| `axial label-import` | a labels JSONL + a mode name | labels made elsewhere: a person's, or a [listed model's](#labels-made-by-a-model) |
| `axial split` | labels | a stratified, seeded, frozen split |
| `axial judge` | a split + a prompt | verdicts, and errors kept separate |
| `axial tune-threshold` | a decision model's dev verdicts | a threshold chosen on dev, cross-validated; with `--write`, the next judge version |
| `axial align` | verdicts vs labels | an alignment report, with a Brier score for a decision model |
| `axial checks` | verdicts + traces | slice breakdown, verbosity bias, judged cost, noise floor |
| `axial promote` | alignment on test | a judge cleared for CI |
| `axial measure` | a promoted judge + a batch of new traces | the batch's failure rate, corrected for the judge's errors, with a 95% interval |
| `axial gate` | promoted judges, or measured batches | an exit code |

## What it refuses to do

The refusals are the product.

- **No taxonomy before 30 open codes.** Open coding is where you find failure modes
  nobody anticipated. A model cannot discover what it was not shown. This floor counts
  open codes; it does not check who wrote them — that check applies to labels, below,
  not to open codes.
- **Refuses annotators that look like model identifiers.** A name-pattern check
  catches the obvious cases — a model's own name, "bot", "synthetic" — before a
  label enters dev or test, because a judge aligned to machine labels is aligned to
  itself. It is a speed bump, not a security boundary: it cannot stop someone
  determined to record machine output under a human name. A project can accept the
  labels of a model it names; see [Labels made by a model](#labels-made-by-a-model).
- **The test split is write-once.** Redrawing it invalidates every number reported
  against it, so `axial` will not do it quietly.
- **Few-shot examples come from train only.**
- **Never raw agreement alone.** TPR and TNR are printed beside it, with a confidence
  interval. The positive class is the failure: TPR is the share of real failures the
  judge catches, TNR the share of real passes it lets through. At a 5% failure rate an always-pass judge scores 95% agreement and detects
  nothing.
- **No promotion below the bar.** Test TPR and TNR must clear your threshold and the
  dev→test gap must be within tolerance.
- **No promotion on verdicts the data has moved past.** Every verdict row records a
  hash of the trace it judged, its input and output, beside the label it was scored
  against. `axial promote` refuses a split with a verdict whose trace has left the
  corpus, whose text changed under the same id, or whose label changed since, names
  those traces and says which split to judge again. `gate` and `measure` do not read
  the corpus for a judge without few-shot examples, so the change is caught where it
  is made instead: `axial ingest`, `label-import` and `label-from-reviews` refuse to
  drop or change a trace, or flip a label, that a promoted judge was scored on, and
  write nothing. With `--withdraw-promotions` they write it and withdraw those
  promotions, so the gate fails until the judge is judged again and promoted. The
  traces or labels are checked first, so one the command refuses anyway withdraws
  nothing. A promoted judge whose `verdicts.jsonl` is missing, cannot be read or holds
  no verdicts stops these commands as well, since nothing says what it was scored on,
  until `--withdraw-promotions` withdraws it; its gate already fails. New traces, new metadata and a new critique
  under the same label go through. So does a change to a few-shot example, which has
  no verdict of its own: the gate then refuses the judge through its prompt
  fingerprint, as it did before. A file edited by hand under `.axial/` goes past these
  commands, and the gate keeps passing until the judge is next promoted, when
  `promote` refuses. A judge promoted before verdict rows recorded the hash keeps
  gating, and these commands check it against the corpus they replace, but `promote`
  refuses its rows until each split is judged again.
- **Gates compare intervals, not point estimates.** `gate --batch` gates on batches
  that `measure` graded: `--max-rate` fails when the upper end of a batch's corrected
  failure rate interval is above the ceiling, and `--baseline-batch` fails when the
  interval on the difference from a baseline batch excludes zero on the side of more
  failures. The difference is paired by input when the shared inputs cover at least
  80% of each batch's graded traces, and unpaired otherwise. `gate --batch` also prints
  a batch's set-aside note when more than 5% of it was set aside; the note warns and
  leaves the decision as it was. `gate --version` compares a judge's own verdicts
  across judge versions with `--baseline`; without a baseline or a ceiling, either mode
  only prints and passes. Both warn when a suite stops failing anything: a saturated
  eval has stopped carrying signal.
- **A corrected rate comes only from a promoted judge's test-split error rates,
  and every measurement states the assumption it rests on:** that the judge errs on
  the new batch as it did on test. A measurement taken by a judge that has since
  been re-judged or edited fails the gate until it is re-measured. Every verdict and
  error row records a fingerprint of the full prompt: `judge.yaml` plus the few-shot
  examples as resolved from the current traces and labels. It also covers the answer
  schema for a text model, which goes with each request when litellm says the provider
  can take one, and the question a decision model is asked with each request. It
  leaves out `max_tokens` in `judge.yaml`, the most tokens one answer may take with
  the model's thinking, which is 1,024 when the file sets none. `judge` and `measure`
  both use it, and a decision model ignores it. Editing it changes the file's hash,
  so `measure` and `gate` refuse the judge until it is promoted again, but `promote`
  takes the verdicts graded under the old cap: re-run dev and test first if they
  should be graded under the new one. `axial promote` refuses a judge with no
  `judge.yaml`, and refuses unless every row in `verdicts.jsonl` and
  `errors.jsonl`, whatever its split, carries the current fingerprint. It then writes
  the fingerprint as the third `key=value` line of `PROMOTED`, `prompt_sha256=<hex>`,
  after the two hashes. `measure` and `gate` refuse a judge whose examples have since
  been relabelled or re-ingested, until dev and test are re-run and the judge is
  promoted again. A judge promoted before this
  change has to re-run every split it has rows for, train included, and be promoted
  again, and batches measured before it need `--replace` to be measured again. The
  same goes for a judge promoted before the judge was asked for its reason ahead of
  its verdict, and for any decision-model judge promoted before its fingerprint
  covered the question it is asked, few-shot examples or not. It also goes for a judge
  whose few-shot critique holds a lone surrogate (half of a cut emoji), which the
  prompt now carries as an escape. A judge with `truncated` rows in `errors.jsonl`
  from before the default cap on an answer rose from 512 tokens to 1,024 should be
  re-run the same way, though nothing refuses it, since the cap is not in the
  fingerprint. Its test-split rates leave out the answers that ran out, and `measure`
  now grades such traces. A gate that compares a batch measured since then with one
  measured before also mixes the two caps. A text-model judge from before the reason
  came first keeps its template in `judge.yaml`. If that is the old default, which asked
  for the verdict first, `axial judge` replaces it with the current one and says so.
  A template you wrote whose example answer gives the verdict first is refused until
  you put the reason first or delete `prompt_template` to use the default. Then
  re-run:

  ```bash
  axial judge <mode> --version N --split dev
  axial judge <mode> --version N --split test
  axial judge <mode> --version N --split train   # only if it has train rows
  axial promote <mode> N
  axial measure <mode> --version N --traces <file> --name <batch> --replace
  ```
- **Infra failures never score as model failures.** They are quarantined in
  `errors.jsonl` with a failure class.
- **Perplexity is never a verdict.** It selects which traces a human reads and stops
  there. A fluent, confident, entirely fabricated answer has *low* perplexity, so the
  failure mode you care most about is the one it scores best. `axial sample` also
  reports the spread of its own ranking and warns when that ranking is arbitrary,
  rather than handing back a batch that looks considered and is not.
- **No floating model aliases.** A judge model must be pinned to an exact version.
  An alias that moves swaps the judge underneath a `PROMOTED` marker whose hashes
  still match, so the gate keeps attesting to an alignment run nobody performed.

### Labels made by a model

`axial` refuses a label whose annotator looks like a model. A project that decides to use
a model's labels as ground truth names that model near the top of `.axial/config.toml`,
above `[thresholds]`:

```toml
machine_annotators = ["claude-sonnet-5-6"]
```

The list is empty by default. A name has to match the label's `annotator` exactly, so
this line does not admit `claude-opus-5-6`. `label-import` and `label-from-reviews` then
record that model's labels under its own name.

A rate measured on those labels shows how often the judge agrees with that model. It does
not show that either is right: where the model misreads a case, a judge that makes the
same mistake scores as correct, and one that reads it properly scores as wrong. If the
judge runs on the model that made the labels, or a close relative, expect the two to share
mistakes and the rate to look better than it should. A corrected failure rate from
`measure` carries the same limit. To learn how far to trust the labels, have a person
label a sample of the same traces without seeing the model's verdicts, and compare.

So every command that prints such a rate also prints whose labels are behind it:

```text
dev: 30 of 30 labels made by a model (claude-sonnet-5-6)
test: 22 of 30 labels made by a model (claude-sonnet-5-6), 8 by a person
```

`split`, `align`, `tune-threshold`, `promote`, `measure`, `gate` and `checks --slice-by`
do this, and `alignment.md` stops calling the labels human. A judge measured on a model's
labels can be promoted and can gate a build, at the same bar as any other. `promote`
writes the counts into the promotion record, where `measure` and `gate` read them.

A person's label always wins over a model's for the same trace, whichever was recorded
first, and the import says how many of the model's it left out. The promotion record keeps
the counts it was written with, so run `axial promote` again after a person confirms a
model's label or after you edit the list. That calls no model. When a person changes a
label's verdict, or rewords the critique of a few-shot example, the judge has to be judged
again first.

Take a name off the list only if it looks like a model's. Its new labels are then refused,
and those already recorded still count as a model's. A name the check does not recognise
is taken for a person's once it is off the list, along with every label under it.

## Quickstart

`init`, `ingest`, `sample`, and `annotate` run entirely offline against the
committed example corpus — no API key, no spend.

```bash
uv run axial init
uv run axial ingest examples/newsroom/traces.jsonl
uv run axial sample --n 40 --name first-pass
```

Uncomment and set `annotator = "your-name"` near the top of `.axial/config.toml`
(every label records who made it), then:

```bash
uv run axial annotate --name first-pass     # annotate 30+, then stop
```

A verdict saved with no critique is kept, so a first pass can be open codes alone. The
page lists those stories until each has one, because `label-from-reviews` refuses a
review without it.

`axial taxonomy` is the first command that calls a model, and therefore costs
money: it sends your open codes to the judge model configured in
`.axial/config.toml` (`claude-opus-5` by default), so you need working credentials
for it from here on.

```bash
uv run axial taxonomy
```

Pick one failure mode id from the taxonomy it just proposed (the newsroom corpus
plants `merged_stories`, `hallucinated_sources`, `wrong_topic` and
`promotional_content`, so it is likely one of those), then carry your own
annotations the rest of the way to a promoted, gate-ready judge:

```bash
uv run axial label-from-reviews merged_stories first-pass
uv run axial split merged_stories
uv run axial judge merged_stories --split dev
# iterate on .axial/judges/merged_stories/v1/judge.yaml, re-running `judge --split dev`
# and `axial align merged_stories 1` until dev alignment looks right, then:
uv run axial judge merged_stories --split test
uv run axial align merged_stories 1
uv run axial promote merged_stories 1
uv run axial gate merged_stories --version 1
```

`label-from-reviews` is what turns the `annotate` app's output into ground truth —
every completed review already carries a verdict, a critique and an annotator, so
there is no separate hand-built file to write. See
[`examples/newsroom/`](https://github.com/AndresRubio/ai-evals/tree/main/examples/newsroom) for the fully offline, `FakeModel`-backed
version of this same walkthrough.

Once promoted, the judge grades new output. Put a batch of the system's traces in a
JSONL or CSV file (it is never merged into the labelled corpus), measure it, and gate
on the result:

```bash
uv run axial measure merged_stories --version 1 --traces release-1.jsonl --name release-1
uv run axial gate merged_stories --batch release-1 --max-rate 0.10
# after the next change, run the same inputs through it and compare:
uv run axial measure merged_stories --version 1 --traces release-2.jsonl --name release-2
uv run axial gate merged_stories --batch release-2 --baseline-batch release-1
```

`measure` reports the flag rate corrected for the judge's test-split TPR and TNR,
with an interval that includes the judge's own uncertainty, and writes everything to
`.axial/measurements/<mode>/<name>/`. Sizing a comparison: with a judge at TPR 0.93
and TNR 0.94 on 30 real failures and 70 real passes, catching a rise from 10% to 14%
failing about four times in five takes about 1,000 inputs run through both versions,
or about 500 if most inputs whose behaviour did not change produce identical output.
A weaker judge needs more. Compared unpaired, two unrelated batches of 1,000 inputs
each catch the same rise only 58% of the time, against 81% when paired.

## Decision models

A judge answers one binary question per trace, which is what a *decision model* does
natively — and for a fraction of the cost. `axial` speaks to
[TypeSafe's Jev](https://openrouter.ai/typesafe/jev-1.13) through OpenRouter's
Decisions API:

```toml
# .axial/config.toml
judge_model = "typesafe/jev-1.13"   # pinned; an alias is refused
```

```bash
export OPENROUTER_API_KEY=sk-or-v1-...
axial judge merged_stories --split dev
```

Jev is not reachable through litellm — it runs on `POST /api/alpha/decisions`, not the
chat-completions endpoint — so `JevModel` speaks that API directly. It asks one `noul`
(yes/no probability) question per trace, using the prompt `assemble_prompt` built as the
state, and thresholds the calibrated probability into the same verdict JSON an LLM judge
emits, and `run_judge` records the probability beside each verdict. `promote` and `gate`
read those verdicts like any other judge's, and refuse a recorded probability that is not
a number between 0 and 1. The threshold is `decision_threshold` in `judge.yaml`, which
`promote` hashes, because it changes every verdict.

Its default of `0.5` is untested. In Husain and Saha's comparison of six decision
models, one caught 21% of failures at 0.5 and tunes to 0.055
([knowledge/methodology/decision-model-thresholds.md](https://github.com/AndresRubio/ai-evals/blob/main/knowledge/methodology/decision-model-thresholds.md)).
`run_judge` records each probability in `verdicts.jsonl`, so the threshold can be chosen
from a dev run without calling the model again:

```bash
axial tune-threshold merged_stories 1           # report only
axial tune-threshold merged_stories 1 --write   # save it as merged_stories v2
axial judge merged_stories --split dev --version 2
```

It reads dev and nothing else. It picks the threshold whose weaker rate clears its floor
(`min_tpr`, `min_tnr`) by the widest margin, and it reports a stratified k-fold estimate
(`--folds`, default 5) alongside, because the best fit to dev flatters dev. The estimate
takes some of that flattery out on average, and it moves with the `--seed` that deals the
folds. It cannot tell whether this one threshold will clear the floors on test, which is
what the test split is for. When no
threshold clears both floors it exits 1 and writes nothing; the floors are yours to
change in `.axial/config.toml`, and it will not lower them for you. `--write` saves a new
judge version and no verdicts, so the new version gets its own dev run before test.

`axial align` prints a decision model's Brier score beside the score of always predicting
the split's failure rate. A Brier score at or above that reference means the
probabilities forecast no better than that failure rate, so they should not be read as
failure rates. They can still rank traces well enough for a threshold to separate them,
which is what TPR and TNR measure.

Two things it cannot do:

- **No critique.** Jev returns a number, so the recorded reason is the probability and the
  threshold. That is enough to audit a gate and not enough to run an alignment pass, where
  you need to read *why* the judge and a human disagree. Align with a text model; consider
  Jev for the high-volume gate afterwards, and only if its own TPR/TNR clear the bar.
- **No prose.** `axial taxonomy` refuses a decision model outright rather than proposing an
  empty taxonomy in silence.

Cheap labels are also the fastest route to breaking the second invariant. At roughly
$0.0004 a decision it becomes tempting to label the whole corpus — but a machine label in
dev or test means your alignment numbers measure the judge against a model, or against
itself. Keep machine labels in triage unless you have read
[Labels made by a model](#labels-made-by-a-model) and accept what the numbers then show.

The adapter is exercised offline against a stubbed transport. It has not been run against
the live endpoint here.

## Perplexity

Perplexity is the exponentiated average negative log-likelihood a language model
assigns to a text — `exp(-1/N · Σ log p(xᵢ | x<ᵢ))`. It is the oldest metric in language
modelling, and it has exactly one job here: **deciding which traces a human reads.**

```bash
axial sample --n 40 --name first-pass --strategy perplexity
```

Traces are ranked most-surprising-first, because the failures worth finding sit in the
edge cases the corpus barely covers, not in the hundredth paraphrase of the commonest
question. `--perplexity-field` chooses the side to rank on (`input`, the default,
`output`, or `both`).

**It is not a quality metric, and the reason is not academic.** Perplexity measures how
*expected* a text was, not whether it is correct, grounded or useful. A fluent,
confident, completely fabricated answer is low-perplexity text. The literature is
consistent that perplexity correlates poorly with downstream task performance, degrades
as inputs get longer, and cannot be compared across tokenisers or corpora. So it never
becomes a verdict, a label or an input to alignment. A project can accept a named
model's labels, each with a verdict and a critique, and a score is neither.

**The model is fitted to your corpus, not pretrained.** The question is "unusual
compared to *my* production traffic", so your traffic is the reference distribution.
That also keeps `sample` free of an API key, a download and a torch dependency — and
the default judge model, Anthropic's, exposes no token logprobs at all, so a pretrained
reference could not be reached through the path axial already uses. The unit is
characters, via a Witten-Bell–interpolated n-gram model, so there is no vocabulary to
build and no unknown-word case to fudge on code, identifiers or other languages.

Two properties worth understanding before trusting a batch:

- **Scoring is leave-one-out, and that is load-bearing.** A trace left in the model that
  scores it teaches that model its own rare sequences. In a 7-trace corpus, a
  deliberately strange trace scored 199 held out and 1.21 left in — second place,
  indistinguishable from ordinary text. Self-inclusion does not flatten the ranking, it
  inverts it, so each trace's counts are removed before it is scored.
- **A flat corpus has nothing to rank, and `sample` says so.** It prints the spread
  between the most surprising trace and the typical one, and warns below 2.0:

  ```
  perplexity spread (max/median): 1.06
  warning: a spread of 1.06 means the most surprising trace is barely more surprising
  than the typical one, so this ranking is close to arbitrary — it will be sorting on
  whatever incidental token happens to vary, such as an id or a timestamp.
  ```

  That is this repo's own `examples/newsroom`: 400 traces that are 25 templates with an
  issue number substituted in, where the ranking was sorting on the issue number. On a
  varied support corpus with three planted oddities — an SQL injection string, an Arabic
  request, a raw JSON blob — the same statistic reads about 4,000 and the three rank
  first.
  The 2.0 threshold is a heuristic sitting in the wide empty gap between those two
  measurements, not a calibrated boundary.

## Prior art

- **promptfoo, DeepEval, Ragas, autoevals** — assertion and metric catalogues. `axial`
  produces a validated judge definition (`judge.yaml`: prompt template, model, few-shot
  trace ids, decision threshold, answer token cap) and the alignment report behind it.
  There is no exporter to any of these tools; to run the judge inside one, you port
  the prompt and threshold by hand, and the alignment numbers only carry over if the
  model and prompt do too.
- **Pydantic Evals** — the best-engineered instance of the pattern, and the most
  type-rigorous eval library in the ecosystem: typed `Case` and `Dataset`, an
  `LLMJudge` graded against a rubric you write, MIT, no account needed. Its own docs tell
  you to validate judges against human-labelled test sets, in one sentence, with nothing
  behind it. `axial` is that sentence, implemented.
- **Inspect AI** (UK AI Security Institute) — a full open harness for model and agent
  evals: custom datasets, tool use, sandboxed agents, `model_graded_qa` and custom
  scorers, a local log viewer, MIT. It runs a model-graded scorer, and its scoring
  workflow lets you re-score logs and hand-edit individual scores; its scorer and
  scoring-workflow docs say nothing about deriving a scorer from your own failures or
  measuring its agreement with human labels. `axial` sits upstream of it: the judge
  Inspect would run is the thing `axial` builds and validates.
- **Harbor** (from the creators of Terminal-Bench): runs agents on tasks in fresh
  sandboxes and scores what they leave behind with a verifier written with each task,
  Apache-2.0. Run with several `samples`, its Rewardkit judges (LLM or agent) report how
  often they agree with themselves. Its `oracle` agent checks that a verifier passes a
  correct solution, running its `nop` agent shows whether the verifier fails an
  untouched environment, and its docs recommend unit tests for the verifier itself.
  None of its 79 docs pages describes measuring a judge against human labels. `axial`
  sits upstream of a Rewardkit judge as it does of an Inspect scorer.
- **lm-evaluation-harness** — foundation-model benchmarking, where the taxonomy is the
  benchmark and is given to you. Different problem.
- **Langfuse, Opik, LangSmith, Braintrust, Phoenix** — trace storage and judge running;
  Braintrust itself is a closed-source platform built around the open `autoevals` scorer
  library, and Phoenix's server and evals library ship under Elastic License 2.0,
  which Elastic's own announcement of the licence does not claim is OSI-approved, while
  its client is Apache-2.0.
  All five document some way to check a judge against labelled examples. LangSmith's
  Align Evals reports raw agreement on the examples the prompt was tuned on. Langfuse's
  Score Analytics shows a confusion matrix and Cohen's kappa for a judge score against
  a human one, and its agent skill runs a calibration that reports accuracy. Opik's
  tutorials have an optimizer rewrite the judge's rubric toward human scores, and
  its agent skill pack has a coding agent report TPR and TNR on a test set scored
  once.
  Phoenix's cookbook runs the judge as an experiment against annotated examples, and
  since 2026-11-25 its repository ships an agent skill that has a coding agent report
  recall and precision against human labels and score a held-out set once.
  Braintrust's docs give advice, a prompt for its Loop agent and a way to run a scorer
  over a dataset of expected verdicts, and its `eval-library` skills have a coding
  agent report kappa against expert labels. Four of these skill sets also cover
  error analysis: Langfuse's and Opik's have you review the traces, Phoenix's has the
  agent write the notes, and Braintrust's has the agent search and cluster traces for a
  person to triage. As read on 2026-12-02 (LangSmith on 2026-11-25), no source read
  for the five describes code that refuses a judge below an agreement bar. The
  skills state bars as advice to the agent, and Opik's withholds a `ship` verdict
  until a person sets a flag by hand. Outside the skills from Phoenix, Opik and
  Braintrust, the flows that tune a judge prompt score it on the examples it was
  tuned on.
- **EvalGen** (Shankar et al., UIST 2024) — demonstrated the judge-alignment step
  specifically: generate candidate judge prompts, use human grades on a subset to select
  among them, and named criteria drift along the way. A research prototype, not a
  maintained package, and scoped to that one step — not the open coding, taxonomy
  building, splits, or gating around it. `axial` is the shipped, full-pipeline version.
- **The AI Evals course's `evals-skills`**
  ([ai-evals-course/evals-skills](https://github.com/ai-evals-course/evals-skills),
  Apache-2.0) — agent skills for the same methodology. Its `error-discovery` skill has
  an agent build a review app, sort your free-text notes into failure modes while you
  review, and propose new samples; `validate-evaluator` walks the split / TPR / TNR /
  bias-correction steps as instructions. `axial` is the versioned artifact store and
  CI gate around the same ideas. Note the opposite convention: the skills treat *Pass*
  as the positive class, so their TPR is `axial`'s TNR.

## Credit

The methodology is Hamel Husain's and Shreya Shankar's, with Eugene Yan's work on judge
alignment and Anthropic's published eval guides. `axial` implements it; it did not
invent it. See the knowledge base below for the sources behind every default.

## Knowledge base

Everything this repository has read about evaluating LLM applications lives under
[`knowledge/`](https://github.com/AndresRubio/ai-evals/tree/main/knowledge) as one Markdown file per topic, on three shelves:
methodology, procedures, and a dated landscape of tools. [`llms.txt`](https://github.com/AndresRubio/ai-evals/blob/main/llms.txt) at the
repository root is the index. An agent or a person queries it the same way: fetch the
index, pick a line, fetch that file.

To add or change an entry, edit the file and run
`uv run python scripts/knowledge_index.py`. CI runs the same script with `--check` and
fails when the index is stale or a file breaks the rules in
[`knowledge/README.md`](https://github.com/AndresRubio/ai-evals/blob/main/knowledge/README.md).

## Releasing

Pushing a tag is the whole release. There is no build or publish step, and users
install the tag by name.

In one pull request, set the new version with `uv version --bump patch` (or `minor`,
`major`, or `uv version X.Y.Z`), which updates `pyproject.toml` and `uv.lock` together,
and change the tag in the Install section's commands to match. Merge it, then tag the
merged commit on main:

```bash
git switch main && git pull && git tag -a vX.Y.Z -m vX.Y.Z && git push origin vX.Y.Z
```

## Licence

MIT.
