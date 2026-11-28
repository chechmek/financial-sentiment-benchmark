# Financial Sentiment Benchmark

AI in Finance course project: classify financial news sentiment as cheaply as possible while retaining good classification performance. Compare explicit LLMs of decreasing size and multiple prompts on Financial PhraseBank and a separately collected recent-news test set.

**Status:** data preparation and the evaluation harness are implemented and tested offline. No live inference results are claimed. All 76 recent-news labels are currently provisional pending human review.

## Quick start

Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Rebuild the committed clean datasets from local originals.
python -m src.prepare_data

# Inspect the proposed experiment; no API key or network requests required.
python -m src.evaluate

# Run offline pipeline tests; no paid API calls.
python -m unittest discover -s tests -v
```

The default plan is 20 validation items × 3 models × 3 prompts = **180 requests**. Dry-run is the default. `--limit 0` selects every row in the configured split.

## Router and model configuration

The runner calls [OpenRouter](https://openrouter.ai/developers) directly through its HTTP API, using Python's standard library. One OpenRouter account/key can access different model families; no provider SDK is required. [LiteLLM](https://docs.litellm.ai/docs/) is an alternative if future work needs direct provider accounts or local backends.

Edit [`configs/benchmark.json`](configs/benchmark.json) to set:

- `models`: names, exact OpenRouter IDs, parameter-count metadata, and optional per-model `parameters` overrides.
- `prompts`: named prompt files under `prompts/`. Each file contains a system instruction and a user template with exactly one `{text}` placeholder.
- `datasets`: CSV paths and the split to evaluate; `default_datasets` chooses the default experiment.
- `sample_size`, `seed`, `parameters`, timeout, request delay and provider preferences.

The example models are **Gemma 3 27B, 12B and 4B**, a same-family size comparison. The IDs and listed parameter support were checked against OpenRouter's public model catalog on 2026-11-28; see [`configs/model_catalog_snapshot.json`](configs/model_catalog_snapshot.json). These are starting options, not a final claim about the best models. Model availability and prices can change.

The three example prompts are a minimal instruction, a financial interpretation rubric, and a few-shot instruction with **synthetic examples**. Each requests only one label. No gold label, reference headline, company metadata or source article is sent to the model—only the cleaned `text` and the chosen prompt.

Every request specifies one model; automatic model selection and model fallbacks are absent. Provider fallback is disabled and providers must support the supplied parameters. The default chooses a provider by price. For stricter reproducibility, add a single-provider restriction, e.g. `"only": ["provider-slug"]`, and compatible `quantizations` to `provider`. Obtain supported provider slugs from the selected model's current OpenRouter endpoints. Different serving providers/quantizations can affect results, even for the same model. Returned model/provider and raw usage are logged; temperature zero does not guarantee identical outputs.

## Run an experiment

Create your key in OpenRouter, then set it **locally**, never in a committed config:

```bash
export OPENROUTER_API_KEY='your-key'

# Small live smoke run: 3 billable requests.
python -m src.evaluate --models gemma-4b --prompts minimal --limit 3 \
  --execute --output-dir results/smoke

# Run the configured model/prompt matrix on the validation sample.
python -m src.evaluate --execute --output-dir results/validation-v1

# Final evaluation, after choosing models/prompts on validation data.
# This runs every test item for one chosen combination: 969 + 76 requests.
python -m src.evaluate --datasets phrasebank_test recent_news \
  --models gemma-4b --prompts financial_rules --limit 0 \
  --execute --output-dir results/final-v1
```

`.env.example` documents the variable. The runner does not automatically read `.env`; use your shell or environment manager. Keys are read from the environment and never saved in run manifests. `results/`, environment files and virtual environments are ignored by Git.

Repeat the **same command and output directory** to resume. Completed ledger entries, including API errors, are not resent. Changing data, labels, prompts, selected rows or config requires a new output directory. There are no automatic HTTP retries: authentication, credit, request configuration, rate-limit and uncertain transport failures stop the run after recording the attempt. Inspect the ledger before intentionally retrying failed requests in a separate run. A timeout or crash around an in-flight request can leave billing uncertain; resume is not an API-level exactly-once guarantee.

Start with a small live smoke run before scaling to the full matrix. A full broad PhraseBank split plus recent news across all nine combinations would make 9,405 requests. No model price is hardcoded into the evaluator.

## Datasets and cleaning

```text
AF Out-of-Sample Dataset.xlsx     Original human annotation workbook
data/
  raw/financial_phrasebank/      Original ZIP, sentence files, documentation, license, provenance
  processed/
    phrasebank_50.csv            Broadest cleaned PhraseBank version
    phrasebank_66.csv            Agreement subset
    phrasebank_75.csv            Agreement subset
    phrasebank_allagree.csv      Unanimous-agreement subset
    recent_news.csv             All 76 recent-news items, test-only
    exclusions.csv              Removed source rows and explicit reasons
    manifest.json               Source SHA-256 checksums, rules, counts and seed
src/
  prepare_data.py                Reproducible source-to-CSV pipeline
  evaluate.py                    Configurable OpenRouter experiment runner
configs/                        Experiment config and example model catalog snapshot
prompts/                        Editable prompt variants
tests/                          Offline cleaning, scoring and API-contract tests
```

Cleaning normalizes Unicode to NFC, collapses whitespace, normalizes label spelling, and exports UTF-8 CSV. It preserves case, punctuation, currency, percentages and negation. PhraseBank's original punctuation tokenization is retained. It does not stem, remove stop words, summarize, or relabel text with an LLM.

### Financial PhraseBank

The original archive is pinned to a Hugging Face revision, with URL and SHA-256 in [`data/raw/financial_phrasebank/source.json`](data/raw/financial_phrasebank/source.json). Sentence files are read as ISO-8859-1 and split on the **last** `@`.

| Version | Original rows | Clean rows |
|---|---:|---:|
| 50% agreement | 4,846 | 4,836 |
| 66% agreement | 4,217 | 4,209 |
| 75% agreement | 3,453 | 3,448 |
| All agree | 2,264 | 2,259 |

In the broad version, six repeated rows with matching labels are removed. Two texts have conflicting labels, so all four corresponding rows are excluded. Conflict exclusions apply globally, including to higher-agreement subsets; this explains the 66% subset count. Every exclusion is recorded without altering the raw files.

A seeded, stratified **60% train / 20% validation / 20% test** assignment is made once on unique broad-version texts. Other agreement subsets inherit that assignment, preventing the same text from entering different splits through different variants. Broad-version counts are 2,900 train, 967 validation and 969 test. These are project-defined splits, not an official PhraseBank partition. Closely related but differently worded sentences can remain; exact-text grouping does not establish article-level independence.

Use train rows if adding real few-shot examples or fitting a baseline; tune prompts/model choices on validation; freeze the experiment before evaluating test data. The agreement subsets overlap and must not be concatenated or pooled as independent results.

### Recent financial news

The 76 texts were copied directly from recent articles and span 2026-11-02 through 2026-11-20. There are 47 headlines and 29 article leads. Current labels: **32 positive, 23 negative, 21 neutral**. The data contain no normalized duplicate texts or normalized exact overlap with PhraseBank.

The pipeline takes `final label` when populated and otherwise uses Jules's `label A`, explicitly marking it provisional. It retains both annotators' labels and original worksheet row numbers. `drop` and `unsure` are excluded and recorded rather than mapped to neutral. Invalid or missing labels fail preparation. After reviewing labels, fill `final label` in the workbook and rerun preparation; do not manually patch generated CSVs. A review of visible first-annotator labels is reviewer adjudication, not an independent agreement study.

Article URLs are extracted from Excel hyperlink targets, rather than the displayed word `open`. Three known provenance issues are flagged in `quality_flags`: N010 has inconsistent source metadata; N025 and N065 link to a topic page. Those rows are retained. Their text/labels are not changed automatically. Source links have been spot-checked, not exhaustively verified. Define consistent rules for mixed signals, acquisitions, layoffs, and the focal company before finalizing labels.

All recent-news rows remain **test-only**. Treat this as a small external evaluation: one error changes accuracy by 1.32 percentage points. Its class proportions, geography, text format and dates differ from PhraseBank, so do not attribute every score difference solely to model quality or news recency. Recent publication does not itself prove exclusion from a model's training data.

## Outputs and interpretation

Every live run writes:

- `run.json`: full effective config, prompt contents, selected rows, input hashes and experiment fingerprint.
- `requests.jsonl`: append-only, flushed request results, raw API responses, model/provider, usage, latency and status.
- `predictions.csv`: row-level gold labels, predictions, correctness, label status and cost.
- `summary.csv`: one row per dataset/model/prompt combination.
- `metrics.json`: summaries plus per-class precision/recall/F1/support and confusion matrices.

Report accuracy, **macro-F1 over the three predefined classes**, balanced accuracy, per-class recall, invalid/error counts, native token usage, latency and cost per 1,000 classifications. Very small samples can omit a class; inspect supports before comparing macro-F1 or balanced accuracy. Invalid outputs and API errors count as incorrect and appear in an extra confusion-matrix column. Explanatory prose is invalid even if it contains a label; a standalone label or JSON label is accepted. Truncated completions are invalid. Summaries record `planned_n`, evaluated `n` and `complete` so partial runs are visible; combinations never started have no summary row.

Cost is the API-reported `usage.cost` charge, recorded as USD-equivalent OpenRouter credits. Invalid classifications still incur their reported cost. Missing usage is **unknown**, never zero: `known_cost_usd` is a lower bound and total/per-1,000 cost remains empty until all costs are known. No estimated prices are substituted. Account credit-purchase fees, taxes and other non-inference charges are outside this measure. See [OpenRouter usage accounting](https://openrouter.ai/docs/cookbook/administration/usage-accounting).

Each dataset is scored separately against its own majority-class baseline. Avoid tuning on the recent-news set or presenting small differences on 76 items as decisive. Compare quality and cost together; the acceptable accuracy/F1 tradeoff is still a project decision.

## Attribution and data use

Financial PhraseBank: Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts*. Journal of the Association for Information Science and Technology, 65(4), 782–796. [Paper](https://arxiv.org/abs/1307.5336), [dataset](https://huggingface.co/datasets/takala/financial_phrasebank).

The dataset is distributed under **CC BY-NC-SA 3.0**; see the preserved [`License.txt`](data/raw/financial_phrasebank/License.txt). Cleaned PhraseBank files derive from that dataset and retain its terms. Financial PhraseBank labels are investor-oriented sentiment judgments based on the supplied sentence, not measured subsequent stock returns. Recent-news excerpts remain attributed to their respective publishers through the workbook and CSV source fields; no ownership of publisher text is claimed.
