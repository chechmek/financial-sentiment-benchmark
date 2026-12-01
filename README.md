# Financial Sentiment Benchmark

AI in Finance course project: compare financial-news sentiment accuracy and inference cost across six models, from frontier Fable 5.2 to a local, 4-bit Gemma 3 1B.

This repository contains the **November 30 budgeted experiment**. Start with the [final report](reports/experiment-20261130/report.md) or its [PDF version](reports/experiment-20261130/report.pdf).

## Experiment

1. Test eight prompts on the same 25 PhraseBank validation items using Fable 5.2.
2. Select by macro-F1, breaking ties by cost and prompt length. The selected prompt was **zero-shot**.
3. Freeze that prompt and compare all six models on PhraseBank test items and all 76 out-of-sample news items.

The planned PhraseBank sample was 200 items. The budget guard stopped Fable at 183, so the main comparison uses the **same 183 items for every model**, plus all 76 out-of-sample items. Total experiment API cost was **$4.942914**. Table costs are **per 1000 classifications**, not total spend. Local Gemma has $0 API fees; laptop operating costs were not measured.

The out-of-sample labels are final, confirmed by the project owner on November 30, 2026. Accuracy, macro-F1, model settings and row-level predictions are included in the report folder.

## Repository layout

```text
configs/experiment.json         One configuration: six models, eight prompts, datasets and budget
prompts/                        The eight tested prompts and a short strategy guide
data/processed/                 The two cleaned datasets used in the experiment
data/README.md                  What each dataset and cleaning file contains
data/LICENSE.txt                Financial PhraseBank license
data/raw/                       Downloaded originals, kept locally and ignored by Git
reports/experiment-20261130/     Final report, figures and scoring exports
src/                            Data preparation, evaluation, budgeted runner and plotting
tests/                          Offline tests
AF Out-of-Sample Dataset.xlsx   Original annotation workbook
results/                        Local request logs and saved run snapshots, ignored by Git
```

## Setup and offline checks

Python 3.10 or newer; local MLX inference requires Apple Silicon. The experiment was run with Python 3.14 on an Apple M4 with 24 GB memory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-analysis.txt
# Needed only to run the local model:
python -m pip install -r requirements-local.txt

# Inspect the six-model, frozen-prompt comparison without sending requests:
python -m src.evaluate

# Run offline tests:
python -m unittest discover -s tests -v
```

The default dry-run plans 200 PhraseBank items and 76 out-of-sample items for each of six models. The cleaned datasets are committed, so these checks do not need raw PhraseBank files. The optional raw-source integration test is skipped if the download is absent.

## Configuration and prompts

Edit [configs/experiment.json](configs/experiment.json) for model IDs, provider settings, token limits, datasets, the eight prompt paths and experiment defaults: 25 validation items, 200 test items, a $4.99 budget and four workers. [prompts/README.md](prompts/README.md) explains the eight strategies. Prompt selection uses only PhraseBank validation data; the frozen prompt is then used for both test datasets.

The runner uses OpenRouter for hosted models and MLX for local Gemma 1B. Every request specifies an explicit model; provider fallback is disabled. Actual returned model, provider, usage and cost are recorded in the logs. The final report also preserves the provider change used to recover the Gemma 12B run.

## Running the protocol again

Store `OPENROUTER_API_KEY` in your local `.env`, following `.env.example`. Credentials are ignored by Git. These commands send billable requests:

```bash
set -a
source .env
set +a
python -m src.experiment --stage all --output-dir results/rerun
```

Repeat the same command and output directory to resume a run made with the current configuration. The runner reuses completed responses and stops when its budget reserve is reached. Changing prompts, data or settings requires a new output directory.

The original budgeted run is preserved locally at `results/experiment-20261130-budgeted` with its original configuration snapshots and fingerprints. Keep that archive intact; use a separate directory for reruns after this repository cleanup. No paid inference is needed to inspect the committed report and exports.

To regenerate charts and exports from the original local logs, writing a separate copy for review:

```bash
python -m src.plot_results --experiment results/experiment-20261130-budgeted \
  --allow-budget-trim --output-dir results/rebuilt-report
```

The cost chart includes local Gemma at $0 API cost. Its axis is linear near zero and logarithmic above $0.001. Accuracy error bars are unadjusted 95% Wilson intervals.

## Data and result files

See [data/README.md](data/README.md) for dataset sizes, splits, the preparation rules. The original annotation workbook is retained unchanged. To rebuild cleaned data from local originals, run `python -m src.prepare_data`; this requires the workbook and `data/raw/financial_phrasebank/Sentences_50Agree.txt`.

The final report folder contains:

- `summary.csv`: scores and cost per 1000 on the shared 183 PhraseBank and 76 out-of-sample items.
- `matched_predictions.csv`: the predictions used for those comparisons.
- `prompt_predictions.csv`: predictions from the eight-prompt validation comparison.
- `predictions.csv` and `full_run_summary.csv`: all completed test responses, including the extra PhraseBank items completed by five models.
- `tradeoffs.csv`: accuracy differences and API cost savings relative to Fable, with paired bootstrap intervals.
- `metrics.json`, `models.json`, `protocol.json`, `selected_prompt.json` and `coverage.json`: scoring details and experiment settings.
- `cost_accounting.json`: recorded experiment spend and its reconciliation with earlier smoke-test charges.

Invalid responses count as incorrect. Macro-F1 gives equal weight to the negative, neutral and positive classes. Small score differences on these samples should be interpreted with the reported uncertainty. The 4B/local comparison also differs in serving and quantization, so it does not isolate model size alone.

## Attribution

Financial PhraseBank: Malo et al. (2014), *Good debt or bad debt: Detecting semantic orientations in economic texts*. [Paper](https://arxiv.org/abs/1307.5336), [dataset](https://huggingface.co/datasets/takala/financial_phrasebank). The cleaned data retain the source's **CC BY-NC-SA 3.0** terms; see [data/LICENSE.txt](data/LICENSE.txt). The pinned download URL and checksum are in [data/README.md](data/README.md).

Recent-news excerpts remain attributed to their publishers through the workbook and CSV source fields.
