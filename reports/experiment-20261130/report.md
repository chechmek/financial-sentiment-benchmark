# Financial sentiment experiment

**Budget-limited run:** Fable completed all 76 recent-news items and 183 of the planned 200 PhraseBank test items; 17 remain unprocessed. The other five models completed all 200 PhraseBank items. Main tables and figures compare all six models on the same 183 PhraseBank items and the same 76 recent-news items. The full available results are preserved separately in `full_run_summary.csv` and `predictions.csv`.

Frozen prompt: **zero_shot**. Selected on macro-F1 using 25 shared PhraseBank validation items.

Top macro-F1 was tied by Zero-shot, Analyst role, Decomposition, Few-shot, Label comparison, Self-check. The fixed tie-break selected the lowest observed cost, then prompt length. This is not evidence that the chosen strategy is more accurate than the tied alternatives.

## Prompt comparison

| Strategy | Accuracy | Macro-F1 | Cost per 1000 |
|---|---:|---:|---:|
| Zero-shot | 92.0% | 0.907 | $9.069 |
| Analyst role | 92.0% | 0.907 | $9.672 |
| Financial rules | 84.0% | 0.810 | $12.576 |
| Decomposition | 92.0% | 0.907 | $10.203 |
| One-shot | 88.0% | 0.875 | $11.926 |
| Few-shot | 92.0% | 0.907 | $10.773 |
| Label comparison | 92.0% | 0.907 | $10.816 |
| Self-check | 92.0% | 0.907 | $11.062 |

## PhraseBank results

| Model | n | Accuracy | Macro-F1 | Cost per 1000 |
|---|---:|---:|---:|---:|
| Fable 5.2 | 183 | 90.2% | 0.905 | $10.3653 |
| Gemini 3.8 Flash | 183 | 80.3% | 0.818 | $0.1619 |
| Gemma 3 27B | 183 | 80.9% | 0.809 | $0.0089 |
| Gemma 3 12B | 183 | 80.9% | 0.821 | $0.0084 |
| Gemma 3 4B | 183 | 38.8% | 0.417 | $0.0034 |
| Gemma 3 1B (local, 4-bit) | 183 | 74.3% | 0.719 | No API bill* |

## Out-of-sample results

| Model | n | Accuracy | Macro-F1 | Cost per 1000 |
|---|---:|---:|---:|---:|
| Fable 5.2 | 76 | 84.2% | 0.828 | $11.0398 |
| Gemini 3.8 Flash | 76 | 84.2% | 0.818 | $0.2193 |
| Gemma 3 27B | 76 | 85.5% | 0.833 | $0.0084 |
| Gemma 3 12B | 76 | 85.5% | 0.830 | $0.0079 |
| Gemma 3 4B | 76 | 67.1% | 0.537 | $0.0030 |
| Gemma 3 1B (local, 4-bit) | 76 | 73.7% | 0.651 | No API bill* |

Reported API cost for prompt selection and final evaluation: **$4.942914**. Earlier smoke tests are additional.

`tradeoffs.csv` gives each model's accuracy change in percentage points, paired bootstrap interval and API-fee reduction relative to Fable on the same items. A 100% API-fee reduction for local inference excludes laptop operating costs.

`predictions.csv` contains every completed model request, `matched_predictions.csv` contains the shared items used in the main figures, and `prompt_predictions.csv` contains prompt-selection responses. They publish labels, predictions, status and usage so scores can be independently recomputed without another API run. Full raw API responses and local credentials are not included in this report directory.

*Local API charges are zero; this is not a claim of zero economic inference cost. Quantized 1B weights are executed on this Apple Silicon laptop; model loading is outside per-item latency. Hosted latency includes service overhead and may depend on concurrent load. Client backoff/queue time is excluded where transport timing is available.

## Figures

the![01_prompt_comparison](./01_prompt_comparison.png)
![03_model_comparison](./03_model_comparison.png)
![Accuracy versus inference cost, including local Gemma 1B](./05_accuracy_cost.png)

Local Gemma 1B is included at $0 API cost in both panels. Laptop compute, energy and hardware costs are excluded; the cost axis is linear near zero and logarithmic above $0.001.

## Reproduction

Raw run directory: `results/experiment-20261130-budgeted` (ignored by Git). Regenerate these figures with `python -m src.plot_results --experiment results/experiment-20261130-budgeted --output-dir reports/experiment-20261130` `--allow-budget-trim`. This flag explicitly aligns all models to the shared completed items after the verified budget stop.
