# Financial sentiment experiment

**Budget-limited run:** Fable completed all 76 recent-news items and 183 of the planned 200 PhraseBank test items; 17 remain unprocessed. The other five models completed all 200 PhraseBank items. Main tables and figures compare all six models on the same 183 PhraseBank items and the same 76 recent-news items. The full available results are preserved separately in `full_run_summary.csv` and `predictions.csv`.

Frozen prompt: **zero_shot**. Selected on macro-F1 using 25 shared PhraseBank validation items.

Top macro-F1 was tied by Zero-shot, Analyst role, Decomposition, Few-shot, Label comparison, Self-check. The fixed tie-break selected the lowest observed cost, then prompt length. This is not evidence that the chosen strategy is more accurate than the tied alternatives.

## Prompt comparison

| Strategy | Accuracy | Macro-F1 | API $/1,000 | Invalid outputs |
|---|---:|---:|---:|---:|
| Zero-shot | 92.0% | 0.907 | $9.069 | 0 |
| Analyst role | 92.0% | 0.907 | $9.672 | 0 |
| Financial rules | 84.0% | 0.810 | $12.576 | 1 |
| Decomposition | 92.0% | 0.907 | $10.203 | 0 |
| One-shot | 88.0% | 0.875 | $11.926 | 0 |
| Few-shot | 92.0% | 0.907 | $10.773 | 0 |
| Label comparison | 92.0% | 0.907 | $10.816 | 0 |
| Self-check | 92.0% | 0.907 | $11.062 | 0 |

## Held-out results

| Model | Dataset | n | Accuracy | Macro-F1 | API $/1,000 | Invalid |
|---|---|---:|---:|---:|---:|---:|
| Fable 5.2 | PhraseBank test | 183 | 90.2% | 0.905 | $10.3653 | 0 |
| Fable 5.2 | Recent news | 76 | 84.2% | 0.828 | $11.0398 | 1 |
| Gemini 3.8 Flash | PhraseBank test | 183 | 80.3% | 0.818 | $0.1619 | 0 |
| Gemini 3.8 Flash | Recent news | 76 | 84.2% | 0.818 | $0.2193 | 0 |
| Gemma 3 27B | PhraseBank test | 183 | 80.9% | 0.809 | $0.0089 | 0 |
| Gemma 3 27B | Recent news | 76 | 85.5% | 0.833 | $0.0084 | 0 |
| Gemma 3 12B | PhraseBank test | 183 | 80.9% | 0.821 | $0.0084 | 0 |
| Gemma 3 12B | Recent news | 76 | 85.5% | 0.830 | $0.0079 | 0 |
| Gemma 3 4B | PhraseBank test | 183 | 38.8% | 0.417 | $0.0034 | 1 |
| Gemma 3 4B | Recent news | 76 | 67.1% | 0.537 | $0.0030 | 0 |
| Gemma 3 1B (local, 4-bit) | PhraseBank test | 183 | 74.3% | 0.719 | No API bill* | 0 |
| Gemma 3 1B (local, 4-bit) | Recent news | 76 | 73.7% | 0.651 | No API bill* | 0 |

Reported API cost for prompt selection and final evaluation: **$4.942914**. Earlier smoke tests are additional.

`tradeoffs.csv` gives each model's accuracy change in percentage points, paired bootstrap interval and API-fee reduction relative to Fable on the same items. A 100% API-fee reduction for local inference excludes laptop operating costs.

`predictions.csv` contains every completed model request, `matched_predictions.csv` contains the shared items used in the main figures, and `prompt_predictions.csv` contains prompt-selection responses. They publish labels, predictions, status and usage so scores can be independently recomputed without another API run. Full raw API responses and local credentials are not included in this report directory.

*Local API charges are zero; this is not a claim of zero economic inference cost. Quantized 1B weights are executed on this Apple Silicon laptop; model loading is outside per-item latency. Hosted latency includes service overhead and may depend on concurrent load. Client backoff/queue time is excluded where transport timing is available.

## Interpretation limits

- PhraseBank test is a deterministic subset if n is below 969; recent news uses all 76 observations.
- The recent-news labels remain provisional. Finalize them before presenting definitive accuracy claims.
- Prompt selection is exploratory because validation is small; no test labels were used to select or revise the prompt.
- Recent-news examples were inspected during the initial data-quality audit before prompt design. Scored prompt ranking and the frozen choice used validation only, so this is not a completely blinded external evaluation.
- Public PhraseBank may have appeared in model training. Training exposure is unknown, and recent publication alone does not prove that a news item was unseen.
- Accuracy intervals are unadjusted 95% Wilson intervals. Paired bootstrap intervals for differences from Fable are in metrics.json; they describe item-sampling uncertainty, not repeated-model stochasticity or article clustering.
- Different datasets have different label proportions. Compare against their own majority baselines and use macro-F1 alongside accuracy.
- Closed-model size is undisclosed. Only the Gemma family provides known size comparisons; quantization and serving also differ.
- The Gemma 12B standard endpoint was rate-limited after one response; remaining requests used DeepInfra's BF16 priority endpoint. Actual billed costs and serving metadata are retained. Rejected requests were archived separately and successful requests were reused.
- Model size, price and performance are not assumed to decline monotonically.
- The Fable run uses maximum reasoning effort with a 2,048-token completion cap; this is not an unconstrained leaderboard run.

## Figures

![01_prompt_comparison](./01_prompt_comparison.png)
![02_frontier_datasets](./02_frontier_datasets.png)
![03_model_comparison](./03_model_comparison.png)
![04_gemma_size](./04_gemma_size.png)
![05_accuracy_cost](./05_accuracy_cost.png)

## Reproduction

Raw run directory: `results/experiment-20261130-budgeted` (ignored by Git). Regenerate these figures with `python -m src.plot_results --experiment results/experiment-20261130-budgeted --output-dir reports/experiment-20261130` `--allow-budget-trim`. This flag explicitly aligns all models to the shared completed items after the verified budget stop.
