# Prompt comparison, version 1

Eight fixed, compact prompts for the frontier-model validation experiment. No further candidates will be added based on held-out test results. All candidates use the exact same investor perspective, three label definitions, context restriction, and one-word output requirement. The original November 29 prompts remain unchanged for reproducibility.

| File | Strategy | Change from the common baseline |
|---|---|---|
| `zero_shot.json` | Zero-shot | Common instruction only |
| `role.json` | Role prompting | Adds a careful financial-analyst role |
| `financial_rules.json` | Explicit task guidance | Distinguishes financial consequences from wording and handles mixed signals |
| `decomposition.json` | Task decomposition | Identifies subject, development and direction internally |
| `one_shot.json` | One-shot | Adds one synthetic positive example |
| `few_shot.json` | Few-shot | Adds synthetic examples for all three classes |
| `label_comparison.json` | Candidate comparison | Compares all three possible labels against the evidence internally |
| `self_check.json` | Self-check | Requests one internal check for unsupported assumptions |

These are prompt variants inspired by recognizable strategies, not a claim that each strategy has been isolated causally. In particular, the one-shot variant includes only a positive example, so example-label bias is a limitation; the few-shot variant changes both demonstration count and class coverage. The self-check is one instruction in one API call, not a second model call or self-consistency voting. No prompt requests an explanation in its output, and synthetic demonstrations are not evaluation observations.

Use the same validation observations, model version, provider, reasoning effort and token cap for every candidate. Select by macro-F1, with lower cost and shorter instruction as tie-breakers. A short validation sample is exploratory: do not claim a winner from minor differences. Freeze the selected prompt before comparing all models on PhraseBank test and the recent-news set.

`configs/frontier_prompts.json` uses Claude Fable 5.2 with maximum reasoning effort, an Anthropic-only endpoint and a 2,048-token total completion cap. Hidden reasoning counts toward this cap and is billed even when excluded from the response. This is the frontier model at the configured effort and cap, not a reproduction of an unconstrained leaderboard evaluation. Check truncation and actual cost in a successful paid smoke test before scaling. The default sample is 50 validation items × eight prompts = 400 requests. `--limit 0` uses all 967 validation items = 7,736 requests and may exceed the current $5 monthly cap. The runner relies on the OpenRouter key cap; there is no separate per-run dollar guard.

## Commands

```bash
# Offline plan: does not need an API key or funded credits.
python -m src.evaluate --config configs/frontier_prompts.json

# Load the ignored local credentials in your shell.
set -a
source .env
set +a

# First verify a single frontier request after funding the OpenRouter account.
python -m src.evaluate --config configs/frontier_prompts.json \
  --prompts zero_shot --limit 1 --execute --output-dir results/frontier-smoke-v1

# After checking measured cost and completion status, run the fixed candidate set.
python -m src.evaluate --config configs/frontier_prompts.json \
  --execute --output-dir results/frontier-prompts-v1
```

The initial paid frontier smoke call was rejected with HTTP 402 before the account was funded; a subsequent call succeeded after funding. A $5/month key limit is a spending cap, not a funded balance. The recent-news and PhraseBank test splits remain outside this prompt-selection configuration. The staged driver (`src/experiment.py`) adds a shared spend guard and bounded rate-limit retries; the standalone evaluator above does not have that additional per-experiment guard.
