# The eight tested prompts

Each JSON file contains the exact system instruction and user template tested in the final budgeted experiment. Only the news text is substituted for `{text}`. Every prompt uses the same investor perspective and requests one label: `positive`, `negative` or `neutral`.

| File | Strategy |
|---|---|
| `zero_shot.json` | Direct classification instruction; selected for the model comparison |
| `role.json` | Adds a financial-analyst role |
| `financial_rules.json` | Adds guidance on financial implications and mixed signals |
| `decomposition.json` | Asks the model to identify the subject, development and direction internally |
| `one_shot.json` | Adds one synthetic positive example |
| `few_shot.json` | Adds synthetic examples for all three labels |
| `label_comparison.json` | Asks the model to compare the three candidate labels internally |
| `self_check.json` | Asks for one internal check before returning the label |

All eight were tested on the same 25 PhraseBank validation items with Fable 5.2. Six tied on macro-F1; the cost tie-break selected zero-shot. The exact frozen prompt and selection metrics are also saved in [selected_prompt.json](../reports/experiment-20261130/selected_prompt.json).

The examples are synthetic and are not evaluation observations. The one-shot prompt includes only a positive example, while few-shot covers all three classes, so the comparison changes both example count and class coverage. Internal checks use a single model call, with no explanation requested in the output.
