# Data used in the final experiment

Only two cleaned datasets are needed. They are committed and ready to use; downloaded raw files are local and ignored by Git.

| File | Contents |
|---|---|
| `processed/phrasebank_50.csv` | 4,836 cleaned Financial PhraseBank sentences. “50” refers to the source version's minimum annotator agreement, not the number of rows. |
| `processed/recent_news.csv` | All 76 manually labeled out-of-sample news items, copied from recent articles. |
| `LICENSE.txt` | The Financial PhraseBank license, retained alongside the cleaned data. |

## PhraseBank

The original 4,846 rows become 4,836 after removing:

- **Six duplicate rows:** the same normalized text and label appeared more than once; one copy was kept.
- **Four rows with conflicting labels:** two texts each had contradictory source labels; all copies of those texts were excluded.

Text cleaning normalizes Unicode and whitespace. It preserves case, punctuation, numbers, currency, percentages and negation. Labels are not generated or revised by an LLM.

A fixed seed assigns a stratified split: **2,900 training, 967 validation and 969 test items**. The final experiment compared prompts on 25 validation items and models on the same 183 completed test items. The unused 66%, 75% and unanimous-agreement variants are not part of this repository's experiment.

## Out-of-sample news

The 76 items contain **32 positive, 23 negative and 21 neutral** labels. There are 47 headlines and 29 article leads, dated November 2–20, 2026. All rows are test-only, and none were removed. There is no exact normalized text overlap with PhraseBank.

The project owner confirmed these labels as final on November 30, 2026. The `label_status` values in the original cleaned CSV and archived predictions record their status at inference time; that metadata is retained so the saved input hashes remain valid. The label values and evaluation scores did not change when their status was confirmed.

`quality_flags` retains three source-link issues for transparency: N010 has a source-name/URL mismatch; N025 and N065 link to topic pages. The texts and labels are retained. The original `AF Out-of-Sample Dataset.xlsx` workbook is unchanged.

## CSV columns

For evaluation, the essential columns are `id`, `text`, `label` and `split`. The other columns preserve source information: text type, company, date, publisher, article URL, sector, original annotator labels, source row and quality flags. Blank metadata fields in PhraseBank are expected.

## Rebuilding from local originals

Run `python -m src.prepare_data` from the repository root. It requires the original workbook and `data/raw/financial_phrasebank/Sentences_50Agree.txt`. Extract the source archive linked below into the ignored `raw/financial_phrasebank/` directory if it is not already present.

The script rewrites only the two cleaned CSVs and prints row counts, removal counts, split information and source checksums to the terminal. Downloaded raw files remain unchanged and are not committed. Financial PhraseBank derivatives retain the terms in [LICENSE.txt](LICENSE.txt).

Pinned PhraseBank source: [download archive](https://huggingface.co/datasets/takala/financial_phrasebank/resolve/598b6aad98f7c8d67be161b12a4b5f2497e07edd/data/FinancialPhraseBank-v1.0.zip).

Archive SHA-256: `0e1a06c4900fdae46091d031068601e3773ba067c7cecb5b0da1dcba5ce989a6`.
