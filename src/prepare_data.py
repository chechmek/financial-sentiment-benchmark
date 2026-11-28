"""Rebuild cleaned CSV datasets from immutable local sources."""
import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("negative", "neutral", "positive")
ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["id", "dataset", "text", "label", "label_status", "split", "text_type",
          "company", "date", "source", "source_url", "sector", "label_a", "label_b",
          "original_row", "quality_flags"]


def clean_text(value):
    # Preserve case, punctuation, financial quantities and negation.
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(value or ""))).strip()


def text_key(text):
    return clean_text(text).casefold()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows, fields=FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def assign_splits(rows, seed=42):
    """One stratified 60/20/20 split, inherited by all agreement subsets."""
    for label in LABELS:
        group = sorted((r for r in rows if r["label"] == label), key=lambda r: r["id"])
        random.Random(f"{seed}:{label}").shuffle(group)
        train_end, val_end = int(len(group) * .6), int(len(group) * .8)
        for i, row in enumerate(group):
            row["split"] = "train" if i < train_end else "validation" if i < val_end else "test"


def prepare_phrasebank(raw_dir, seed):
    groups = defaultdict(list)
    broad = raw_dir / "Sentences_50Agree.txt"
    for line_no, line in enumerate(broad.read_text(encoding="iso-8859-1").splitlines(), 1):
        text, label = line.rsplit("@", 1)
        text, label = clean_text(text), label.strip().lower()
        if not text or label not in LABELS:
            raise ValueError(f"Invalid PhraseBank observation at line {line_no}")
        groups[text_key(text)].append((line_no, text, label))
    rows, excluded = [], []
    for key, entries in groups.items():
        conflict = len({e[2] for e in entries}) > 1
        for i, (line_no, text, label) in enumerate(entries):
            if conflict or i:
                excluded.append(dict(dataset="phrasebank", original_row=line_no,
                                     reason="conflicting_labels" if conflict else "duplicate_text",
                                     text=text, label=label))
        if conflict:
            continue
        line_no, text, label = entries[0]
        row = dict.fromkeys(FIELDS, "")
        row.update(id="fpb_" + hashlib.sha256(key.encode()).hexdigest()[:16],
                   dataset="phrasebank", text=text, label=label,
                   label_status="human_majority", text_type="sentence",
                   source="FinancialPhraseBank-v1.0", original_row=line_no)
        rows.append(row)
    assign_splits(rows, seed)
    subsets = {"phrasebank_50": rows}
    for agreement in ("66", "75", "All"):
        name = f"Sentences_{agreement}Agree.txt"
        keys = {text_key(line.rsplit("@", 1)[0]) for line in
                (raw_dir / name).read_text(encoding="iso-8859-1").splitlines()}
        subset_name = "phrasebank_allagree" if agreement == "All" else f"phrasebank_{agreement}"
        subsets[subset_name] = [dict(r, label_status="human_unanimous" if agreement == "All"
                                    else f"human_agreement_{agreement}") for r in rows
                                if text_key(r["text"]) in keys]
    return subsets, excluded


def prepare_recent(workbook):
    import openpyxl  # Only data preparation needs this dependency.
    book = openpyxl.load_workbook(workbook, read_only=False, data_only=True)
    sheet = book["All news"]
    expected = ["id", "text (what we label)", "label A (by Jules)", "label B", "final label",
                "text type", "headline (only as reference)", "company", "date", "source", "link", "sector"]
    if [sheet.cell(1, c).value for c in range(1, 13)] != expected:
        raise ValueError("Workbook headers changed; update the explicit column mapping first.")
    rows, excluded, seen_ids, seen_text = [], [], set(), set()
    for line_no, cells in enumerate(sheet.iter_rows(min_row=2, max_col=12), 2):
        values = [c.value for c in cells]
        if not any(v is not None for v in values):
            continue
        item_id, text, a, b, final, kind, _, company, date, source, _, sector = values
        text, a, b, final = map(clean_text, (text, a, b, final))
        a, b, final = a.lower(), b.lower(), final.lower()
        label = final or a
        if label in ("drop", "unsure"):
            excluded.append(dict(dataset="recent_news", original_row=line_no,
                                 reason=f"annotation_{label}", text=text, label=label))
            continue
        if not item_id or not text or label not in LABELS:
            raise ValueError(f"Missing/invalid ID, text or label at workbook row {line_no}")
        if item_id in seen_ids or text_key(text) in seen_text:
            raise ValueError(f"Duplicate recent-news ID/text at row {line_no}; adjudicate manually.")
        seen_ids.add(item_id)
        seen_text.add(text_key(text))
        url = cells[10].hyperlink.target if cells[10].hyperlink else clean_text(values[10])
        flags = []
        if not url.startswith(("https://", "http://")):
            flags.append("missing_article_url")
        if "/topic/" in url:
            flags.append("topic_page_url")
        if "reuters" in str(source).lower() and "bernama.com" in url:
            flags.append("source_url_mismatch_review")
        row = dict.fromkeys(FIELDS, "")
        status = "final_reviewed" if final else "provisional_pending_adjudication" if b else "provisional_single_annotator"
        row.update(id=item_id, dataset="recent_news", text=text, label=label,
                   label_status=status, split="test", text_type=clean_text(kind),
                   company=clean_text(company), date=date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else clean_text(date),
                   source=clean_text(source), source_url=url, sector=clean_text(sector),
                   label_a=a, label_b=b, original_row=line_no, quality_flags=";".join(flags))
        rows.append(row)
    book.close()
    return rows, excluded


def prepare(root=ROOT, seed=42):
    raw = root / "data/raw/financial_phrasebank"
    subsets, excluded = prepare_phrasebank(raw, seed)
    recent, news_excluded = prepare_recent(root / "AF Out-of-Sample Dataset.xlsx")
    overlap = {text_key(r["text"]) for r in subsets["phrasebank_50"]} & {text_key(r["text"]) for r in recent}
    if overlap:
        raise ValueError("Recent-news data overlaps PhraseBank; resolve before evaluation.")
    datasets = dict(subsets, recent_news=recent)
    summary = {}
    for name, rows in datasets.items():
        write_csv(root / f"data/processed/{name}.csv", rows)
        summary[name] = dict(rows=len(rows), labels=dict(Counter(r["label"] for r in rows)),
                             splits=dict(Counter(r["split"] for r in rows)),
                             label_status=dict(Counter(r["label_status"] for r in rows)),
                             flagged_ids=[r["id"] for r in rows if r["quality_flags"]])
    excluded += news_excluded
    write_csv(root / "data/processed/exclusions.csv", excluded,
              ["dataset", "original_row", "reason", "text", "label"])
    sources = [root / "AF Out-of-Sample Dataset.xlsx", *sorted(raw.glob("Sentences_*.txt"))]
    manifest = dict(schema_version=1, seed=seed, split_fractions=dict(train=.6, validation=.2, test=.2),
                    cleaning="NFC Unicode, collapse whitespace, normalize label spelling; preserve financial text. "
                    "Remove same-label PhraseBank duplicates; exclude every row of conflicting text groups globally. "
                    "All PhraseBank subsets inherit the broad dataset split. Recent news stays test-only.",
                    sources={str(p.relative_to(root)): digest(p) for p in sources},
                    datasets=summary, excluded_rows=len(excluded),
                    recent_news_phrasebank_normalized_overlap=len(overlap))
    (root / "data/processed/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return datasets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(seed=args.seed)
