"""Evaluate explicit model/prompt combinations through OpenRouter (dry-run by default)."""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/experiment.json"
LABELS = ("negative", "neutral", "positive")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_label(text):
    """Accept a single label (or a JSON label); never guess from explanatory prose."""
    if not isinstance(text, str):
        return None
    value = text.strip().lower()
    if value in LABELS:
        return value
    try:
        obj = json.loads(value)
        label = obj.get("label") if isinstance(obj, dict) else obj
        return label if label in LABELS else None
    except (ValueError, TypeError):
        return None


def calculate_metrics(records):
    """Errors and invalid outputs count as incorrect, including in macro F1."""
    n = len(records)
    if not n:
        raise ValueError("Cannot calculate metrics on zero observations")
    confusion = {gold: {pred: 0 for pred in (*LABELS, "invalid_or_error")} for gold in LABELS}
    for row in records:
        confusion[row["gold_label"]][row.get("prediction") or "invalid_or_error"] += 1
    per_class = {}
    for label in LABELS:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted = sum(confusion[g][label] for g in LABELS)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        per_class[label] = dict(precision=precision, recall=recall,
                                f1=2 * tp / (support + predicted) if support + predicted else 0.0,
                                support=support)
    known_costs = [r["cost_usd"] for r in records if r.get("cost_usd") is not None]
    # Zero is a valid reported cost; missing cost must remain unknown.
    complete_cost = len(known_costs) == n
    tokens = {key: sum(r[key] for r in records if r.get(key) is not None)
              if all(r.get(key) is not None for r in records) else None
              for key in ("prompt_tokens", "completion_tokens")}
    return dict(n=n, accuracy=sum(r.get("prediction") == r["gold_label"] for r in records) / n,
                macro_f1=statistics.mean(v["f1"] for v in per_class.values()),
                balanced_accuracy=statistics.mean(v["recall"] for v in per_class.values()),
                majority_baseline_accuracy=max(Counter(r["gold_label"] for r in records).values()) / n,
                valid_outputs=sum(r.get("prediction") in LABELS for r in records),
                api_errors=sum(r["status"] == "api_error" for r in records),
                invalid_outputs=sum(r["status"] == "invalid_output" for r in records),
                known_cost_usd=sum(known_costs), unknown_cost_requests=n - len(known_costs),
                total_cost_usd=sum(known_costs) if complete_cost else None,
                cost_per_1000_usd=sum(known_costs) / n * 1000 if complete_cost else None,
                mean_latency_seconds=statistics.mean(r["latency_seconds"] for r in records),
                **tokens, per_class=per_class, confusion_matrix=confusion)


class RouterError(RuntimeError):
    def __init__(self, message, fatal=False, request_sent=True, billed_cost_usd=None):
        super().__init__(message)
        self.fatal = fatal
        self.request_sent = request_sent
        self.billed_cost_usd = billed_cost_usd


class OpenRouterClient:
    def __init__(self, api_key, base_url="https://openrouter.ai/api/v1", timeout=90):
        self.api_key, self.base_url, self.timeout = api_key, base_url.rstrip("/"), timeout

    def complete(self, payload):
        request = Request(self.base_url + "/chat/completions", data=json.dumps(payload).encode(),
                          headers={"Authorization": f"Bearer {self.api_key}",
                                   "Content-Type": "application/json", "X-Title": "Financial Sentiment Benchmark"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except HTTPError as exc:
            # Do not dump headers, credentials or untrusted provider error bodies.
            raise RouterError(f"HTTP {exc.code}: {exc.reason}", fatal=exc.code in (400, 401, 402, 403, 404, 429),
                              billed_cost_usd=0.0 if exc.code == 429 else None) from exc
        except (URLError, TimeoutError, ValueError, OSError) as exc:
            raise RouterError(f"Transport/JSON error ({type(exc).__name__}); billing may be unknown", fatal=True) from exc
        if not isinstance(result, dict):
            raise RouterError("Unexpected API response type", fatal=True)
        return result


def load_plan(config_path, dataset_names=None, model_names=None, prompt_names=None, limit=None):
    config = config_path if isinstance(config_path, dict) else read_json(config_path)
    dataset_names = config["default_datasets"] if dataset_names is None else dataset_names
    if prompt_names is None:
        prompt_names = config.get("default_prompts")
    models = config["models"] if model_names is None else [m for m in config["models"] if m["name"] in model_names]
    prompt_specs = config["prompts"] if prompt_names is None else [p for p in config["prompts"] if p["name"] in prompt_names]
    if not models or not prompt_specs or not dataset_names:
        raise ValueError("Select at least one model, prompt and dataset")
    for selected, found in ((model_names, [m["name"] for m in models]), (prompt_names, [p["name"] for p in prompt_specs])):
        if selected and set(selected) != set(found):
            raise ValueError("Unknown model or prompt name")
    for values in (models, prompt_specs):
        if len({v["name"] for v in values}) != len(values):
            raise ValueError("Model/prompt names must be unique")
    prompts = [{"name": p["name"], **read_json(ROOT / p["path"])} for p in prompt_specs]
    for p in prompts:
        if not p.get("system") or p.get("user", "").count("{text}") != 1:
            raise ValueError("Each prompt needs system text and exactly one {text} placeholder")
    datasets, source_hashes = {}, {}
    sample_size = config.get("sample_size") if limit is None else (None if limit == 0 else limit)
    if sample_size is not None and sample_size < 1:
        raise ValueError("Sample size must be positive or null (CLI --limit 0 means full dataset)")
    for name in dataset_names:
        spec = config["datasets"][name]
        path = ROOT / spec["path"]
        source_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == spec["split"]]
        if not rows or any(not r["text"].strip() or r["label"] not in LABELS for r in rows):
            raise ValueError(f"Empty or invalid dataset: {name}/{spec['split']}")
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate IDs in {name}")
        rows.sort(key=lambda r: fingerprint([config.get("seed", 42), r["id"]]))
        datasets[name] = rows[:sample_size] if sample_size else rows
    for m in models:
        if "/" not in m["id"] or m["id"].startswith(("openrouter/", "~")):
            raise ValueError("Use an explicit provider/model ID, not an automatic model router/alias")
    defaults = config.get("parameters", {})
    for m in models:
        parameters = {**defaults, **m.get("parameters", {})}
        allowed = {"temperature", "max_tokens", "top_p", "seed", "reasoning", "response_format"}
        if set(parameters) - allowed:
            raise ValueError(f"Unsupported model parameter keys: {set(parameters) - allowed}")
    if config.get("provider", {}).get("allow_fallbacks") is not False:
        raise ValueError("Set provider.allow_fallbacks=false for comparable benchmark runs")
    plan = dict(config=config, models=models, prompts=prompts, datasets=datasets, source_hashes=source_hashes)
    plan["fingerprint"] = fingerprint(plan)
    return plan


def make_payload(config, model, prompt, text):
    parameters = {**config.get("parameters", {}), **model.get("parameters", {})}
    # A null per-model override removes a parameter unsupported by that model.
    parameters = {k: v for k, v in parameters.items() if v is not None}
    return {**parameters,
            "model": model["id"], "stream": False, "provider": model.get("provider", config["provider"]),
            "messages": [{"role": "system", "content": prompt["system"]},
                         {"role": "user", "content": prompt["user"].replace("{text}", text)}]}


def number_or_none(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else None


def evaluate_one(client, payload, row, dataset, model_name, prompt_name, request_key):
    start = time.perf_counter()
    response, error, fatal, rejected_cost = {}, None, False, None
    try:
        response = client.complete(payload)
    except RouterError as exc:
        if not exc.request_sent:
            raise
        error, fatal = str(exc), exc.fatal
        rejected_cost = exc.billed_cost_usd
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = choice.get("message")
    content = message.get("content", "") if isinstance(message, dict) else ""
    prediction = parse_label(content)
    finish_reason = choice.get("finish_reason")
    # A truncated label is not a successful classification, even if it parses.
    if finish_reason not in ("stop", "eos"):
        prediction = None
    if response.get("error"):
        error, fatal = "Provider returned an API error; see response payload", True
    if error:
        prediction = None
    status = "api_error" if error else "ok" if prediction else "invalid_output"
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    record = dict(request_key=request_key, dataset=dataset, item_id=row["id"],
                  model_name=model_name, requested_model=payload["model"],
                  returned_model=response.get("model"), provider=response.get("provider"),
                  prompt_name=prompt_name, gold_label=row["label"], label_status=row.get("label_status"),
                  text_type=row.get("text_type"), prediction=prediction, status=status,
                  correct=prediction == row["label"], error=error,
                  latency_seconds=response.get("client_transport_seconds", time.perf_counter() - start),
                  wall_seconds=time.perf_counter() - start,
                  prompt_tokens=number_or_none(usage.get("prompt_tokens")),
                  completion_tokens=number_or_none(usage.get("completion_tokens")),
                  cost_usd=number_or_none(usage.get("cost", rejected_cost)),
                  finish_reason=finish_reason, response=response,
                  created_at=datetime.now(timezone.utc).isoformat())
    return record, fatal


def save_reports(output_dir, records, plan):
    groups = {}
    for row in records:
        groups.setdefault((row["dataset"], row["model_name"], row["prompt_name"]), []).append(row)
    summaries = [dict(dataset=d, model=m, prompt=p, planned_n=len(plan["datasets"][d]),
                      complete=len(rs) == len(plan["datasets"][d]), **calculate_metrics(rs))
                 for (d, m, p), rs in groups.items()]
    (output_dir / "metrics.json").write_text(json.dumps(summaries, indent=2) + "\n")
    columns = ["dataset", "model", "prompt", "planned_n", "n", "complete", "accuracy", "macro_f1", "balanced_accuracy",
               "majority_baseline_accuracy", "valid_outputs", "api_errors", "invalid_outputs",
               "prompt_tokens", "completion_tokens", "known_cost_usd", "unknown_cost_requests",
               "total_cost_usd", "cost_per_1000_usd", "mean_latency_seconds"]
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    prediction_columns = ["dataset", "item_id", "model_name", "requested_model", "returned_model", "provider",
                          "prompt_name", "gold_label", "label_status", "text_type", "prediction", "status",
                          "correct", "error", "latency_seconds", "prompt_tokens", "completion_tokens", "cost_usd"]
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=prediction_columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def run(plan, output_dir, client):
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run.json"
    if manifest_path.exists():
        if read_json(manifest_path)["fingerprint"] != plan["fingerprint"]:
            raise ValueError("Run settings/data changed; use a new output directory")
    elif any(output_dir.iterdir()):
        raise ValueError("Output directory is nonempty but has no run manifest")
    else:
        manifest_path.write_text(json.dumps(dict(**plan, created_at=datetime.now(timezone.utc).isoformat()), indent=2) + "\n")
    ledger = output_dir / "requests.jsonl"
    records = []
    if ledger.exists():
        # Fail clearly on damaged/truncated logs instead of repeating paid requests.
        records = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
    seen = {r["request_key"] for r in records}
    total = sum(map(len, plan["datasets"].values())) * len(plan["models"]) * len(plan["prompts"])
    config = plan["config"]
    try:
        with ledger.open("a", encoding="utf-8") as f:
            for dataset, rows in plan["datasets"].items():
                for model in plan["models"]:
                    for prompt in plan["prompts"]:
                        for row in rows:
                            key = fingerprint([dataset, row["id"], model["name"], prompt["name"]])
                            if key in seen:
                                continue
                            payload = make_payload(config, model, prompt, row["text"])
                            record, fatal = evaluate_one(client, payload, row, dataset, model["name"], prompt["name"], key)
                            f.write(json.dumps(record, ensure_ascii=False) + "\n")
                            f.flush()
                            os.fsync(f.fileno())
                            records.append(record)
                            seen.add(key)
                            print(f"[{len(records)}/{total}] {dataset} {model['name']} {prompt['name']} {row['id']}: {record['status']}", flush=True)
                            if fatal:
                                raise RouterError(record["error"], fatal=True)
                            time.sleep(config.get("request_delay_seconds", 0))
    finally:
        save_reports(output_dir, records, plan)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--models", nargs="+", help="Configured model names, not IDs")
    parser.add_argument("--prompts", nargs="+")
    parser.add_argument("--limit", type=int, help="Items per dataset; 0 uses the entire selected split")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true", help="Send billable requests (otherwise just print plan)")
    args = parser.parse_args()
    try:
        plan = load_plan(args.config.resolve(), args.datasets, args.models, args.prompts, args.limit)
        total = sum(map(len, plan["datasets"].values())) * len(plan["models"]) * len(plan["prompts"])
        print(json.dumps(dict(mode="execute" if args.execute else "dry_run", requests=total,
                              datasets={k:len(v) for k,v in plan["datasets"].items()},
                              models=[m["id"] for m in plan["models"]], prompts=[p["name"] for p in plan["prompts"]]), indent=2))
        if not args.execute:
            return
        key_env = plan["config"].get("api_key_env", "OPENROUTER_API_KEY")
        api_key = os.environ.get(key_env)
        if not api_key:
            raise ValueError(f"Set {key_env} in your environment before --execute")
        output = args.output_dir or ROOT / "results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        client = OpenRouterClient(api_key, plan["config"].get("base_url", "https://openrouter.ai/api/v1"),
                                  plan["config"].get("timeout_seconds", 90))
        run(plan, output.resolve(), client)
        print(f"Saved results to {output}")
    except (ValueError, KeyError, OSError, RouterError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
