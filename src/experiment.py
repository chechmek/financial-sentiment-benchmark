"""Run fixed prompt selection, freeze the winner, and evaluate held-out data."""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

from .evaluate import DEFAULT_CONFIG, ROOT, OpenRouterClient, RouterError, fingerprint, load_plan, read_json, run


def stage_config(stage):
    """Derive both stages from the single final-experiment configuration."""
    config = read_json(DEFAULT_CONFIG)
    if stage == "prompts":
        frontier = config["experiment"]["frontier_model"]
        config["models"] = [m for m in config["models"] if m["name"] == frontier]
        config["default_datasets"] = ["phrasebank"]
        config["default_prompts"] = [p["name"] for p in config["prompts"]]
        config["sample_size"] = config["experiment"]["prompt_size"]
    elif stage != "models":
        raise ValueError(f"Unknown experiment stage: {stage}")
    return config


class SpendGuard:
    """Reserve a conservative completion allowance for every in-flight request."""
    def __init__(self, client, prices, limit_usd, spent_usd=0):
        self.client, self.prices = client, prices
        self.limit, self.spent, self.pending = limit_usd, spent_usd, 0.0
        self.lock = threading.Lock()
        self.blocked = None
        self.rate_state = {}

    def wait_for_slot(self, model):
        while True:
            with self.lock:
                state = self.rate_state.setdefault(model, {"last": 0, "interval": 3.2 if model.startswith("anthropic/") else .1, "blocked_until": 0})
                delay = max(state["last"] + state["interval"], state["blocked_until"]) - time.monotonic()
                if delay <= 0:
                    state["last"] = time.monotonic()
                    return
            time.sleep(min(delay, 5))

    def complete(self, payload):
        price = self.prices[payload["model"]]
        # UTF-8 byte count plus protocol allowance upper-bounds these short prompts.
        input_bound = sum(len(m["content"].encode()) for m in payload["messages"]) + 1024
        reserve = input_bound * float(price["prompt"]) + payload["max_tokens"] * float(price["completion"])
        with self.lock:
            if self.blocked:
                raise RouterError(self.blocked, fatal=True, request_sent=False)
            if self.spent + self.pending + reserve > self.limit:
                self.blocked = "Experiment budget reserve reached; no further requests sent"
                raise RouterError(self.blocked, fatal=True, request_sent=False)
            self.pending += reserve
        try:
            rejections = []
            transport_seconds = 0.0
            for attempt in range(6):
                self.wait_for_slot(payload["model"])
                started = time.perf_counter()
                try:
                    response = self.client.complete(payload)
                    transport_seconds += time.perf_counter() - started
                    break
                except RouterError as exc:
                    transport_seconds += time.perf_counter() - started
                    if not str(exc).startswith("HTTP 429:") or attempt == 5:
                        raise
                    # A rejected rate-limited request contains no generated completion.
                    rejections.append({"status": 429, "attempt": attempt + 1})
                    with self.lock:
                        state = self.rate_state[payload["model"]]
                        if state["blocked_until"] <= time.monotonic():
                            state["interval"] = min(state["interval"] * 2, 6)
                        state["blocked_until"] = time.monotonic() + 20
                    print("Rate limited; slowing", payload["model"], flush=True)
            if rejections:
                response["client_rate_limit_retries"] = rejections
            response["client_transport_seconds"] = transport_seconds
        except Exception as exc:
            with self.lock:
                self.pending -= reserve
                if not isinstance(exc, RouterError) or exc.billed_cost_usd is None:
                    self.blocked = "A request failed with uncertain billing; inspect logs before resuming"
            raise
        cost = response.get("usage", {}).get("cost")
        with self.lock:
            self.pending -= reserve
            if not isinstance(cost, (int, float)) or cost < 0:
                self.spent += reserve
                self.blocked = "Missing cost: further billable requests stopped"
            else:
                self.spent += cost
        return response


def select_prompt(root):
    summaries = []
    for path in sorted((root / "prompt_selection").glob("*/metrics.json")):
        summaries.extend(read_json(path))
    config = stage_config("prompts")
    expected = {p["name"] for p in config["prompts"]}
    if {r["prompt"] for r in summaries} != expected or any(not r["complete"] or r["api_errors"] for r in summaries):
        raise ValueError("Prompt comparison is incomplete; do not select a winner")
    specs = {p["name"]: p for p in config["prompts"]}
    def size(row):
        p = read_json(ROOT / specs[row["prompt"]]["path"])
        return len((p["system"] + p["user"]).encode())
    winner = min(summaries, key=lambda r: (-r["macro_f1"], r["cost_per_1000_usd"], size(r), r["prompt"]))
    spec = specs[winner["prompt"]]
    snapshot = read_json(ROOT / spec["path"])
    selection = dict(prompt=winner["prompt"], spec=spec, snapshot=snapshot,
                     prompt_sha256=fingerprint(snapshot), validation_metrics=winner,
                     rule="Highest validation macro-F1; ties: lower cost, shorter prompt, name",
                     note="Selected once before inspecting either held-out dataset")
    target = root / "selected_prompt.json"
    if target.exists() and read_json(target) != selection:
        raise ValueError("Frozen selection changed; use a new experiment directory")
    target.write_text(json.dumps(selection, indent=2) + "\n")
    return selection


def ledger_spend(root):
    total = 0.0
    for path in root.rglob("requests.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("cost_usd") is None:
                raise ValueError(f"Unknown billed cost in {path}; inspect before resuming")
            total += row["cost_usd"]
    return total


def main():
    defaults = read_json(DEFAULT_CONFIG)["experiment"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prompts", "models", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/experiment-20261130-budgeted")
    parser.add_argument("--prompt-size", type=int, default=defaults["prompt_size"])
    parser.add_argument("--test-size", type=int, default=defaults["test_size"], help="PhraseBank test rows; 0 uses all 969")
    parser.add_argument("--workers", type=int, default=defaults["workers"])
    parser.add_argument("--budget-usd", type=float, default=defaults["budget_usd"], help="Total API spend across resumed experiment")
    args = parser.parse_args()
    if args.test_size not in (0,) and args.test_size < 76:
        parser.error("Use at least 76 so every recent-news item is included")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    key = os.environ["OPENROUTER_API_KEY"]
    headers = {"Authorization": "Bearer " + key}
    key_info = json.load(urlopen(Request("https://openrouter.ai/api/v1/key", headers=headers), timeout=30))["data"]
    catalog = json.load(urlopen("https://openrouter.ai/api/v1/models", timeout=30))
    prices = {m["id"]: m["pricing"] for m in catalog["data"]}
    for model in stage_config("models")["models"]:
        if model.get("budget_pricing"):
            prices[model["id"]] = model["budget_pricing"]
    spent = ledger_spend(root)
    allowance = key_info.get("limit_remaining")
    limit = min(args.budget_usd, spent + allowance) if allowance is not None else args.budget_usd
    guard = SpendGuard(OpenRouterClient(key, timeout=120), prices, limit, spent)
    (root / "model_catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    protocol = dict(prompt_size=args.prompt_size, test_size=args.test_size, seed=42,
                    selection_metric="macro_f1", model_names=[m["name"] for m in stage_config("models")["models"]],
                    out_of_sample_size=76, budget_usd=args.budget_usd)
    protocol_path = root / "protocol.json"
    if protocol_path.exists():
        previous = read_json(protocol_path)
        if {k:v for k,v in previous.items() if k != "budget_usd"} != {k:v for k,v in protocol.items() if k != "budget_usd"}:
            raise ValueError("Experiment protocol changed; use a new output directory")
        if previous["budget_usd"] != protocol["budget_usd"]:
            with (root / "budget_limit_history.jsonl").open("a") as f:
                f.write(json.dumps({"previous": previous["budget_usd"], "current": protocol["budget_usd"]}) + "\n")
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    if args.stage in ("prompts", "all"):
        config = stage_config("prompts")
        specs = config["prompts"]
        def one_prompt(spec):
            plan = load_plan(config, prompt_names=[spec["name"]], limit=args.prompt_size)
            return run(plan, root / "prompt_selection" / spec["name"], guard)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(one_prompt, spec) for spec in specs]
            for future in as_completed(futures):
                future.result()
        selection = select_prompt(root)
        print("FROZEN PROMPT:", selection["prompt"], flush=True)
    if args.stage in ("models", "all"):
        selection = read_json(root / "selected_prompt.json")
        if fingerprint(read_json(ROOT / selection["spec"]["path"])) != selection["prompt_sha256"]:
            raise ValueError("Frozen prompt file was edited")
        config = stage_config("models")
        config["prompts"] = [selection["spec"]]
        config["default_prompts"] = [selection["prompt"]]
        selected_config = root / "comparison_config.json"
        selected_config.write_text(json.dumps(config, indent=2) + "\n")
        def one_model(model):
            plan = load_plan(selected_config, model_names=[model["name"]], limit=args.test_size)
            if model.get("backend") == "mlx":
                from .local_model import MLXClient
                client = MLXClient(model["id"], revision=model.get("revision"))
            else:
                client = guard
            return run(plan, root / "model_comparison" / model["name"], client)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(one_model, m) for m in config["models"]]
            for future in as_completed(futures):
                future.result()
    print(f"Reported experiment API cost: ${guard.spent:.6f}", flush=True)


if __name__ == "__main__":
    main()
