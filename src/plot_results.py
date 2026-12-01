"""Export publication-ready charts and a reproducible experiment report."""
import argparse
import csv
import json
import math
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from .evaluate import ROOT, calculate_metrics, read_json

BLUE, ORANGE, TEAL, GREY = "#285A8E", "#CF712F", "#177F72", "#64748B"
PROMPTS = {"zero_shot": "Zero-shot", "role": "Analyst role", "financial_rules": "Financial rules",
           "decomposition": "Decomposition", "one_shot": "One-shot", "few_shot": "Few-shot",
           "label_comparison": "Label comparison", "self_check": "Self-check"}
DATASETS = {"phrasebank_test": "PhraseBank test", "recent_news": "Recent news"}


def wilson(successes, n, z=1.96):
    p, denominator = successes / n, 1 + z*z/n
    midpoint = (p + z*z/(2*n)) / denominator
    width = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return midpoint-width, midpoint+width


def accuracy_error(row):
    lo, hi = wilson(round(row["accuracy"] * row["n"]), row["n"])
    return [row["accuracy"] - lo, hi - row["accuracy"]]


def paired_interval(base, other, seed=42):
    ids = sorted(base)
    difference = np.array([other[i] - base[i] for i in ids], dtype=float)
    rng = np.random.default_rng(seed)
    bootstrap = difference[rng.integers(0, len(ids), size=(2000, len(ids)))].mean(axis=1)
    return dict(accuracy_difference=float(difference.mean()),
                ci95=list(map(float, np.quantile(bootstrap, [.025, .975]))))


def export(fig, target, name, caption):
    fig.text(.01, .01, caption, fontsize=8, color=GREY, va="bottom")
    fig.tight_layout(rect=(0, .075, 1, .95))
    for suffix in ("png", "pdf"):
        fig.savefig(target / f"{name}.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


def plot_prompts(prompt_rows, selection, target):
    prompt_rows.sort(key=lambda r: list(PROMPTS).index(r["prompt"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    y = np.arange(8)
    colors = [TEAL if r["prompt"] == selection["prompt"] else BLUE for r in prompt_rows]
    for ax, metric, title in zip(axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro-F1 (selection metric)")):
        vals = [r[metric] for r in prompt_rows]
        err = np.array([accuracy_error(r) for r in prompt_rows]).T if metric == "accuracy" else None
        ax.barh(y, vals, color=colors, xerr=err, capsize=3, height=.65)
        ax.set_xlim(0, 1.1)
        ax.set_xticks(np.linspace(0,1,6))
        ax.xaxis.set_major_formatter(ticker.PercentFormatter(1))
        ax.set_title(title)
        ax.set_yticks(y, [PROMPTS[r["prompt"]] for r in prompt_rows])
        for i, v in enumerate(vals):
            ax.text(.02, i, f"{v:.1%}", va="center", color="white", weight="bold", fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle(f"Frontier prompt comparison · Fable 5.2 · validation n={prompt_rows[0]['n']}", fontsize=14)
    export(fig,target,"01_prompt_comparison", "Teal marks the frozen prompt. Accuracy whiskers: 95% Wilson intervals; no multiple-comparison correction.\nPrompt selection used validation only; small-sample rankings are exploratory.")



def plot_accuracy_cost(indexed, model_specs, order, labels, target):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    largest_cost = max(indexed[(m, d)]["cost_per_1000_usd"] for m in order for d in DATASETS)
    for ax, (d, title) in zip(axes, DATASETS.items()):
        for i, m in enumerate(order):
            r = indexed[(m, d)]
            local = model_specs[m].get("backend") == "mlx"
            color = ORANGE if local else TEAL if m == "fable-5.2" else BLUE
            ax.scatter(r["cost_per_1000_usd"], r["accuracy"], s=70, color=color,
                       marker="D" if local else "o", zorder=3)
            label = "Gemma 3 1B (local)\n$0 API cost" if local else labels[m]
            ax.annotate(label, (r["cost_per_1000_usd"], r["accuracy"]),
                        xytext=(5, 8 if local else 7 if i % 2 == 0 else -15),
                        textcoords="offset points", fontsize=8, va="bottom" if local else "baseline")
        ax.set_xscale("symlog", linthresh=.001, linscale=.5)
        ax.set_xlim(-.0003, largest_cost * 8)
        ax.set_ylim(0, 1.12)
        ax.set_xticks([0, .001, .01, .1, 1, 10])
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, p: f"${v:g}"))
        ax.set_xlabel("API cost per 1000 classifications")
        ax.set_title(title)
    axes[0].set_ylabel("Accuracy")
    axes[0].yaxis.set_major_formatter(ticker.PercentFormatter(1))
    fig.suptitle("Accuracy versus inference cost", fontsize=14)
    export(fig, target, "05_accuracy_cost",
           "Cost axis is linear from $0 to $0.001, then logarithmic. Local 1B: $0 API fees; laptop operating costs unpriced.\n"
           "Costs reflect billed reasoning, cache effects and the prompts/items/providers used.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=ROOT / "results/experiment-20261130-budgeted")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/experiment-20261130")
    parser.add_argument("--prompts-only", action="store_true")
    parser.add_argument("--allow-budget-trim", action="store_true", help="Compare identical completed items after a budget stop")
    args = parser.parse_args()
    root, target = args.experiment.resolve(), args.output_dir.resolve()
    target.mkdir(parents=True, exist_ok=True)
    selection, protocol = read_json(root / "selected_prompt.json"), read_json(root / "protocol.json")
    prompt_rows = [r for path in sorted((root / "prompt_selection").glob("*/metrics.json")) for r in read_json(path)]
    if args.prompts_only:
        if len(prompt_rows) != 8 or any(not r["complete"] for r in prompt_rows):
            raise ValueError("Prompt comparison is incomplete")
        plot_prompts(prompt_rows, selection, target)
        print("Saved prompt chart")
        return
    model_rows = [r for path in sorted((root / "model_comparison").glob("*/metrics.json")) for r in read_json(path)]
    if len(prompt_rows) != 8 or len(model_rows) != 12 or any(not r["complete"] for r in prompt_rows):
        raise ValueError("All eight prompts and all 12 model/dataset summaries must exist")
    incomplete = [r for r in model_rows if not r["complete"]]
    if incomplete and not args.allow_budget_trim:
        raise ValueError("Incomplete model run; use --allow-budget-trim only for a verified budget stop")
    if any(r["api_errors"] or r["model"] != "fable-5.2" or r["dataset"] != "phrasebank_test" for r in incomplete):
        raise ValueError("Only the verified Fable PhraseBank budget stop may be trimmed")
    config = read_json(root / "comparison_config.json")
    model_specs = {m["name"]: m for m in config["models"]}
    order = list(model_specs)
    labels = {name: model_specs[name]["label"] for name in order}
    indexed = {(r["model"], r["dataset"]): r for r in model_rows}
    records = [json.loads(line) for path in (root / "model_comparison").glob("*/requests.jsonl")
               for line in path.read_text().splitlines()]
    raw_model_rows, raw_records = model_rows, records
    shared_ids = {d: set.intersection(*[{r["item_id"] for r in records if r["model_name"]==m and r["dataset"]==d} for m in order]) for d in DATASETS}
    coverage = dict(budget_limited=bool(incomplete), shared_items={d:len(ids) for d,ids in shared_ids.items()},
                    original_runs=[{k:r[k] for k in ("model","dataset","planned_n","n","complete")} for r in raw_model_rows])
    if incomplete:
        records = [r for r in records if r["item_id"] in shared_ids[r["dataset"]]]
        model_rows = [dict(model=m,dataset=d,prompt=selection["prompt"],planned_n=len(shared_ids[d]),complete=True,
                           **calculate_metrics([r for r in records if r["model_name"]==m and r["dataset"]==d]))
                      for m in order for d in DATASETS]
        indexed = {(r["model"],r["dataset"]):r for r in model_rows}
    correct = {(m,d): {r["item_id"]: int(r["correct"]) for r in records
                       if r["model_name"] == m and r["dataset"] == d}
               for m in order for d in DATASETS}
    for d in DATASETS:
        baseline_ids = set(correct[("fable-5.2", d)])
        if any(set(correct[(m,d)]) != baseline_ids for m in order):
            raise ValueError("Models did not evaluate identical test items")
    if any(r["prompt_name"] != selection["prompt"] for r in records):
        raise ValueError("Held-out evaluation used a different prompt")
    differences = {m: {d: paired_interval(correct[("fable-5.2",d)], correct[(m,d)]) for d in DATASETS} for m in order}
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.titleweight":"bold", "axes.labelcolor":"#253344"})

    plot_prompts(prompt_rows, selection, target)

    frontier = [indexed[("fable-5.2",d)] for d in DATASETS]
    fig, ax = plt.subplots(figsize=(7,5))
    ax.bar(range(2), [r["accuracy"] for r in frontier], color=[BLUE, ORANGE], width=.55,
           yerr=np.array([accuracy_error(r) for r in frontier]).T, capsize=5)
    ax.set_xticks(range(2), [f"{DATASETS[r['dataset']]}\nn={r['n']}" for r in frontier])
    ax.set_ylim(0,1.08); ax.yaxis.set_major_formatter(ticker.PercentFormatter(1))
    ax.set_ylabel("Accuracy")
    for i,r in enumerate(frontier):
        ax.text(i, .025, f"{r['accuracy']:.1%}", color="white", ha="center", weight="bold")
        ax.scatter(i,r["majority_baseline_accuracy"],marker="D",color="white",edgecolors="#172B42",s=50,zorder=5)
    fig.suptitle(f"Fable 5.2 on held-out datasets · {PROMPTS[selection['prompt']]}",fontsize=13)
    export(fig,target,"02_frontier_datasets", "Whiskers: 95% Wilson intervals. Diamonds: dataset-specific majority-class baselines.\nRecent-news labels are final; dataset mix, sources, dates and text formats differ.")

    fig, ax = plt.subplots(figsize=(12,5.6))
    x = np.arange(len(order))
    for offset,(d,color) in zip((-.19,.19),zip(DATASETS,(BLUE,ORANGE))):
        rows=[indexed[(m,d)] for m in order]
        bars=ax.bar(x+offset,[r["accuracy"] for r in rows],width=.36,color=color,label=f"{DATASETS[d]} (n={rows[0]['n']})",
                    yerr=np.array([accuracy_error(r) for r in rows]).T,capsize=3)
        ax.bar_label(bars,labels=[f"{r['accuracy']:.1%}" for r in rows],label_type="center",color="white",fontsize=8,weight="bold")
        ax.axhline(rows[0]["majority_baseline_accuracy"],color=color,linestyle="--",linewidth=1,alpha=.65)
    ax.set_xticks(x,[labels[m].replace(" (local, 4-bit)","\nlocal, 4-bit").replace("Gemma 3 ","Gemma 3\n") for m in order])
    ax.set_ylim(0,1.1);ax.yaxis.set_major_formatter(ticker.PercentFormatter(1));ax.set_ylabel("Accuracy")
    ax.legend(loc="upper right",frameon=False,ncol=2,fontsize=9)
    fig.suptitle(f"Six-model comparison · frozen {PROMPTS[selection['prompt']]} prompt",fontsize=14)
    export(fig,target,"03_model_comparison", "Whiskers: 95% Wilson intervals. Dashed lines: dataset-specific majority baselines. Identical test items per model.\nClosed-model parameter counts are undisclosed; this ordering is not a numeric size scale. Local 1B uses 4-bit weights.")

    gemmas=[m for m in order if "parameters_billion" in model_specs[m]]
    sizes=[model_specs[m]["parameters_billion"] for m in gemmas]
    fig,ax=plt.subplots(figsize=(9,5))
    for d,color in zip(DATASETS,(BLUE,ORANGE)):
        rows=[indexed[(m,d)] for m in gemmas]
        ax.errorbar(sizes,[r["accuracy"] for r in rows],yerr=np.array([accuracy_error(r) for r in rows]).T,
                    color=color,marker="o",capsize=4,label=DATASETS[d],linewidth=2)
    ax.set_xscale("log");ax.set_xticks(sizes,[f"{s}B" for s in sizes]);ax.invert_xaxis()
    ax.set_ylim(0,1.08);ax.yaxis.set_major_formatter(ticker.PercentFormatter(1))
    ax.set_xlabel("Gemma parameter count (shrinking →)");ax.set_ylabel("Accuracy");ax.legend(frameon=False)
    fig.suptitle("Does performance decline as Gemma gets smaller?",fontsize=14)
    export(fig,target,"04_gemma_size", "Lines connect measured values, not a fitted degradation curve. Whiskers: 95% Wilson intervals.\nThe 1B model runs locally with 4-bit quantization; serving and quantization are additional differences.")

    plot_accuracy_cost(indexed, model_specs, order, labels, target)

    metrics=dict(prompt_selection=prompt_rows, model_comparison=model_rows, original_run_metrics=raw_model_rows,
                 coverage=coverage, paired_accuracy_differences=differences)
    (target/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    exported_selection = {**selection, "spec": {**selection["spec"], "path": f"prompts/{selection['prompt']}.json"}}
    for name,data in (("protocol",protocol),("selected_prompt",exported_selection)):
        (target/f"{name}.json").write_text(json.dumps(data,indent=2)+"\n")
    (target/"coverage.json").write_text(json.dumps(coverage,indent=2)+"\n")
    with (target/"summary.csv").open("w",newline="") as f:
        fields=["dataset","model","prompt","n","accuracy","macro_f1","cost_per_1000_usd","total_cost_usd","invalid_outputs","mean_latency_seconds"]
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore",lineterminator="\n")
        writer.writeheader();writer.writerows(model_rows)
    with (target/"full_run_summary.csv").open("w",newline="") as f:
        fields=["dataset","model","prompt","planned_n","n","complete","accuracy","macro_f1","cost_per_1000_usd","total_cost_usd","invalid_outputs"]
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore",lineterminator="\n")
        writer.writeheader();writer.writerows(raw_model_rows)
    prediction_fields=["dataset","item_id","model_name","requested_model","returned_model","provider",
                       "prompt_name","gold_label","label_status","prediction","status","correct",
                       "prompt_tokens","completion_tokens","cost_usd","latency_seconds"]
    prompt_records=[json.loads(line) for path in (root/"prompt_selection").glob("*/requests.jsonl")
                    for line in path.read_text().splitlines()]
    for filename,rows in (("predictions.csv",raw_records),("matched_predictions.csv",records),("prompt_predictions.csv",prompt_records)):
        with (target/filename).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=prediction_fields,extrasaction="ignore",lineterminator="\n")
            writer.writeheader();writer.writerows(rows)
    (target/"models.json").write_text(json.dumps(config["models"],indent=2)+"\n")
    tradeoffs=[]
    for m in order:
        for d in DATASETS:
            r,base=indexed[(m,d)],indexed[("fable-5.2",d)]
            interval=differences[m][d]["ci95"]
            tradeoffs.append(dict(model=m,dataset=d,n=r["n"],accuracy=r["accuracy"],macro_f1=r["macro_f1"],
                                  accuracy_difference_pp=100*(r["accuracy"]-base["accuracy"]),
                                  paired_ci95_low_pp=100*interval[0],paired_ci95_high_pp=100*interval[1],
                                  api_cost_per_1000_usd=r["cost_per_1000_usd"],
                                  api_fee_reduction_percent=100*(1-r["cost_per_1000_usd"]/base["cost_per_1000_usd"]),
                                  local_compute_unpriced=model_specs[m].get("backend")=="mlx"))
    with (target/"tradeoffs.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(tradeoffs[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(tradeoffs)
    tied=[PROMPTS[r["prompt"]] for r in prompt_rows if r["macro_f1"]==selection["validation_metrics"]["macro_f1"]]
    lines=["# Financial sentiment experiment", "",f"Frozen prompt: **{selection['prompt']}**. Selected on macro-F1 using {protocol['prompt_size']} shared PhraseBank validation items.","",
           f"Top macro-F1 was tied by {', '.join(tied)}. The fixed tie-break selected the lowest observed cost, then prompt length. This is not evidence that the chosen strategy is more accurate than the tied alternatives.","",
           "## Prompt comparison","","| Strategy | Accuracy | Macro-F1 | Cost per 1000 |","|---|---:|---:|---:|"]
    if incomplete:
        stopped=incomplete[0]
        lines[2:2]=[f"**Budget-limited run:** Fable completed all {len(shared_ids['recent_news'])} recent-news items and {stopped['n']} of the planned {stopped['planned_n']} PhraseBank test items; {stopped['planned_n']-stopped['n']} remain unprocessed. The other five models completed all {stopped['planned_n']} PhraseBank items. Main tables and figures compare all six models on the same {len(shared_ids['phrasebank_test'])} PhraseBank items and the same {len(shared_ids['recent_news'])} recent-news items. The full available results are preserved separately in `full_run_summary.csv` and `predictions.csv`.",""]
    for r in prompt_rows:
        lines.append(f"| {PROMPTS[r['prompt']]} | {r['accuracy']:.1%} | {r['macro_f1']:.3f} | ${r['cost_per_1000_usd']:.3f} |")
    for d, heading in (("phrasebank_test", "PhraseBank results"), ("recent_news", "Out-of-sample results")):
        lines += ["", f"## {heading}", "", "| Model | n | Accuracy | Macro-F1 | Cost per 1000 |", "|---|---:|---:|---:|---:|"]
        for m in order:
            r=indexed[(m,d)];cost="No API bill*" if model_specs[m].get("backend")=="mlx" else f"${r['cost_per_1000_usd']:.4f}"
            lines.append(f"| {labels[m]} | {r['n']} | {r['accuracy']:.1%} | {r['macro_f1']:.3f} | {cost} |")
    api_cost=sum(r["total_cost_usd"] for r in raw_model_rows+prompt_rows)
    lines += ["",f"Reported API cost for prompt selection and final evaluation: **${api_cost:.6f}**. Earlier smoke tests are additional.","",
              "`tradeoffs.csv` gives each model's accuracy change in percentage points, paired bootstrap interval and API-fee reduction relative to Fable on the same items. A 100% API-fee reduction for local inference excludes laptop operating costs.","",
              "`predictions.csv` contains every completed model request, `matched_predictions.csv` contains the shared items used in the main figures, and `prompt_predictions.csv` contains prompt-selection responses. They publish labels, predictions, status and usage so scores can be independently recomputed without another API run. Full raw API responses and local credentials are not included in this report directory.","",
              "*Local API charges are zero; this is not a claim of zero economic inference cost. Quantized 1B weights are executed on this Apple Silicon laptop; model loading is outside per-item latency. Hosted latency includes service overhead and may depend on concurrent load. Client backoff/queue time is excluded where transport timing is available.","",
              "## Interpretation limits","","- PhraseBank test is a deterministic subset if n is below 969; recent news uses all 76 observations.",
              "- All 76 recent-news labels were confirmed as final by the project owner on 30 November 2026. Archived prediction files retain the label-status metadata recorded at run time; the labels and scores are unchanged.",
              "- Prompt selection is exploratory because validation is small; no test labels were used to select or revise the prompt.",
              "- Recent-news examples were inspected during the initial data-quality audit before prompt design. Scored prompt ranking and the frozen choice used validation only, so this is not a completely blinded external evaluation.",
              "- Public PhraseBank may have appeared in model training. Training exposure is unknown, and recent publication alone does not prove that a news item was unseen.",
              "- Accuracy intervals are unadjusted 95% Wilson intervals. Paired bootstrap intervals for differences from Fable are in metrics.json; they describe item-sampling uncertainty, not repeated-model stochasticity or article clustering.",
              "- Different datasets have different label proportions. Compare against their own majority baselines and use macro-F1 alongside accuracy.",
              "- Closed-model size is undisclosed. Only the Gemma family provides known size comparisons; quantization and serving also differ.",
              "- The Gemma 12B standard endpoint was rate-limited after one response; remaining requests used DeepInfra's BF16 priority endpoint. Actual billed costs and serving metadata are retained. Rejected requests were archived separately and successful requests were reused.",
              "- Model size, price and performance are not assumed to decline monotonically.",
              "- The Fable run uses maximum reasoning effort with a 2,048-token completion cap; this is not an unconstrained leaderboard run.","",
              "## Figures","",*[("![Accuracy versus inference cost, including local Gemma 1B](./05_accuracy_cost.png)\n\n" + 'Local Gemma 1B is included at $0 API cost in both panels. Laptop compute, energy and hardware costs are excluded; the cost axis is linear near zero and logarithmic above $0.001.') if name == "05_accuracy_cost" else f"![{name}](./{name}.png)" for name in ["01_prompt_comparison","02_frontier_datasets","03_model_comparison","04_gemma_size","05_accuracy_cost"]],"",
              "## Reproduction","",f"Raw run directory: `{root.relative_to(ROOT)}` (ignored by Git). Regenerate these figures with `python -m src.plot_results --experiment {root.relative_to(ROOT)} --output-dir {target.relative_to(ROOT)}`" + (" `--allow-budget-trim`. This flag explicitly aligns all models to the shared completed items after the verified budget stop." if incomplete else ".")]
    (target/"report.md").write_text("\n".join(lines)+"\n")
    print(f"Saved five PNG/PDF figures and report to {target}")


if __name__=="__main__":main()
