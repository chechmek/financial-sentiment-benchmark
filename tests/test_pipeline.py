import json
import tempfile
import unittest
from pathlib import Path

from src.evaluate import (ROOT, RouterError, calculate_metrics, evaluate_one,
                          load_plan, make_payload, parse_label, run)
from src.prepare_data import prepare_phrasebank, prepare_recent, text_key
from src.experiment import stage_config


class FakeRouter:
    def __init__(self, text="positive", cost=.001):
        self.calls = 0
        self.text, self.cost = text, cost

    def complete(self, payload):
        self.calls += 1
        return {"model": payload["model"], "provider": "mock-provider",
                "choices": [{"message": {"content": self.text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "cost": self.cost}}


class CleaningTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / "data/raw/financial_phrasebank/Sentences_50Agree.txt").exists(), "Optional raw PhraseBank source is not downloaded")
    def test_conflicts_excluded_and_splits_reproducible(self):
        datasets, excluded = prepare_phrasebank(ROOT / "data/raw/financial_phrasebank", 42)
        broad = datasets["phrasebank_50"]
        self.assertEqual(len(broad), 4836)
        self.assertEqual(len(excluded), 10)
        self.assertEqual(sum(r["reason"] == "conflicting_labels" for r in excluded), 4)
        self.assertEqual(len({text_key(r["text"]) for r in broad}), len(broad))
        self.assertEqual(set(datasets), {"phrasebank_50"})
        again, _ = prepare_phrasebank(ROOT / "data/raw/financial_phrasebank", 42)
        self.assertEqual(datasets, again)

    def test_recent_all_76_and_real_urls_and_label_provenance(self):
        rows, excluded = prepare_recent(ROOT / "AF Out-of-Sample Dataset.xlsx")
        self.assertEqual(len(rows), 76)
        self.assertEqual(excluded, [])
        self.assertTrue(all(r["source_url"].startswith("https://") for r in rows))
        self.assertTrue(all(r["split"] == "test" for r in rows))
        self.assertTrue(all(r["label_status"] in ("provisional_single_annotator", "provisional_pending_adjudication", "final_reviewed") for r in rows))
        self.assertEqual({r["id"] for r in rows if r["quality_flags"]}, {"N010", "N025", "N065"})


class EvaluationTests(unittest.TestCase):
    def test_frontier_prompt_set_has_shared_definitions_and_no_test_data(self):
        plan = load_plan(stage_config("prompts"), limit=2)
        self.assertEqual(len(plan["prompts"]), 8)
        self.assertEqual(set(plan["datasets"]), {"phrasebank"})
        self.assertTrue(all(r["split"] == "validation" for r in plan["datasets"]["phrasebank"]))
        common = plan["prompts"][0]["system"]
        self.assertTrue(all(p["system"].startswith(common) for p in plan["prompts"]))
        self.assertTrue(all(p["user"].count("{text}") == 1 for p in plan["prompts"]))
        payload = make_payload(plan["config"], plan["models"][0], plan["prompts"][0], "Example news")
        self.assertNotIn("temperature", payload)
        self.assertEqual(payload["reasoning"]["effort"], "max")
        self.assertEqual(payload["max_tokens"], 2048)

    def test_strict_label_parsing(self):
        self.assertEqual(parse_label(" Positive \n"), "positive")
        self.assertEqual(parse_label('{"label":"neutral"}'), "neutral")
        for bad in ("not positive", "positive or negative", "negative because losses rose", "", "[]", None):
            self.assertIsNone(parse_label(bad))

    def test_errors_count_as_wrong_and_missing_cost_is_unknown(self):
        rows = [dict(gold_label="positive", prediction="positive", status="ok", cost_usd=0,
                     latency_seconds=1, prompt_tokens=10, completion_tokens=1),
                dict(gold_label="negative", prediction=None, status="api_error", cost_usd=None,
                     latency_seconds=2, prompt_tokens=None, completion_tokens=None)]
        metrics = calculate_metrics(rows)
        self.assertEqual(metrics["accuracy"], .5)
        self.assertAlmostEqual(metrics["macro_f1"], 1 / 3)
        self.assertIsNone(metrics["total_cost_usd"])
        self.assertEqual(metrics["unknown_cost_requests"], 1)
        self.assertEqual(metrics["confusion_matrix"]["negative"]["invalid_or_error"], 1)

    def test_payload_never_contains_gold_or_reference_metadata(self):
        plan = load_plan(ROOT / "configs/experiment.json", model_names=["gemma-4b"], limit=1)
        row = next(iter(plan["datasets"].values()))[0]
        payload = make_payload(plan["config"], plan["models"][0], plan["prompts"][0], row["text"])
        self.assertEqual(set(payload), {"model", "stream", "provider", "messages", "temperature", "max_tokens"})
        self.assertEqual(payload["messages"][1]["content"], "News:\n" + row["text"])

    def test_resume_does_not_repeat_requests_and_rejects_changed_plan(self):
        plan = load_plan(ROOT / "configs/experiment.json", dataset_names=["recent_news"], model_names=["gemma-4b"], prompt_names=["zero_shot"], limit=2)
        plan["config"]["request_delay_seconds"] = 0
        client = FakeRouter()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows = run(plan, output, client)
            self.assertEqual(client.calls, 2)
            run(plan, output, client)
            self.assertEqual(client.calls, 2)
            self.assertEqual(len(rows), 2)
            self.assertTrue((output / "summary.csv").exists())
            plan["fingerprint"] = "changed"
            with self.assertRaises(ValueError):
                run(plan, output, client)

    def test_paid_invalid_output_retains_usage_and_truncation_is_invalid(self):
        row = {"id": "x", "label": "positive"}
        payload = {"model": "test/model"}
        record, _ = evaluate_one(FakeRouter("positive because profits rose"), payload, row, "test", "test", "minimal", "key")
        self.assertEqual(record["status"], "invalid_output")
        self.assertEqual(record["cost_usd"], .001)
        class Truncated(FakeRouter):
            def complete(self, payload):
                result = super().complete(payload)
                result["choices"][0]["finish_reason"] = "length"
                return result
        record, _ = evaluate_one(Truncated(), payload, row, "test", "test", "minimal", "key")
        self.assertIsNone(record["prediction"])

    def test_fatal_api_failure_is_saved_without_retry(self):
        plan = load_plan(ROOT / "configs/experiment.json", model_names=["gemma-4b"], prompt_names=["zero_shot"], limit=2)
        class Broken:
            calls = 0
            def complete(self, payload):
                self.calls += 1
                raise RouterError("HTTP 402", fatal=True)
        client = Broken()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RouterError):
                run(plan, Path(directory), client)
            self.assertEqual(client.calls, 1)
            metrics = json.loads((Path(directory) / "metrics.json").read_text())[0]
            self.assertEqual(metrics["api_errors"], 1)
            self.assertIsNone(metrics["total_cost_usd"])
            self.assertFalse(metrics["complete"])
            self.assertEqual(metrics["planned_n"], 2)

    def test_malformed_response_still_records_billable_usage(self):
        class Malformed(FakeRouter):
            def complete(self, payload):
                return {"choices": "unexpected", "usage": {"cost": .002}}
        record, _ = evaluate_one(Malformed(), {"model":"test/model"}, {"id":"x", "label":"neutral"},
                                 "test", "test", "minimal", "key")
        self.assertEqual(record["status"], "invalid_output")
        self.assertEqual(record["cost_usd"], .002)


if __name__ == "__main__":
    unittest.main()
