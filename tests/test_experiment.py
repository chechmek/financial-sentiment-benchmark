import json
import tempfile
import unittest
from pathlib import Path

from src.evaluate import ROOT, RouterError, load_plan, make_payload, evaluate_one
from src.experiment import SpendGuard, select_prompt


class BudgetTests(unittest.TestCase):
    def test_predispatch_budget_stop_is_not_a_classification(self):
        class Client:
            def complete(self,payload):
                raise RouterError("Budget exhausted",fatal=True,request_sent=False)
        with self.assertRaises(RouterError):
            evaluate_one(Client(),{"model":"test/model"},{"id":"x","label":"neutral"},"test","test","test","key")

    def test_budget_reserves_before_sending_and_counts_reported_cost(self):
        class Client:
            calls = 0
            def complete(self, payload):
                self.calls += 1
                return {"usage": {"cost": .02}}
        client = Client()
        guard = SpendGuard(client, {"test/model": {"prompt": "0", "completion": ".001"}}, .04)
        payload = {"model":"test/model", "max_tokens":32, "messages":[{"content":"news"}]}
        guard.complete(payload)
        with self.assertRaises(RouterError): guard.complete(payload)
        self.assertEqual(client.calls, 1)
        self.assertEqual(guard.spent, .02)

    def test_unknown_cost_blocks_next_billable_call(self):
        class Client:
            calls = 0
            def complete(self,payload):
                self.calls += 1
                return {}
        client=Client()
        guard=SpendGuard(client,{"test/model":{"prompt":"0","completion":".001"}},1)
        payload={"model":"test/model","max_tokens":32,"messages":[{"content":"news"}]}
        guard.complete(payload)
        with self.assertRaises(RouterError):guard.complete(payload)
        self.assertEqual(client.calls,1)

    def test_frontier_removes_temperature_and_preserves_provider(self):
        plan=load_plan(ROOT/"configs/model_comparison.json", model_names=["fable-5.2"],limit=76)
        payload=make_payload(plan["config"],plan["models"][0],plan["prompts"][0],"news")
        self.assertNotIn("temperature",payload)
        self.assertEqual(payload["provider"]["only"],["anthropic"])
        self.assertEqual(len(plan["datasets"]["recent_news"]),76)

    def test_selection_requires_complete_candidate_set_and_freezes(self):
        specs=json.loads((ROOT/"configs/frontier_prompts.json").read_text())["prompts"]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with self.assertRaises(ValueError):select_prompt(root)
            for spec in specs:
                folder=root/"prompt_selection"/spec["name"]
                folder.mkdir(parents=True)
                row=dict(prompt=spec["name"],macro_f1=.9 if spec["name"]=="financial_rules" else .8,
                         cost_per_1000_usd=1,n=25,complete=True,api_errors=0)
                (folder/"metrics.json").write_text(json.dumps([row]))
            selected=select_prompt(root)
            self.assertEqual(selected["prompt"],"financial_rules")
            self.assertEqual(select_prompt(root),selected)
            path=root/"prompt_selection/role/metrics.json"
            rows=json.loads(path.read_text());rows[0]["macro_f1"]=1
            path.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):select_prompt(root)


if __name__=="__main__":unittest.main()
