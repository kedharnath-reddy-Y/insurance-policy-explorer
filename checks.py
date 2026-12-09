import json
import unittest

from langchain_core.messages import HumanMessage, ToolMessage

from agent import demo_graph
from tools import compare_mri_cost, search_policies


class PolicyChecks(unittest.TestCase):
    def setUp(self):
        self.inputs = {
            "allowed_amount": 1200,
            "cedar_deductible_left": 500,
            "harbor_deductible_left": 200,
            "cedar_max_left": 3000,
            "harbor_max_left": 4000,
            "authorized": True,
            "in_network": True,
        }

    def test_retrieval_respects_plan_and_missing_terms(self):
        results = json.loads(search_policies.invoke({"query": "specialist copay", "plan": "harbor"}))["sources"]
        self.assertEqual(results[0]["source"], "Harbor HMO / Office visits")
        self.assertTrue(all(row["source"].startswith("Harbor HMO") for row in results))
        missing = json.loads(search_policies.invoke({"query": "helicopter bicycle"}))
        self.assertEqual(missing["sources"], [])

    def test_calculator_estimates_and_limit(self):
        result = json.loads(compare_mri_cost.invoke(self.inputs))
        self.assertEqual([row["estimated_cost"] for row in result["estimates"]], [640, 500])
        self.inputs["cedar_max_left"] = 50
        result = json.loads(compare_mri_cost.invoke(self.inputs))
        self.assertEqual(result["estimates"][0]["estimated_cost"], 50)

    def test_calculator_asks_or_stops(self):
        self.assertIn("provide allowed amount", json.loads(compare_mri_cost.invoke({}))["message"])
        self.inputs["in_network"] = False
        self.assertIn("in-network MRI", json.loads(compare_mri_cost.invoke(self.inputs))["message"])
        self.inputs["in_network"] = True
        self.inputs["authorized"] = False
        self.assertIn("prior authorization", json.loads(compare_mri_cost.invoke(self.inputs))["message"])

    def test_graph_calls_both_tools_and_returns_estimates(self):
        graph = demo_graph("mri", inputs=self.inputs)
        result = graph.invoke({"messages": [HumanMessage(content="Compare a sample MRI.")]})
        messages = result["messages"]
        names = [m.name for m in messages if isinstance(m, ToolMessage)]
        self.assertEqual(names, ["search_policies", "compare_mri_cost"])
        self.assertIn("$640.00", messages[-1].content)
        self.assertIn("$500.00", messages[-1].content)


if __name__ == "__main__":
    unittest.main()
