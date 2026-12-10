import json
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from agent import UnverifiedReview, ai_answer, format_answer, normalize_citations
from policies import PolicyIndex, read_pdf
from tools import policy_tools, review_evidence

SAMPLE = Path(__file__).parent / "data" / "example-policy.pdf"


class PolicyChecks(unittest.TestCase):
    def setUp(self):
        pages, self.count, self.scans, _ = read_pdf(SAMPLE.read_bytes())
        self.index = PolicyIndex(pages)

    def test_pdf_and_review_evidence(self):
        self.assertEqual(self.count, 2)
        self.assertEqual(self.scans, [])
        self.assertEqual(self.index.policy_type, "Travel insurance")
        evidence = review_evidence(self.index)
        self.assertEqual({row["page"] for row in evidence}, {1, 2})
        self.assertIn("30 calendar days", evidence[1]["text"])

    def test_another_policy_type_and_invalid_pdf(self):
        index = PolicyIndex({1: "Motor insurance for the insured vehicle. Windscreen repair is limited to 500."})
        self.assertEqual(index.policy_type, "Motor insurance")
        self.assertIn("500", index.search("windscreen")[0]["text"])
        with self.assertRaises(ValueError):
            read_pdf(b"not a PDF")

    def test_independent_claim_and_exclusion_searches(self):
        _, search, _ = policy_tools(self.index)
        result = json.loads(search.invoke({"query": "claims notification deadline"}))
        self.assertEqual(result["sources"][0]["page"], 2)
        result = json.loads(search.invoke({"query": "baggage delay benefits"}))
        self.assertEqual(result["sources"][0]["page"], 1)

    def test_answer_format_and_page_ranges(self):
        table = (
            "| Topic | What it says | Why it matters |\n|---|---|---|\n"
            "| Exclusions | Waiver required [p. 2] | Check the schedule |"
        )
        answer = format_answer(table)
        self.assertIn("**Exclusions**", answer)
        self.assertIn("**What it says:** Waiver required [p. 2]", answer)
        self.assertIn("**Why it matters:** Check the schedule", answer)
        self.assertNotIn("|", answer)
        self.assertEqual(normalize_citations("[pp. 28–29]"), "[p. 28] [p. 29]")
        self.assertEqual(normalize_citations("Delayed baggage【p. 1】."), "Delayed baggage[p. 1].")
        with self.assertRaises(UnverifiedReview):
            normalize_citations("Valid [p. 12] but reversed [p. 32-21]")

    def test_model_reviews_evidence_and_rejects_wrong_page(self):
        review = AIMessage(content="", tool_calls=[{"name": "review_policy", "args": {}, "id": "review"}])
        read = AIMessage(content="", tool_calls=[
            {"name": "read_policy_page", "args": {"page": 2}, "id": "read"}
        ])
        answer = AIMessage(content="Eligibility depends on the waiver. [p. 2]")
        steps = []
        with patch("agent.ChatOpenAI") as provider:
            model = provider.return_value.bind_tools.return_value
            model.invoke.side_effect = [review, read, answer]
            reply, sources = ai_answer(self.index, "What could block a claim?", [], "gsk_test", "test", steps.append)
            self.assertEqual(provider.call_args.kwargs["base_url"], "https://api.groq.com/openai/v1")
            self.assertEqual(steps, ["review_policy", "read_policy_page"])
            self.assertEqual(reply, answer.content)
            self.assertTrue(all(source["page"] == 2 for source in sources))
            self.assertEqual(model.invoke.call_args_list[0].kwargs["tool_choice"], "required")
            self.assertEqual(model.invoke.call_args.args[0][-1].tool_call_id, "read")
            model.invoke.side_effect = [review, AIMessage(content="Missing citations"), answer]
            reply, sources = ai_answer(self.index, "Claims deadline?", [], "test", "test")
            self.assertEqual(reply, answer.content)
            invalid = AIMessage(content="Wrong page [p. 999]")
            model.invoke.side_effect = [review, invalid, invalid]
            with self.assertRaises(UnverifiedReview):
                ai_answer(self.index, "Claims deadline?", [], "test", "test")


if __name__ == "__main__":
    unittest.main()
