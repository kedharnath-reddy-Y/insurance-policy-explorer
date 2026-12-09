import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from agent import ai_answer, source_answer
from policies import PolicyIndex, read_pdf

SAMPLE = Path(__file__).parent / "data" / "example-policy.pdf"


class PolicyChecks(unittest.TestCase):
    def setUp(self):
        pages, self.count, self.scans, _ = read_pdf(SAMPLE.read_bytes())
        self.index = PolicyIndex(pages)

    def test_text_pdf_and_claim_citation(self):
        self.assertEqual(self.count, 2)
        self.assertEqual(self.scans, [])
        self.assertEqual(self.index.policy_type, "Travel insurance")
        answer, sources = source_answer(self.index, "What is the deadline to notify the claims team?")
        self.assertIn("30 calendar days", answer)
        self.assertEqual(sources[0]["page"], 2)
        self.assertIn("[p. 2]", answer)

    def test_overview_and_missing_answer(self):
        brief, evidence = source_answer(self.index, "Summarize the policy", overview=True)
        self.assertIn("Exclusions and waiting periods", brief)
        self.assertIn("Making a claim", brief)
        self.assertTrue(evidence)
        answer, evidence = source_answer(self.index, "bonsai horticulture")
        self.assertIn("didn’t find", answer)
        self.assertEqual(evidence, [])

    def test_plain_language_overview_and_specific_follow_up(self):
        for question in ("explain", "explain abou the policy?", "Explain this policy in simple terms"):
            with self.subTest(question=question):
                answer, sources = source_answer(self.index, question)
                self.assertIn("Policy overview · Travel insurance", answer)
                self.assertIn("Exclusions and waiting periods", answer)
                self.assertEqual({source["page"] for source in sources}, {1, 2})

        question = "When does baggage delay coverage start?"
        answer, sources = source_answer(self.index, "explain more", history=[{"question": question}])
        self.assertIn("Baggage delay coverage begins after 12 hours", answer)
        self.assertEqual(sources[0]["page"], 1)
        self.assertNotIn("Policy overview", answer)

        answer, _ = source_answer(self.index, "What is not covered by the policy?")
        self.assertIn("Exclusions and waiting periods", answer)
        self.assertIn("A change of mind is not covered", answer)

    def test_another_policy_type_and_invalid_pdf(self):
        index = PolicyIndex({1: "Motor insurance for the insured vehicle. Windscreen repair is limited to 500."})
        self.assertEqual(index.policy_type, "Motor insurance")
        self.assertIn("500", index.search("windscreen")[0]["text"])
        with self.assertRaises(ValueError):
            read_pdf(b"not a PDF")

    def test_model_tools_and_citations(self):
        calls = [
            AIMessage(content="", tool_calls=[{"name": "search_policy", "args": {"query": "claims notice"},
                                               "id": "search"}]),
            AIMessage(content="", tool_calls=[{"name": "read_policy_page", "args": {"page": 2},
                                               "id": "read"}]),
            AIMessage(content="Notify the claims team within 30 calendar days. [p. 2]"),
        ]
        with patch("langchain_openai.ChatOpenAI") as provider:
            model = provider.return_value.bind_tools.return_value
            model.invoke.side_effect = calls
            answer, sources = ai_answer(self.index, "Claims deadline?", [], "test", "test")
            self.assertIn("[p. 2]", answer)
            self.assertTrue(all(source["page"] == 2 for source in sources))
            self.assertEqual(model.invoke.call_args.args[0][-1].tool_call_id, "read")
            model.invoke.side_effect = calls[:1] + [AIMessage(content="Wrong page [p. 999]")]
            self.assertEqual(ai_answer(self.index, "Claims deadline?", [], "test", "test"), (None, []))


if __name__ == "__main__":
    unittest.main()
