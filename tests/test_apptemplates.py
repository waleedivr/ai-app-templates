"""Offline test suite: no network, no API key, no flakiness.

    python -m unittest discover -s tests -v
"""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from apptemplates import (  # noqa: E402
    Chatbot,
    LLM,
    Message,
    MockChat,
    VectorIndex,
    answer,
    chunk_text,
    classify,
    classify_rules,
    embed,
    extract,
    get_llm,
)
from apptemplates.cli import main  # noqa: E402


class FakeLLM(LLM):
    """A provider that returns a fixed reply, so LLM paths are testable."""

    name = "fake"
    is_mock = False

    def __init__(self, reply):
        self.reply_text = reply
        self.calls = []

    def complete(self, messages, *, temperature=0.2, max_tokens=800):
        self.calls.append(list(messages))
        return self.reply_text


class ProviderTests(unittest.TestCase):
    def test_defaults_to_mock_without_keys(self):
        saved = {k: os.environ.pop(k, None) for k in ("AI_PROVIDER", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")}
        try:
            llm = get_llm()
            self.assertIsInstance(llm, MockChat)
            self.assertTrue(llm.is_mock)
        finally:
            for key, value in saved.items():
                if value is not None:
                    os.environ[key] = value

    def test_explicit_provider_wins(self):
        self.assertEqual(get_llm("mock").name, "mock")

    def test_unknown_provider_raises(self):
        from apptemplates import LLMError

        with self.assertRaises(LLMError):
            get_llm("nope")


class ChunkingTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(chunk_text("Just one line."), ["Just one line."])

    def test_long_text_is_split_and_bounded(self):
        text = "\n\n".join(f"Paragraph {i} talks about topic {i}." for i in range(60))
        chunks = chunk_text(text, max_chars=200)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 200 + 200)  # overlap tail is added back

    def test_embedding_is_normalised_and_stable(self):
        first = embed("refund policy for damaged items")
        second = embed("refund policy for damaged items")
        self.assertEqual(first, second)
        self.assertAlmostEqual(sum(v * v for v in first), 1.0, places=6)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.index = VectorIndex.from_documents(
            [
                ("shipping.md", "Orders inside Cairo arrive in 2 to 4 business days."),
                ("refunds.md", "Card refunds are issued within 5 to 7 business days."),
            ]
        )

    def test_search_ranks_the_matching_document_first(self):
        hits = self.index.search("how long does delivery take in Cairo", k=2)
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.source, "shipping.md")

    def test_extractive_answer_cites_a_source(self):
        result = answer("how long does delivery take in Cairo", self.index, MockChat())
        self.assertIn("[1]", result["answer"])
        self.assertEqual(result["sources"][0]["source"], "shipping.md")
        self.assertEqual(result["mode"], "extractive")

    def test_empty_index_says_so(self):
        result = answer("anything", VectorIndex(), MockChat())
        self.assertEqual(result["sources"], [])
        self.assertIn("do not cover", result["answer"])

    def test_real_provider_receives_context(self):
        fake = FakeLLM("It takes 2 to 4 business days [1].")
        result = answer("delivery time in Cairo", self.index, fake)
        self.assertEqual(result["answer"], "It takes 2 to 4 business days [1].")
        prompt = fake.calls[0][1].content
        self.assertIn("Context passages", prompt)
        self.assertIn("shipping.md", prompt)


class ClassificationTests(unittest.TestCase):
    def test_billing_message(self):
        result = classify_rules("I was charged twice, please refund my payment")
        self.assertEqual(result.label, "billing")
        self.assertEqual(result.method, "rules")

    def test_shipping_message(self):
        result = classify_rules("the courier tracking has not moved, where is my delivery")
        self.assertEqual(result.label, "shipping")

    def test_unmatched_message_uses_fallback(self):
        result = classify_rules("hello, I have a question")
        self.assertEqual(result.label, "general")
        self.assertEqual(result.confidence, 0.0)

    def test_llm_answer_is_used_when_valid(self):
        fake = FakeLLM('{"label": "cancellation", "confidence": 0.9, "reason": "asks to cancel"}')
        result = classify("stop my plan", ("billing", "shipping", "cancellation"), fake)
        self.assertEqual(result.label, "cancellation")
        self.assertEqual(result.method, "llm")

    def test_bad_llm_json_falls_back_to_rules(self):
        fake = FakeLLM("I think this is about money.")
        result = classify("I was charged twice", ("billing", "general"), fake)
        self.assertEqual(result.method, "rules")
        self.assertEqual(result.label, "billing")


class ExtractionTests(unittest.TestCase):
    TEXT = (
        "Order ORD-5521 shipped 2026-12-24 for 1,450 EGP. "
        "Invoice INV-2291. Contact sara@example.com or +20 100 001 9101."
    )

    def test_known_fields_are_extracted(self):
        result = extract(self.TEXT, ["order_id", "invoice_id", "date", "amount", "email", "phone"])
        self.assertEqual(result["order_id"], "ORD-5521")
        self.assertEqual(result["invoice_id"], "INV-2291")
        self.assertEqual(result["date"], "2026-12-24")
        self.assertEqual(result["email"], "sara@example.com")
        self.assertIn("9101", result["phone"])
        self.assertEqual(result["_method"], "rules")

    def test_unknown_field_is_null_not_invented(self):
        result = extract(self.TEXT, ["tracking_number"])
        self.assertIsNone(result["tracking_number"])

    def test_llm_fills_fields_rules_missed(self):
        fake = FakeLLM('{"tracking_number": "ARX-9931"}')
        result = extract(self.TEXT, ["order_id", "tracking_number"], fake)
        self.assertEqual(result["tracking_number"], "ARX-9931")
        self.assertEqual(result["_method"], "rules+llm")


class ChatbotTests(unittest.TestCase):
    def test_reply_and_history(self):
        bot = Chatbot(llm=MockChat())
        reply = bot.reply("hello")
        self.assertTrue(reply)
        self.assertEqual(len(bot.history), 2)
        self.assertEqual(bot.history[0].role, "user")

    def test_history_is_bounded(self):
        bot = Chatbot(llm=MockChat(), history_limit=4)
        for i in range(10):
            bot.reply(f"message {i}")
        self.assertEqual(len(bot.history), 4)

    def test_reset_clears_history(self):
        bot = Chatbot(llm=MockChat())
        bot.reply("hello")
        bot.reset()
        self.assertEqual(bot.history, [])


class CliTests(unittest.TestCase):
    def test_demo_runs_offline(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["--provider", "mock", "demo"])
        output = buffer.getvalue()
        self.assertEqual(code, 0)
        for heading in ("1) chatbot", "2) RAG", "3) classification", "4) extraction"):
            self.assertIn(heading, output)

    def test_extract_command_prints_json(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["--provider", "mock", "extract", "--text", "invoice INV-777 for 200 EGP", "--fields", "invoice_id,amount"])
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload["invoice_id"], "INV-777")

    def test_rag_command_over_a_temp_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "faq.md").write_text("Delivery to Cairo takes 2 to 4 business days.", encoding="utf-8")
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = main(["--provider", "mock", "rag", "--docs", folder, "--question", "how long is delivery to Cairo?"])
            self.assertEqual(code, 0)
            self.assertIn("2 to 4 business days", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
