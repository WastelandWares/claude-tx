#!/usr/bin/env python3
"""Tests for claude-tx core transaction system."""

import json
import os
import shutil
import sys
import tempfile
import unittest

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Override TX dirs to temp location for testing
import claude_tx.transaction as tx_mod
TEMP_DIR = tempfile.mkdtemp(prefix="claude-tx-test-")
tx_mod.TX_DIR = TEMP_DIR
tx_mod.TX_ACTIVE_DIR = os.path.join(TEMP_DIR, "active")
tx_mod.TX_LOG_DIR = os.path.join(TEMP_DIR, "log")
tx_mod.TX_SUMMARY_DIR = os.path.join(TEMP_DIR, "summaries")

from claude_tx import TX, TransactionState, LOE, OpacityLevel
from claude_tx.models import ToolCall, Batch, BudgetStatus


class TestModels(unittest.TestCase):

    def test_loe_defaults(self):
        self.assertEqual(LOE.TRIVIAL.default_model, "local")
        self.assertEqual(LOE.SMALL.default_model, "haiku")
        self.assertEqual(LOE.MEDIUM.default_model, "sonnet")
        self.assertEqual(LOE.LARGE.default_model, "opus")
        self.assertEqual(LOE.TRIVIAL.default_budget, 10_000)
        self.assertEqual(LOE.MEDIUM.default_budget, 200_000)

    def test_opacity_levels(self):
        self.assertEqual(OpacityLevel.TRANSPARENT, 0)
        self.assertEqual(OpacityLevel.OPAQUE, 4)
        self.assertTrue(OpacityLevel.DELEGATED > OpacityLevel.DETERMINISTIC)

    def test_budget_status(self):
        b = BudgetStatus(allocated=1000, used=500, model="sonnet")
        self.assertEqual(b.remaining, 500)
        self.assertAlmostEqual(b.utilization, 0.5)
        self.assertFalse(b.exceeded)

        b.used = 1000
        self.assertTrue(b.exceeded)
        self.assertEqual(b.remaining, 0)

    def test_batch_flattening(self):
        inner = Batch(intent="inner", items=[
            ToolCall(tool="Read", justification="read file"),
            ToolCall(tool="Grep", justification="search"),
        ])
        outer = Batch(intent="outer", items=[
            inner,
            ToolCall(tool="Write", justification="write file"),
        ])
        calls = outer.tool_calls
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0].tool, "Read")
        self.assertEqual(calls[2].tool, "Write")


class TestTransactionLifecycle(unittest.TestCase):

    def test_basic_begin_done(self):
        tx = TX.begin("Test goal", justification="unit test", loe="small", agent="test")
        self.assertEqual(tx.state, TransactionState.ACTIVE)
        self.assertIn("tx_", tx.id)

        tx.tool("Read", "check something", file_path="test.py")
        tx.done("completed successfully")

        self.assertEqual(tx.state, TransactionState.COMPLETED)
        self.assertEqual(tx.record.outcome, "completed successfully")
        self.assertEqual(tx.record.total_tool_calls, 1)
        self.assertTrue(tx.record.duration_ms >= 0)

    def test_context_manager_success(self):
        with TX.begin("CM test", loe="trivial", agent="test") as tx:
            tx.tool("Read", "read file")
            tx.done("ok")

        self.assertEqual(tx.state, TransactionState.COMPLETED)

    def test_context_manager_exception(self):
        try:
            with TX.begin("CM fail test", loe="trivial", agent="test") as tx:
                raise ValueError("test error")
        except ValueError:
            pass

        self.assertEqual(tx.state, TransactionState.FAILED)
        self.assertIn("ValueError", tx.record.outcome)

    def test_fail(self):
        tx = TX.begin("Fail test", loe="trivial", agent="test")
        tx.fail("something went wrong")
        self.assertEqual(tx.state, TransactionState.FAILED)

    def test_loe_model_selection(self):
        tx = TX.begin("Model test", loe="large", agent="test")
        self.assertEqual(tx.record.model, "opus")
        self.assertEqual(tx.record.budget.allocated, 500_000)
        tx.done("ok")

    def test_model_override(self):
        tx = TX.begin("Override test", loe="small", model="opus", token_budget=999, agent="test")
        self.assertEqual(tx.record.model, "opus")
        self.assertEqual(tx.record.budget.allocated, 999)
        tx.done("ok")


class TestNestedTransactions(unittest.TestCase):

    def test_child_transaction(self):
        with TX.begin("Parent", loe="medium", agent="test") as parent:
            with parent.child("Child 1", loe="small") as child:
                child.tool("Read", "read something")
                child.done("child done")

            self.assertEqual(len(parent.record.children), 1)
            parent.done("parent done")

        self.assertEqual(parent.state, TransactionState.COMPLETED)

    def test_multiple_children(self):
        with TX.begin("Parent", loe="large", agent="test") as parent:
            with parent.child("Child A", loe="small") as a:
                a.tool("Read", "read A")
                a.done("A done")

            with parent.child("Child B", loe="small") as b:
                b.tool("Write", "write B", file_path="b.py")
                b.done("B done")

            self.assertEqual(len(parent.record.children), 2)
            parent.done("all done")

    def test_budget_rollup(self):
        with TX.begin("Budget parent", loe="medium", agent="test") as parent:
            with parent.child("Budget child", loe="small") as child:
                child.consume_tokens(tokens_in=100, tokens_out=50)
                child.done("done")

            # Child budget should roll up to parent
            self.assertGreaterEqual(parent.record.budget.used, 150)
            parent.done("done")


class TestBatching(unittest.TestCase):

    def test_batch_grouping(self):
        with TX.begin("Batch test", loe="small", agent="test") as tx:
            with tx.batch("Investigate issue"):
                tx.tool("Read", "read log", file_path="server.log")
                tx.tool("Grep", "find errors", pattern="ERROR")

            self.assertEqual(len(tx.record.batches), 1)
            self.assertEqual(tx.record.batches[0].intent, "Investigate issue")
            self.assertEqual(len(tx.record.batches[0].items), 2)
            tx.done("found it")

    def test_nested_batches(self):
        with TX.begin("Nested batch test", loe="small", agent="test") as tx:
            with tx.batch("Diagnose #42"):
                with tx.batch("Check logs"):
                    tx.tool("Read", "read log")
                tx.tool("Read", "check config")

            # Outer batch has 2 items: inner batch + read
            outer = tx.record.batches[0]
            self.assertEqual(outer.intent, "Diagnose #42")
            self.assertEqual(len(outer.items), 2)
            tx.done("diagnosed")


class TestBudget(unittest.TestCase):

    def test_budget_tracking(self):
        tx = TX.begin("Budget test", loe="trivial", agent="test", token_budget=100)
        self.assertTrue(tx.consume_tokens(tokens_in=50))
        self.assertEqual(tx.budget_remaining, 50)
        self.assertFalse(tx.budget_exceeded)

        self.assertFalse(tx.consume_tokens(tokens_in=60))
        self.assertTrue(tx.budget_exceeded)
        self.assertEqual(tx.state, TransactionState.PAUSED)
        tx.fail("budget exceeded")


class TestPersistence(unittest.TestCase):

    def test_active_listing(self):
        tx = TX.begin("Persist test", loe="trivial", agent="test")
        active = TX.get_active()
        ids = [a["id"] for a in active]
        self.assertIn(tx.id, ids)
        tx.done("ok")

    def test_archived_after_done(self):
        tx = TX.begin("Archive test", loe="trivial", agent="test")
        tx_id = tx.id
        tx.done("ok")

        # Should be in log, not active
        active_ids = [a["id"] for a in TX.get_active()]
        self.assertNotIn(tx_id, active_ids)

        recent = TX.get_recent(10)
        recent_ids = [r["id"] for r in recent]
        self.assertIn(tx_id, recent_ids)

    def test_summary_written(self):
        tx = TX.begin("Summary test", loe="small", agent="test")
        tx.tool("Read", "test read", file_path="test.py")
        tx.done("summary test done")

        summary_path = os.path.join(tx_mod.TX_SUMMARY_DIR, f"{tx.id}.md")
        self.assertTrue(os.path.exists(summary_path))

        with open(summary_path) as f:
            content = f.read()
        self.assertIn("Summary test", content)
        self.assertIn("summary test done", content)
        self.assertIn("---", content)  # frontmatter

    def test_load_by_id(self):
        tx = TX.begin("Load test", loe="trivial", agent="test")
        tx_id = tx.id
        tx.done("ok")

        loaded = TX.load(tx_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["id"], tx_id)
        self.assertEqual(loaded["goal"], "Load test")


class TestContextItems(unittest.TestCase):

    def test_context_attached(self):
        tx = TX.begin(
            "Context test", loe="small", agent="test",
            context=[
                {"kind": "file", "ref": "src/auth.py", "summary": "Auth middleware"},
                {"kind": "issue", "ref": "#42", "summary": "Login bug"},
            ]
        )
        self.assertEqual(len(tx.record.context), 2)
        self.assertEqual(tx.record.context[0].kind, "file")
        self.assertEqual(tx.record.context[1].ref, "#42")
        tx.done("ok")


def tearDownModule():
    """Clean up temp dir."""
    shutil.rmtree(TEMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
