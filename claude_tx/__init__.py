"""claude-tx — Nested transactional work sessions for Claude Code agents.

Transactions wrap agent work in auditable, rollback-capable units with:
- Nested sub-transactions (plan step = sub-tx)
- Git worktree state tracking for rollback
- Token budgets with model escalation
- Progressive disclosure summaries (llms.txt-style)
- Structured tool call justification

Usage:
    from claude_tx import TX

    with TX.begin("Implement auth middleware", justification="Sprint story #42",
                  loe="medium", repo="tquick/my-app") as tx:

        with tx.child("Scaffold route handlers", loe="small") as sub:
            sub.tool("Read", "Check existing routes", file_path="src/routes.py")
            sub.tool("Write", "Create auth route", file_path="src/auth.py", ...)
            sub.done("Auth route scaffolded")

        with tx.child("Add tests", loe="small") as sub:
            sub.tool("Write", "Create test file", file_path="tests/test_auth.py", ...)
            sub.done("Tests passing")

        tx.done("Auth middleware complete with tests")
"""

__version__ = "0.1.0"

from claude_tx.transaction import Transaction as TX
from claude_tx.models import TransactionState, LOE, OpacityLevel

__all__ = ["TX", "TransactionState", "LOE", "OpacityLevel"]
