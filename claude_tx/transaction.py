"""Transaction manager — the primary API for claude-tx.

Provides context-manager based transaction lifecycle:

    with TX.begin("goal", justification="why", loe="medium") as tx:
        tx.tool("Read", "check existing code", file_path="src/app.py")
        with tx.child("sub-goal", loe="small") as sub:
            sub.tool("Write", "create file", file_path="src/new.py")
            sub.done("file created")
        tx.done("goal achieved")

Transactions are persisted to ~/.claude-tx/ as JSON files with
llms.txt-style summaries.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from claude_tx.models import (
    TransactionRecord,
    TransactionState,
    LOE,
    OpacityLevel,
    BudgetStatus,
    GitState,
    ContextItem,
    ToolCall,
    Batch,
    _now,
)


# Storage locations
TX_DIR = os.path.expanduser("~/.claude-tx")
TX_ACTIVE_DIR = os.path.join(TX_DIR, "active")
TX_LOG_DIR = os.path.join(TX_DIR, "log")
TX_SUMMARY_DIR = os.path.join(TX_DIR, "summaries")


def _ensure_dirs():
    for d in [TX_DIR, TX_ACTIVE_DIR, TX_LOG_DIR, TX_SUMMARY_DIR]:
        os.makedirs(d, exist_ok=True)


def _get_git_sha(path: str) -> Optional[str]:
    """Get current HEAD SHA for a repo path."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path, capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def _get_git_branch(path: str) -> Optional[str]:
    """Get current branch name."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=path, capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


class Transaction:
    """A transactional work session.

    Use as a context manager for automatic lifecycle management,
    or call begin/done/fail/rollback manually.
    """

    def __init__(self, record: TransactionRecord):
        self._record = record
        self._current_batch: Optional[Batch] = None
        self._children: list[Transaction] = []
        self._parent: Optional[Transaction] = None
        self._start_time = time.monotonic()
        _ensure_dirs()

    # --- Static constructors ---

    @staticmethod
    def begin(
        goal: str,
        justification: str = "",
        loe: str = "medium",
        agent: str = "",
        repo: Optional[str] = None,
        worktree: Optional[str] = None,
        context: Optional[list[dict]] = None,
        token_budget: Optional[int] = None,
        model: Optional[str] = None,
        parent_id: Optional[str] = None,
    ) -> Transaction:
        """Create and start a new transaction.

        Args:
            goal: What this transaction aims to achieve.
            justification: Why this work is being done.
            loe: Level of effort — trivial/small/medium/large/epic.
            agent: Agent name (or reads CLAUDE_AGENT_NAME env).
            repo: Repository path for git state tracking.
            worktree: Worktree path if using worktree isolation.
            context: List of context items (dicts with kind, ref, summary).
            token_budget: Override default budget for this LOE.
            model: Override default model for this LOE.
            parent_id: Parent transaction ID if this is a child.
        """
        agent = agent or os.environ.get("CLAUDE_AGENT_NAME", "")
        loe_enum = LOE(loe)

        effective_model = model or loe_enum.default_model
        effective_budget = token_budget or loe_enum.default_budget

        # Build context items
        ctx_items = []
        if context:
            for c in context:
                ctx_items.append(ContextItem(
                    kind=c.get("kind", "file"),
                    ref=c.get("ref", ""),
                    summary=c.get("summary", ""),
                    tokens=c.get("tokens", 0),
                ))

        # Capture git state if repo provided
        git_state = None
        if repo or worktree:
            git_path = worktree or repo
            git_state = GitState(
                repo_path=repo or "",
                worktree_path=worktree,
                branch=_get_git_branch(git_path) if git_path else None,
                start_sha=_get_git_sha(git_path) if git_path else None,
                is_worktree=worktree is not None,
            )

        record = TransactionRecord(
            id="",  # auto-generated in __post_init__
            parent_id=parent_id,
            goal=goal,
            justification=justification,
            loe=loe,
            agent=agent,
            model=effective_model,
            budget=BudgetStatus(
                allocated=effective_budget,
                model=effective_model,
            ),
            context=ctx_items,
            git=git_state,
            state=TransactionState.ACTIVE,
        )

        tx = Transaction(record)
        tx._save()
        return tx

    # --- Context manager ---

    def __enter__(self) -> Transaction:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self.fail(f"{exc_type.__name__}: {exc_val}")
        elif self._record.state == TransactionState.ACTIVE:
            # Still active on exit without done() — mark as partial
            self.fail("Transaction exited without explicit done() or fail()")
        return False  # don't suppress exceptions

    # --- Child transactions ---

    @contextmanager
    def child(
        self,
        goal: str,
        justification: str = "",
        loe: str = "small",
        context: Optional[list[dict]] = None,
        token_budget: Optional[int] = None,
        model: Optional[str] = None,
    ):
        """Create a nested child transaction.

        Usage:
            with tx.child("sub-goal", loe="small") as sub:
                sub.tool("Read", "check file", ...)
                sub.done("done")
        """
        child_tx = Transaction.begin(
            goal=goal,
            justification=justification or f"Sub-task of: {self._record.goal}",
            loe=loe,
            agent=self._record.agent,
            repo=self._record.git.repo_path if self._record.git else None,
            worktree=self._record.git.worktree_path if self._record.git else None,
            context=context,
            token_budget=token_budget,
            model=model,
            parent_id=self._record.id,
        )
        child_tx._parent = self
        self._children.append(child_tx)
        self._record.children.append(child_tx._record.id)
        self._save()

        try:
            yield child_tx
        except Exception as e:
            if child_tx._record.state == TransactionState.ACTIVE:
                child_tx.fail(str(e))
            raise
        finally:
            # Roll up child budget usage to parent
            self._record.budget.used += child_tx._record.budget.used
            self._save()

    # --- Tool call tracking ---

    def tool(
        self,
        tool_name: str,
        justification: str,
        opacity: int = 0,
        **params,
    ) -> ToolCall:
        """Record a tool invocation.

        Args:
            tool_name: The tool being called (Read, Write, Bash, etc.)
            justification: Why this specific tool call.
            opacity: Opacity level (0=transparent, 4=opaque).
            **params: Tool parameters.

        Returns:
            ToolCall record (update result_summary after execution).
        """
        call = ToolCall(
            tool=tool_name,
            justification=justification,
            params=params,
            opacity=OpacityLevel(opacity),
        )

        # Add to current batch or create implicit batch
        if self._current_batch is not None:
            self._current_batch.items.append(call)
        else:
            # Wrap in a single-call batch
            batch = Batch(
                intent=justification,
                items=[call],
            )
            self._record.batches.append(batch)

        self._record.total_tool_calls += 1
        self._save()
        return call

    @contextmanager
    def batch(self, intent: str, justification: str = ""):
        """Group tool calls into a named batch.

        Usage:
            with tx.batch("Investigate auth failure") as b:
                tx.tool("Read", "check logs", file_path="server.log")
                tx.tool("Grep", "find errors", pattern="ERROR")
        """
        batch = Batch(intent=intent, justification=justification)
        parent_batch = self._current_batch

        if parent_batch is not None:
            parent_batch.items.append(batch)
        else:
            self._record.batches.append(batch)

        self._current_batch = batch
        try:
            yield batch
        finally:
            self._current_batch = parent_batch
            self._save()

    # --- Budget tracking ---

    def consume_tokens(self, tokens_in: int = 0, tokens_out: int = 0) -> bool:
        """Record token consumption. Returns True if within budget."""
        self._record.budget.used += tokens_in + tokens_out

        if self._record.budget.exceeded:
            self._record.state = TransactionState.PAUSED
            self._save()
            return False

        self._save()
        return True

    @property
    def budget_exceeded(self) -> bool:
        return self._record.budget.exceeded

    @property
    def budget_remaining(self) -> int:
        return self._record.budget.remaining

    # --- Lifecycle ---

    def done(self, summary: str = ""):
        """Mark this transaction as successfully completed."""
        self._record.state = TransactionState.COMPLETED
        self._record.outcome = summary
        self._record.ended_at = _now()
        self._record.duration_ms = int(
            (time.monotonic() - self._start_time) * 1000
        )

        # Capture final git state
        if self._record.git:
            path = self._record.git.worktree_path or self._record.git.repo_path
            if path:
                self._record.git.end_sha = _get_git_sha(path)

        self._archive()

    def fail(self, reason: str = ""):
        """Mark this transaction as failed."""
        self._record.state = TransactionState.FAILED
        self._record.outcome = reason
        self._record.ended_at = _now()
        self._record.duration_ms = int(
            (time.monotonic() - self._start_time) * 1000
        )
        self._archive()

    def rollback(self) -> bool:
        """Rollback this transaction and all children.

        Rollback order: deepest children first, then this transaction.
        Uses git reset --hard to the start_sha captured at begin().
        """
        # Rollback children first (deepest first)
        for child in reversed(self._children):
            child.rollback()

        # Rollback this transaction's git state
        rolled_back = False
        if self._record.git and self._record.git.can_rollback:
            path = self._record.git.worktree_path or self._record.git.repo_path
            start_sha = self._record.git.start_sha
            if path and start_sha:
                try:
                    subprocess.run(
                        ["git", "reset", "--hard", start_sha],
                        cwd=path, capture_output=True, timeout=10,
                    )
                    rolled_back = True
                except Exception:
                    pass

        self._record.state = TransactionState.ROLLED_BACK
        self._record.outcome = f"Rolled back to {self._record.git.start_sha[:8] if self._record.git and self._record.git.start_sha else '?'}"
        self._record.ended_at = _now()
        self._archive()
        return rolled_back

    # --- Persistence ---

    def _save(self):
        """Persist current state to active transaction file."""
        path = os.path.join(TX_ACTIVE_DIR, f"{self._record.id}.json")
        with open(path, "w") as f:
            json.dump(_serialize(self._record), f, indent=2)

    def _archive(self):
        """Move from active to log directory and write summary."""
        # Remove from active
        active_path = os.path.join(TX_ACTIVE_DIR, f"{self._record.id}.json")
        if os.path.exists(active_path):
            os.remove(active_path)

        # Write to log
        log_path = os.path.join(TX_LOG_DIR, f"{self._record.id}.json")
        with open(log_path, "w") as f:
            json.dump(_serialize(self._record), f, indent=2)

        # Write progressive disclosure summary
        summary_path = os.path.join(TX_SUMMARY_DIR, f"{self._record.id}.md")
        with open(summary_path, "w") as f:
            f.write(self._render_summary())

    # --- Summary rendering ---

    def _render_summary(self) -> str:
        """Render progressive disclosure summary in llms.txt style."""
        r = self._record
        state_icon = {
            TransactionState.COMPLETED: "ok",
            TransactionState.FAILED: "FAILED",
            TransactionState.ROLLED_BACK: "ROLLED_BACK",
            TransactionState.PAUSED: "PAUSED",
        }.get(r.state, str(r.state.value))

        lines = [
            "---",
            f"id: {r.id}",
            f"goal: {r.goal}",
            f"agent: {r.agent}",
            f"model: {r.model}",
            f"loe: {r.loe}",
            f"state: {state_icon}",
            f"tokens: {r.budget.used}/{r.budget.allocated}",
            f"duration_ms: {r.duration_ms}",
            f"tool_calls: {r.total_tool_calls}",
            f"children: {len(r.children)}",
        ]
        if r.parent_id:
            lines.append(f"parent: {r.parent_id}")
        if r.git and r.git.start_sha:
            lines.append(f"git_start: {r.git.start_sha[:12]}")
        if r.git and r.git.end_sha:
            lines.append(f"git_end: {r.git.end_sha[:12]}")
        if r.files_changed:
            lines.append(f"files_changed: {len(r.files_changed)}")
        lines.append("---")
        lines.append("")

        # One-liner
        outcome = r.outcome or "(no summary)"
        lines.append(f"# {r.goal}")
        lines.append(f"> {outcome}")
        lines.append("")

        # Context
        if r.context:
            lines.append("## Context")
            for ctx in r.context:
                lines.append(f"- [{ctx.kind}] {ctx.ref}: {ctx.summary}")
            lines.append("")

        # Work log (batches)
        if r.batches:
            lines.append("## Work Log")
            for batch in r.batches:
                lines.append(f"### {batch.intent}")
                if batch.justification:
                    lines.append(f"> {batch.justification}")
                for item in batch.items:
                    if isinstance(item, ToolCall):
                        result = f" -> {item.result_summary}" if item.result_summary else ""
                        lines.append(f"- `{item.tool}` {item.justification}{result}")
                    elif isinstance(item, Batch):
                        lines.append(f"- **{item.intent}** ({len(item.tool_calls)} calls)")
                lines.append("")

        # Children
        if r.children:
            lines.append("## Sub-transactions")
            for child_id in r.children:
                lines.append(f"- [{child_id}](../{child_id}.md)")
            lines.append("")

        return "\n".join(lines)

    # --- Query API ---

    @property
    def id(self) -> str:
        return self._record.id

    @property
    def state(self) -> TransactionState:
        return self._record.state

    @property
    def record(self) -> TransactionRecord:
        return self._record

    @staticmethod
    def get_active() -> list[dict]:
        """List all active transactions."""
        _ensure_dirs()
        results = []
        for fname in os.listdir(TX_ACTIVE_DIR):
            if fname.endswith(".json"):
                try:
                    with open(os.path.join(TX_ACTIVE_DIR, fname)) as f:
                        results.append(json.load(f))
                except Exception:
                    pass
        return results

    @staticmethod
    def get_recent(limit: int = 10) -> list[dict]:
        """List recent completed transactions."""
        _ensure_dirs()
        log_files = sorted(
            Path(TX_LOG_DIR).glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:limit]
        results = []
        for path in log_files:
            try:
                with open(path) as f:
                    results.append(json.load(f))
            except Exception:
                pass
        return results

    @staticmethod
    def load(tx_id: str) -> Optional[dict]:
        """Load a transaction by ID (active or archived)."""
        _ensure_dirs()
        for directory in [TX_ACTIVE_DIR, TX_LOG_DIR]:
            path = os.path.join(directory, f"{tx_id}.json")
            if os.path.exists(path):
                with open(path) as f:
                    return json.load(f)
        return None


def _serialize(record: TransactionRecord) -> dict:
    """Serialize a TransactionRecord to a JSON-safe dict."""
    data = {
        "id": record.id,
        "parent_id": record.parent_id,
        "goal": record.goal,
        "justification": record.justification,
        "loe": record.loe,
        "agent": record.agent,
        "model": record.model,
        "budget": {
            "allocated": record.budget.allocated,
            "used": record.budget.used,
            "model": record.budget.model,
            "escalation_count": record.budget.escalation_count,
        },
        "context": [
            {"kind": c.kind, "ref": c.ref, "summary": c.summary, "tokens": c.tokens}
            for c in record.context
        ],
        "git": None,
        "batches": [_serialize_batch(b) for b in record.batches],
        "children": record.children,
        "state": record.state.value,
        "outcome": record.outcome,
        "started_at": record.started_at,
        "ended_at": record.ended_at,
        "duration_ms": record.duration_ms,
        "total_tool_calls": record.total_tool_calls,
        "files_changed": record.files_changed,
    }

    if record.git:
        data["git"] = {
            "repo_path": record.git.repo_path,
            "worktree_path": record.git.worktree_path,
            "branch": record.git.branch,
            "start_sha": record.git.start_sha,
            "end_sha": record.git.end_sha,
            "is_worktree": record.git.is_worktree,
        }

    return data


def _serialize_batch(batch: Batch) -> dict:
    items = []
    for item in batch.items:
        if isinstance(item, ToolCall):
            items.append({
                "type": "tool_call",
                "tool": item.tool,
                "justification": item.justification,
                "params": item.params,
                "opacity": item.opacity.value,
                "result_summary": item.result_summary,
                "tokens_in": item.tokens_in,
                "tokens_out": item.tokens_out,
                "timestamp": item.timestamp,
                "duration_ms": item.duration_ms,
            })
        elif isinstance(item, Batch):
            items.append({
                "type": "batch",
                **_serialize_batch(item),
            })

    return {
        "intent": batch.intent,
        "justification": batch.justification,
        "timestamp": batch.timestamp,
        "items": items,
    }
