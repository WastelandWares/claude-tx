"""Core data models for claude-tx.

Design principles:
- Transactions nest recursively (tree structure)
- Every tool call has a justification
- Tool calls group into batches with higher-level intent
- Opacity is scored per operation
- Summaries use progressive disclosure (frontmatter → one-liner → detail)
"""

from __future__ import annotations

import enum
import time
import datetime
from dataclasses import dataclass, field
from typing import Optional, Union


class TransactionState(enum.Enum):
    """Lifecycle states for a transaction."""
    PENDING = "pending"        # created but not started
    ACTIVE = "active"          # work in progress
    COMPLETED = "completed"    # finished successfully
    FAILED = "failed"          # finished with error
    ROLLED_BACK = "rolled_back"  # reverted
    PAUSED = "paused"          # budget exceeded, awaiting escalation


class LOE(enum.Enum):
    """Level of effort — drives model selection and budget."""
    TRIVIAL = "trivial"    # < 5 min, < 10k tokens
    SMALL = "small"        # 5-15 min, < 50k tokens
    MEDIUM = "medium"      # 15-60 min, < 200k tokens
    LARGE = "large"        # 1-4 hours, < 500k tokens
    EPIC = "epic"          # 4+ hours, 500k+ tokens

    @property
    def default_model(self) -> str:
        """Default model for this LOE tier."""
        return {
            LOE.TRIVIAL: "local",       # Ollama
            LOE.SMALL: "haiku",          # Claude Haiku
            LOE.MEDIUM: "sonnet",        # Claude Sonnet
            LOE.LARGE: "opus",           # Claude Opus
            LOE.EPIC: "opus",            # Claude Opus (with checkpoints)
        }[self]

    @property
    def default_budget(self) -> int:
        """Default token budget for this LOE tier."""
        return {
            LOE.TRIVIAL: 10_000,
            LOE.SMALL: 50_000,
            LOE.MEDIUM: 200_000,
            LOE.LARGE: 500_000,
            LOE.EPIC: 1_000_000,
        }[self]


class OpacityLevel(enum.IntEnum):
    """How statically analyzable is this operation?

    From Thomas's "Opacity as Policy" framework:
    - Level 0: fully transparent, intent is self-evident
    - Level 4: fully opaque, intent is undecidable
    """
    TRANSPARENT = 0     # ReadFile, ReadDir, Search
    DETERMINISTIC = 1   # WriteFile, EditFile, Transform
    CONDITIONAL = 2     # Build, Test (known toolchain, unknown outcome)
    DELEGATED = 3       # Network call, inline code execution
    OPAQUE = 4          # Script/binary execution (undecidable)


@dataclass
class ContextItem:
    """A piece of context provided to the transaction.

    Context items are the "input" to a transaction — what the agent
    needs to understand before it can do the work.
    """
    kind: str          # "file", "document", "prompt", "image", "issue", "url"
    ref: str           # path, URL, issue number, etc.
    summary: str = ""  # one-line description of what this provides
    tokens: int = 0    # estimated token cost to include


@dataclass
class ToolCall:
    """A single tool invocation within a transaction.

    Every tool call must have a justification — why this specific
    call, not just what it does.
    """
    tool: str                          # Read, Write, Edit, Bash, Grep, etc.
    justification: str                 # why this call (short)
    params: dict = field(default_factory=dict)  # tool parameters
    opacity: OpacityLevel = OpacityLevel.TRANSPARENT
    result_summary: Optional[str] = None   # filled after execution
    tokens_in: int = 0                 # input tokens consumed
    tokens_out: int = 0                # output tokens consumed
    timestamp: str = ""
    duration_ms: int = 0

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = _now()


@dataclass
class Batch:
    """A group of tool calls with a shared intent.

    Batches nest recursively. A batch of batches represents a
    multi-step investigation or operation.

    Example:
        Batch("Diagnose auth failure #42", [
            Batch("Check server logs", [
                ToolCall("Read", "Read nginx access log", ...),
                ToolCall("Grep", "Find 401 responses", ...),
            ]),
            Batch("Check middleware config", [
                ToolCall("Read", "Read auth middleware", ...),
            ]),
        ])
    """
    intent: str                                    # what this group achieves
    items: list[Union[ToolCall, 'Batch']] = field(default_factory=list)
    justification: Optional[str] = None            # longer explanation if needed
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = _now()

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Flatten all tool calls from nested batches."""
        calls = []
        for item in self.items:
            if isinstance(item, ToolCall):
                calls.append(item)
            elif isinstance(item, Batch):
                calls.extend(item.tool_calls)
        return calls

    @property
    def total_tokens(self) -> int:
        return sum(tc.tokens_in + tc.tokens_out for tc in self.tool_calls)


@dataclass
class GitState:
    """Snapshot of git state for rollback capability."""
    repo_path: str
    worktree_path: Optional[str] = None
    branch: Optional[str] = None
    start_sha: Optional[str] = None    # commit SHA when tx began
    end_sha: Optional[str] = None      # commit SHA when tx ended
    is_worktree: bool = False

    @property
    def can_rollback(self) -> bool:
        return self.start_sha is not None


@dataclass
class BudgetStatus:
    """Token budget tracking for a transaction."""
    allocated: int = 0       # total budget
    used: int = 0            # tokens consumed so far
    model: str = ""          # current model
    escalation_count: int = 0  # times budget was exceeded and escalated

    @property
    def remaining(self) -> int:
        return max(0, self.allocated - self.used)

    @property
    def utilization(self) -> float:
        if self.allocated == 0:
            return 0.0
        return self.used / self.allocated

    @property
    def exceeded(self) -> bool:
        return self.used >= self.allocated and self.allocated > 0


@dataclass
class TransactionRecord:
    """The complete record of a transaction.

    This is what gets persisted to disk and rolled up into summaries.
    Designed for progressive disclosure: frontmatter gives the overview,
    drill into children/batches for detail.
    """
    # Identity
    id: str
    parent_id: Optional[str] = None

    # Intent
    goal: str = ""
    justification: str = ""
    loe: str = "medium"

    # Agent
    agent: str = ""
    model: str = ""

    # Budget
    budget: BudgetStatus = field(default_factory=BudgetStatus)

    # Context
    context: list[ContextItem] = field(default_factory=list)

    # Git state (for rollback)
    git: Optional[GitState] = None

    # Work log
    batches: list[Batch] = field(default_factory=list)

    # Children (nested transactions)
    children: list[str] = field(default_factory=list)  # child tx IDs

    # Lifecycle
    state: TransactionState = TransactionState.PENDING
    outcome: Optional[str] = None  # success message or error
    started_at: str = ""
    ended_at: str = ""

    # Metrics
    duration_ms: int = 0
    total_tool_calls: int = 0
    files_changed: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.id:
            self.id = f"tx_{int(time.time())}_{self.agent or 'anon'}"
        if not self.started_at:
            self.started_at = _now()


def _now() -> str:
    return datetime.datetime.now(
        datetime.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
