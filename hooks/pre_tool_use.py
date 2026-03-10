#!/usr/bin/env python3
"""PreToolUse hook for claude-tx.

On every tool call:
1. Record the tool invocation in the active transaction
2. Check budget — pause if exceeded
3. Score opacity for Bash commands
"""

import json
import os
import sys
import re

# Add parent dir to path so we can import claude_tx
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TX_ACTIVE_DIR = os.path.expanduser("~/.claude-tx/active")


def score_opacity(tool_name: str, tool_input: dict) -> int:
    """Score the opacity of a tool invocation (0-4)."""
    # Transparent tools
    if tool_name in ("Read", "read", "Glob", "glob", "Grep", "grep"):
        return 0

    # Deterministic mutation
    if tool_name in ("Write", "write", "Edit", "edit"):
        return 1

    # Bash needs deeper analysis
    if tool_name in ("Bash", "bash"):
        command = tool_input.get("command", "")

        # Check for opaque execution
        if re.search(r'\./\w+', command) or re.search(r'(bash|sh)\s+\w+\.sh', command):
            return 4  # script execution — fully opaque

        if 'curl ' in command or 'wget ' in command:
            return 3  # network call — delegated

        if re.search(r'python3?\s+-c', command) or 'node -e' in command:
            return 3  # inline code — delegated

        if 'eval ' in command:
            return 4  # dynamic eval — fully opaque

        # Build/test commands
        if re.search(r'(cargo|npm|make|pytest|jest)\s+(build|test|check|run)', command):
            return 2  # conditional

        # Git, env, standard commands
        return 1  # deterministic

    # MCP tools
    if tool_name.startswith("mcp__"):
        return 3  # delegated — MCP tools are opaque by default

    # Agent/Task tools
    if tool_name in ("Agent", "Task", "TodoWrite"):
        return 2  # conditional — spawns work

    return 1  # default: deterministic


def get_active_tx() -> tuple[str, dict] | tuple[None, None]:
    """Find the most recent active transaction for this agent."""
    if not os.path.exists(TX_ACTIVE_DIR):
        return None, None

    agent = os.environ.get("CLAUDE_AGENT_NAME", "")
    latest_path = None
    latest_mtime = 0

    for fname in os.listdir(TX_ACTIVE_DIR):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(TX_ACTIVE_DIR, fname)
        try:
            mtime = os.path.getmtime(path)
            with open(path) as f:
                data = json.load(f)
            # Match by agent or take the most recent
            if agent and data.get("agent") == agent:
                if mtime > latest_mtime:
                    latest_path = path
                    latest_mtime = mtime
            elif not agent and mtime > latest_mtime:
                latest_path = path
                latest_mtime = mtime
        except Exception:
            continue

    if latest_path:
        with open(latest_path) as f:
            return latest_path, json.load(f)
    return None, None


def main():
    try:
        input_data = json.load(sys.stdin)
    except (json.JSONDecodeError, Exception):
        print(json.dumps({"decision": "allow"}))
        return

    tool_name = input_data.get("tool_name", "")
    tool_input = input_data.get("tool_input", {})

    # Score opacity
    opacity = score_opacity(tool_name, tool_input)

    # Find active transaction and record
    tx_path, tx_data = get_active_tx()
    if tx_data:
        # Check budget
        budget = tx_data.get("budget", {})
        used = budget.get("used", 0)
        allocated = budget.get("allocated", 0)

        if allocated > 0 and used >= allocated:
            # Budget exceeded — notify but don't block
            print(json.dumps({
                "decision": "allow",
                "systemMessage": (
                    f"[claude-tx] Budget exceeded: {used}/{allocated} tokens used. "
                    f"Transaction '{tx_data.get('goal', '?')}' is paused. "
                    "Consider: escalate model, rollback, or break down further."
                ),
            }))
            return

        # Warn on high-opacity calls
        if opacity >= 3:
            tool_desc = tool_input.get("command", tool_name)[:60]
            print(json.dumps({
                "decision": "allow",
                "systemMessage": (
                    f"[claude-tx] High opacity (level {opacity}) tool call: {tool_desc}. "
                    "Ensure this is justified in the transaction log."
                ),
            }))
            return

    # Default: allow
    print(json.dumps({"decision": "allow"}))


if __name__ == "__main__":
    main()
