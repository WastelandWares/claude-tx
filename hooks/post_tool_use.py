#!/usr/bin/env python3
"""PostToolUse hook for claude-tx.

After each tool call:
1. Record completion in active transaction
2. Update token consumption estimate
3. Track files changed (for Write/Edit)
"""

import json
import os
import sys

TX_ACTIVE_DIR = os.path.expanduser("~/.claude-tx/active")


def estimate_tokens(tool_input: dict, tool_output: str) -> tuple[int, int]:
    """Rough token estimate from input/output size.

    Not precise — intended for budget tracking, not billing.
    Rule of thumb: ~4 chars per token.
    """
    input_str = json.dumps(tool_input)
    tokens_in = len(input_str) // 4
    tokens_out = len(tool_output) // 4 if tool_output else 0
    return tokens_in, tokens_out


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
        return

    tool_name = input_data.get("tool_name", "")
    tool_input = input_data.get("tool_input", {})
    tool_output = input_data.get("tool_output", "")

    # Find active transaction
    tx_path, tx_data = get_active_tx()
    if not tx_data or not tx_path:
        return

    # Estimate token consumption
    tokens_in, tokens_out = estimate_tokens(tool_input, tool_output)
    tx_data["budget"]["used"] = tx_data["budget"].get("used", 0) + tokens_in + tokens_out

    # Track files changed
    if tool_name in ("Write", "write", "Edit", "edit"):
        file_path = tool_input.get("file_path", "")
        if file_path:
            changed = tx_data.get("files_changed", [])
            if file_path not in changed:
                changed.append(file_path)
                tx_data["files_changed"] = changed

    # Increment tool call count
    tx_data["total_tool_calls"] = tx_data.get("total_tool_calls", 0) + 1

    # Persist
    try:
        with open(tx_path, "w") as f:
            json.dump(tx_data, f, indent=2)
    except Exception:
        pass


if __name__ == "__main__":
    main()
