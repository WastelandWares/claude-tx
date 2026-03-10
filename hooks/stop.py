#!/usr/bin/env python3
"""Stop hook for claude-tx.

When a Claude Code session ends:
1. Mark any active transactions as interrupted
2. Archive them with partial state
3. Write summary for review
"""

import json
import os
import sys
import datetime

TX_ACTIVE_DIR = os.path.expanduser("~/.claude-tx/active")
TX_LOG_DIR = os.path.expanduser("~/.claude-tx/log")
TX_SUMMARY_DIR = os.path.expanduser("~/.claude-tx/summaries")


def main():
    if not os.path.exists(TX_ACTIVE_DIR):
        return

    agent = os.environ.get("CLAUDE_AGENT_NAME", "")
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for fname in os.listdir(TX_ACTIVE_DIR):
        if not fname.endswith(".json"):
            continue

        path = os.path.join(TX_ACTIVE_DIR, fname)
        try:
            with open(path) as f:
                tx = json.load(f)

            # Only interrupt transactions belonging to this agent (or all if no agent set)
            if agent and tx.get("agent") != agent:
                continue

            # Mark as interrupted
            tx["state"] = "failed"
            tx["outcome"] = "Session ended — transaction interrupted"
            tx["ended_at"] = now

            # Archive
            os.makedirs(TX_LOG_DIR, exist_ok=True)
            log_path = os.path.join(TX_LOG_DIR, fname)
            with open(log_path, "w") as f:
                json.dump(tx, f, indent=2)

            # Write summary
            os.makedirs(TX_SUMMARY_DIR, exist_ok=True)
            summary_path = os.path.join(TX_SUMMARY_DIR, fname.replace(".json", ".md"))
            with open(summary_path, "w") as f:
                f.write(f"---\nid: {tx['id']}\nstate: INTERRUPTED\n---\n\n")
                f.write(f"# {tx.get('goal', '?')}\n")
                f.write(f"> Session ended before transaction completed.\n")
                f.write(f"> Tokens used: {tx.get('budget', {}).get('used', 0)}/{tx.get('budget', {}).get('allocated', 0)}\n")
                f.write(f"> Tool calls: {tx.get('total_tool_calls', 0)}\n")

            # Remove from active
            os.remove(path)

        except Exception:
            pass


if __name__ == "__main__":
    main()
