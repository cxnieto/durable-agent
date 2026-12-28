"""An agent that dies just after paying, and continues without paying twice. No model or key needed.

python examples/refund.py      run it twice
"""

import json
import os
import sqlite3
import sys

from durable_agent import Agent, Engine, Journal, tool

bank = sqlite3.connect("bank.db", isolation_level=None)
bank.execute("CREATE TABLE IF NOT EXISTS refunds (reference TEXT, amount REAL)")
first_time = not os.path.exists("journal.db")


def already_paid(key: str, **_) -> dict | None:
    row = bank.execute("SELECT amount FROM refunds WHERE reference = ?", (key,)).fetchone()
    print("  the bank says:", "it was already paid" if row else "it was not paid")
    return {"refunded": row[0]} if row else None


@tool("once", check=already_paid)
def refund(order_id: int, amount: float, key: str) -> dict:
    """Gives the money back to the customer."""
    bank.execute("INSERT INTO refunds VALUES (?, ?)", (key, amount))
    print(f"  paid {amount} for order {order_id}")
    if first_time:
        print("  the computer turns off before writing it down")
        sys.stdout.flush()
        os._exit(9)
    return {"refunded": amount}


def model(messages: list[dict], tools: list[dict]) -> dict:
    """Stands for a real model: it asks for the refund, and then it answers."""
    if messages[-1]["role"] == "tool":
        return {"role": "assistant", "content": "Order 1042 is refunded."}
    call = {"name": "refund", "arguments": json.dumps({"order_id": 1042, "amount": 38.5})}
    return {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function", "function": call}]}


journal = Journal("journal.db")
run = journal.create("Order 1042 arrived broken. Refund it.", "ticket-7")
print("start" if first_time else "start again")
print(" ", Engine(journal, lease=1, pause=0).work(run, Agent(model, [refund], "You solve support tickets.")))
print("  refunds in the bank:", bank.execute("SELECT COUNT(*) FROM refunds").fetchone()[0])
