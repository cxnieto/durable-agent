"""The outside world of the tests: a shop with orders, refunds, emails and tickets, in its own database.

It does what the real services do. The refund service has a reference to look for a refund, but if it is asked twice,
it pays twice. The email service ignores a key it has already seen. The ticket service offers nothing.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

from durable_agent import Agent, ToolError, tool

TASK = "Ticket 7: Ana says order 1042 arrived broken. Refund it, tell her by email and close the ticket."
SYSTEM = (
    "You solve support tickets. Look at the order first. Refund what it cost, send one email to the customer, "
    "write one note in the ticket and then answer with one sentence. Use one tool at a time."
)


class Shop:
    def __init__(self, path: str | Path, fault: Callable[[str], None] = lambda point: None):
        self.path, self.fault = path, fault
        self.db = sqlite3.connect(path, isolation_level=None, timeout=30)
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS refunds (reference TEXT, order_id INTEGER, amount REAL);
            CREATE TABLE IF NOT EXISTS emails (key TEXT, address TEXT, text TEXT);
            CREATE TABLE IF NOT EXISTS notes (ticket INTEGER, text TEXT);
            """
        )

    def _write(self, sql: str, *values) -> None:
        self.db.execute(sql, values)
        self.fault("done in the outside world, before the answer arrives")

    def done(self) -> dict[str, int]:
        names = ("refunds", "emails", "notes")
        return {n: self.db.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0] for n in names}

    def tools(self) -> list:
        db, write = self.db, self._write

        @tool("none")
        def get_order(order_id: int) -> dict:
            """What was bought, how much it cost and who bought it."""
            if order_id != 1042:
                raise ToolError(f"there is no order {order_id}")
            return {"order_id": 1042, "item": "ceramic lamp", "paid": 38.5, "email": "ana@example.com"}

        def find_refund(key: str, **_) -> dict | None:
            row = db.execute("SELECT order_id, amount FROM refunds WHERE reference = ?", (key,)).fetchone()
            return {"refunded": row[1], "order_id": row[0]} if row else None

        @tool("once", check=find_refund)
        def refund(order_id: int, amount: float, key: str) -> dict:
            """Gives the money back to the customer."""
            if amount > 38.5:
                raise ToolError("the refund is higher than what was paid")
            write("INSERT INTO refunds VALUES (?, ?, ?)", key, order_id, amount)
            return {"refunded": amount, "order_id": order_id}

        @tool("keyed")
        def send_email(address: str, text: str, key: str) -> dict:
            """Sends an email to the customer."""
            if not db.execute("SELECT 1 FROM emails WHERE key = ?", (key,)).fetchone():
                write("INSERT INTO emails VALUES (?, ?, ?)", key, address, text)
            return {"sent": True}

        @tool("once")
        def add_note(ticket: int, text: str) -> dict:
            """Writes a note in the ticket and closes it."""
            write("INSERT INTO notes VALUES (?, ?)", ticket, text)
            return {"closed": True}

        return [get_order, refund, send_email, add_note]


def scripted(messages: list[dict], tools: list[dict]) -> dict:
    """A model that always does the same, so that only the crash changes between one test and the next."""
    plan = [
        ("get_order", {"order_id": 1042}),
        ("refund", {"order_id": 1042, "amount": 38.5}),
        ("send_email", {"address": "ana@example.com", "text": "We have refunded your lamp, $38.50."}),
        ("add_note", {"ticket": 7, "text": "Refunded, the customer knows."}),
    ]
    step = sum(m["role"] == "tool" for m in messages)
    if step == len(plan):
        return {"role": "assistant", "content": "Order 1042 is refunded and Ana has an email."}
    name, arguments = plan[step]
    call = {"id": f"c{step}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


def support(shop: Shop, model=scripted, tools: list | None = None) -> Agent:
    return Agent(model, tools or shop.tools(), SYSTEM)
