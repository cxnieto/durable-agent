"""The usual loop: the model asks for tools, gets the results and answers. Written on top of Context, it is durable."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .engine import Context, StepFailed, Tool

TYPES = {"str": "string", "int": "integer", "float": "number", "bool": "boolean"}


def describe(tool: Tool) -> dict:
    kinds = {p.name: getattr(p.annotation, "__name__", str(p.annotation)) for p in tool.parameters}
    schema = {
        "type": "object",
        "properties": {name: {"type": TYPES.get(kind, "string")} for name, kind in kinds.items()},
        "required": [p.name for p in tool.parameters if p.default is p.empty],
    }
    text = " ".join((tool.run.__doc__ or tool.name).split())
    return {"type": "function", "function": {"name": tool.name, "description": text, "parameters": schema}}


class Agent:
    def __init__(
        self, model: Callable[[list[dict], list[dict]], dict], tools: list[Tool], system: str, turns: int = 12
    ):
        self.ask_model, self.tools, self.system, self.turns = model, {t.name: t for t in tools}, system, turns
        self.schemas = [describe(t) for t in tools]

    def __call__(self, ctx: Context, task: str) -> str:
        messages: list[dict] = [{"role": "system", "content": self.system}, {"role": "user", "content": task}]
        for _ in range(self.turns):
            reply = ctx.model(lambda: self.ask_model(messages, self.schemas), [messages, self.schemas])
            messages.append(reply)
            if not reply.get("tool_calls"):
                return reply.get("content") or ""
            for call in reply["tool_calls"]:
                result = self._call(ctx, call["function"])
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
        raise RuntimeError(f"no answer after {self.turns} turns")

    def _call(self, ctx: Context, function: dict) -> str:
        tool = self.tools.get(function["name"])
        if tool is None:
            return f"error: there is no tool called {function['name']}"
        try:
            arguments: Any = json.loads(function["arguments"] or "{}")
        except ValueError:
            return "error: the arguments are not JSON"
        names = {p.name for p in tool.parameters}
        needed = {p.name for p in tool.parameters if p.default is p.empty}
        if not isinstance(arguments, dict) or not needed <= arguments.keys() <= names:
            return f"error: the arguments of {tool.name} are {', '.join(sorted(names))}"
        try:
            return json.dumps(ctx.tool(tool, arguments), ensure_ascii=False)
        except StepFailed as e:
            return f"error: {e}"
