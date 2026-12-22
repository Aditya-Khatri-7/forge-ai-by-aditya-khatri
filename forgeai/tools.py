from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import requests

from .models import Document

TOOL_REGISTRY: list[dict[str, Any]] = [
    {
        "name": "csv_lookup",
        "description": "Filter rows in an uploaded CSV document by column=value pairs.",
        "args": {"filters": "object of column to value, or query string such as sku=AB-100"},
        "requires_network": False,
    },
    {
        "name": "calculator",
        "description": "Safely evaluate arithmetic such as totals, percentages, and unit conversions.",
        "args": {"expression": "arithmetic expression as a string"},
        "requires_network": False,
    },
    {
        "name": "open_meteo",
        "description": "Keyless public weather API for current conditions and short forecasts.",
        "args": {"location": "city name", "days": "1-7"},
        "requires_network": True,
    },
    {
        "name": "current_date",
        "description": "Return the current UTC date and ISO timestamp.",
        "args": {"timezone": "optional IANA timezone name"},
        "requires_network": False,
    },
]

TOOL_NAMES = [item["name"] for item in TOOL_REGISTRY]


def tool_registry_text() -> str:
    return "\n".join(
        f"- {item['name']}: {item['description']} Args: {item['args']}" for item in TOOL_REGISTRY
    )


def infer_required_tools(brief: str, requirements_text: str, documents: list[Document]) -> list[str]:
    text = f"{brief}\n{requirements_text}".lower()
    tools: list[str] = []

    weather_terms = ("weather", "temperature", "forecast", "climate", "rainfall", "open-meteo")
    if any(term in text for term in weather_terms):
        tools.append("open_meteo")

    calc_terms = (
        "calculate", "calculation", "compute", "total", "subtotal", "cost", "price", "budget",
        "discount", "percentage", "percent", "conversion", "convert", "sum", "arithmetic",
    )
    if any(term in text for term in calc_terms):
        tools.append("calculator")

    date_terms = ("today", "current date", "current time", "as of now", "relative date", "this week")
    if any(term in text for term in date_terms):
        tools.append("current_date")

    if any(document.kind == "csv" for document in documents):
        table_terms = (
            "lookup", "catalogue", "catalog", "sku", "stock", "supplier", "inventory", "filter",
            "row", "table", "spares", "part", "price", "lead time",
        )
        if any(term in text for term in table_terms):
            tools.append("csv_lookup")

    return [name for name in TOOL_NAMES if name in tools]


def validate_tool_selection(
    selected: list[str],
    allowed_tools: list[str],
) -> tuple[list[str], list[str]]:
    cleaned = [str(name).strip() for name in selected if str(name).strip() in TOOL_NAMES]
    accepted: list[str] = []
    rejected: list[str] = []
    for name in dict.fromkeys(cleaned):
        if name in allowed_tools:
            accepted.append(name)
        else:
            rejected.append(name)
    return accepted, rejected


class ToolError(RuntimeError):
    pass


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MATH_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
}


def safe_calculator(expression: str) -> float:
    tree = ast.parse(expression, mode="eval")

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = evaluate(node.left), evaluate(node.right)
            return float(_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](evaluate(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func = _MATH_FUNCS.get(node.func.id)
            if func is None:
                raise ToolError(f"Unsupported function: {node.func.id}")
            return float(func(*[evaluate(arg) for arg in node.args]))
        raise ToolError("Unsafe or unsupported expression")

    result = evaluate(tree)
    if not math.isfinite(result):
        raise ToolError("Result is not finite")
    return result


@dataclass
class ToolInvocation:
    tool: str
    args: dict[str, Any]
    result: str


class ToolExecutor:
    def __init__(self, allowed_tools: list[str], documents: list[Document]) -> None:
        self.allowed_tools = allowed_tools
        self.documents = documents

    def execute(self, tool: str, args: dict[str, Any]) -> ToolInvocation:
        if tool not in self.allowed_tools:
            raise ToolError(f"Tool '{tool}' is not attached to this agent")
        args = args or {}
        if tool == "calculator":
            expression = str(args.get("expression", ""))
            if not expression:
                expression = str(args.get("query", ""))
            result = f"{safe_calculator(expression):.6g}"
        elif tool == "current_date":
            zone = str(args.get("timezone", "UTC"))
            try:
                from zoneinfo import ZoneInfo

                now = datetime.now(ZoneInfo(zone))
            except Exception:
                now = datetime.now(timezone.utc)
                zone = "UTC"
            result = f"{now.isoformat(timespec='seconds')} ({zone})"
        elif tool == "csv_lookup":
            result = self._csv_lookup(args)
        elif tool == "open_meteo":
            result = self._weather(args)
        else:
            raise ToolError(f"Unknown tool: {tool}")
        return ToolInvocation(tool=tool, args=args, result=result)

    def _csv_lookup(self, args: dict[str, Any]) -> str:
        filters = args.get("filters") or args.get("query") or {}
        if isinstance(filters, str):
            filters = self._parse_filters(str(filters))
        rows: list[str] = []
        for document in self.documents:
            if document.kind != "csv":
                continue
            for line in document.text.splitlines():
                if not line.startswith("Row "):
                    continue
                if all(re.search(rf"(?i)\b{re.escape(str(key))}\s*=\s*{re.escape(str(value))}\b", line)
                       for key, value in filters.items()):
                    rows.append(f"{document.name}: {line}")
        if not rows:
            return f"No CSV rows matched filters: {filters}"
        return "\n".join(rows[:10])

    @staticmethod
    def _parse_filters(query: str) -> dict[str, str]:
        filters: dict[str, str] = {}
        for part in re.split(r"[;,]", query):
            if "=" in part:
                key, value = part.split("=", 1)
                filters[key.strip()] = value.strip()
        return filters

    @staticmethod
    def _weather(args: dict[str, Any]) -> str:
        location = str(args.get("location") or "")
        if not location:
            raise ToolError("location is required for open_meteo")
        days = max(1, min(7, int(args.get("days", 1))))
        try:
            geo = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1},
                timeout=8,
            ).json()
            place = (geo.get("results") or [{}])[0]
            latitude, longitude = place.get("latitude"), place.get("longitude")
            if latitude is None or longitude is None:
                raise ToolError(f"Could not geocode location: {location}")
            forecast = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": latitude,
                    "longitude": longitude,
                    "current": "temperature_2m,weather_code,wind_speed_10m",
                    "daily": "temperature_2m_max,temperature_2m_min",
                    "forecast_days": days,
                    "timezone": "auto",
                },
                timeout=8,
            ).json()
            current = forecast.get("current", {})
            daily = forecast.get("daily", {})
            return (
                f"Location: {place.get('name', location)}\n"
                f"Current temperature: {current.get('temperature_2m')} C\n"
                f"Weather code: {current.get('weather_code')}\n"
                f"Wind: {current.get('wind_speed_10m')} km/h\n"
                f"Daily max: {daily.get('temperature_2m_max')}\n"
                f"Daily min: {daily.get('temperature_2m_min')}"
            )
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"open_meteo request failed: {exc}") from exc
