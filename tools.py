"""Small tool registry with conservative, evidence-based tool selection."""

from __future__ import annotations

import ast
import csv
import math
import operator
import re
from datetime import date
from pathlib import Path
from typing import Any

import requests
from pydantic import BaseModel, Field

from llm import json_call

ROOT = Path(__file__).resolve().parent
MAX_CALC_INPUT = 256
MAX_CALC_MAGNITUDE = 1e100


class ToolChoice(BaseModel):
    name: str
    justification: str


class ToolChoices(BaseModel):
    choices: list[ToolChoice] = Field(default_factory=list)


def csv_lookup(path: str | Path, column: str, value: str) -> list[dict[str, str]]:
    """Return CSV rows whose selected column matches value case-insensitively."""
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if column not in (reader.fieldnames or []):
            raise ValueError(f"Unknown CSV column: {column}")
        return [row for row in reader if (row.get(column) or "").casefold() == value.casefold()]


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_arithmetic(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _eval_arithmetic(node.left)
        right = _eval_arithmetic(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent is too large")
        value = _BINARY_OPERATORS[type(node.op)](left, right)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        value = _UNARY_OPERATORS[type(node.op)](_eval_arithmetic(node.operand))
    else:
        raise ValueError("Only numeric arithmetic expressions are allowed")
    if not math.isfinite(value) or abs(value) > MAX_CALC_MAGNITUDE:
        raise ValueError("Calculation result is outside the allowed range")
    return value


def calculator(expression: str) -> int | float:
    """Evaluate bounded numeric arithmetic without evaluating Python code."""
    if len(expression) > MAX_CALC_INPUT:
        raise ValueError("Expression is too long")
    try:
        tree = ast.parse(expression, mode="eval")
        return _eval_arithmetic(tree.body)
    except (SyntaxError, ZeroDivisionError, OverflowError) as error:
        raise ValueError("Invalid or unsafe arithmetic expression") from error


def http_api(location: str) -> dict[str, Any]:
    """Fetch current conditions from Open-Meteo for a named location."""
    geocode = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": location, "count": 1, "language": "en", "format": "json"},
        timeout=15,
    )
    geocode.raise_for_status()
    places = geocode.json().get("results", [])
    if not places:
        raise ValueError(f"Location not found: {location}")
    place = places[0]
    forecast = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
        },
        timeout=15,
    )
    forecast.raise_for_status()
    return {"location": place.get("name", location), "current": forecast.json().get("current", {})}


def current_date() -> str:
    return date.today().isoformat()


TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "csv_lookup": {"description": "Find matching rows in a supplied CSV table."},
    "calculator": {"description": "Evaluate safe numeric arithmetic."},
    "http_api": {"description": "Fetch current weather from Open-Meteo for a location."},
    "current_date": {"description": "Return today's date."},
}
TOOL_FUNCTIONS = {
    "csv_lookup": csv_lookup,
    "calculator": calculator,
    "http_api": http_api,
    "current_date": current_date,
}
_INTENTS = {
    "csv_lookup": re.compile(r"\b(csv|spreadsheet|table lookup|lookup rows|tabular data)\b", re.I),
    "calculator": re.compile(r"\b(calculat\w*|arithmetic|percentage|percentages|compute|math)\b", re.I),
    "http_api": re.compile(r"\b(weather|forecast|rain|precipitation|open-meteo|weather api)\b", re.I),
    "current_date": re.compile(r"\b(today'?s date|current date|date today|what date is it)\b", re.I),
}


def select_tools(brief: str, chunks: list[dict[str, Any]] | None = None) -> list[dict[str, str]]:
    """Select model-proposed tools only when brief or supplied docs justify them."""
    docs = chunks or []
    context = "\n".join(f"{item.get('doc', '')}: {item.get('text', '')}" for item in docs)[:4000]
    template = (ROOT / "prompts" / "tool_selection.md").read_text(encoding="utf-8")
    prompt = template.replace("{{brief}}", brief[:3000]).replace("{{tools}}", str(TOOL_REGISTRY))
    prompt = prompt.replace("{{documents}}", context)
    choices = json_call(prompt, ToolChoices).choices
    searchable = brief + "\n" + context
    has_csv = any(str(item.get("doc", "")).lower().endswith(".csv") for item in docs)
    selected: list[dict[str, str]] = []
    seen: set[str] = set()
    for choice in choices:
        if choice.name not in TOOL_REGISTRY or choice.name in seen:
            continue
        justified = bool(_INTENTS[choice.name].search(searchable))
        if choice.name == "csv_lookup":
            justified = justified or has_csv
        if justified:
            selected.append({"name": choice.name, "justification": choice.justification.strip()[:500]})
            seen.add(choice.name)
    catalog_intent = re.search(r"\b(procurement|spare parts?|catalog(?:ue)?|supplier prices?)\b", brief, re.I)
    if has_csv and catalog_intent and "csv_lookup" not in seen:
        selected.append({
            "name": "csv_lookup",
            "justification": "The brief requests parts or supplier lookup and the supplied documents include a CSV catalogue.",
        })
    return selected