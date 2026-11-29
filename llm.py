"""Small Ollama client with disk caching and validated structured output."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar, get_args, get_origin

import requests
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)
ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "qwen2.5:3b-instruct"
DEFAULT_ENDPOINT = "http://localhost:11434"
MAX_REPAIR_RETRIES = 2
TRACE_PATH: Path | None = None


class LLMFallback(RuntimeError):
    """Raised when structured output could not be produced and fallback was used."""

    def __init__(self, reason: str, value: BaseModel | None = None):
        super().__init__(reason)
        self.value = value


def set_trace_path(path: str | Path | None) -> None:
    global TRACE_PATH
    TRACE_PATH = Path(path) if path is not None else None


def _log_event(status: str, **details: Any) -> None:
    event = {"stage": "llm", "status": status, **details}
    print(f"[llm] {status}: {details.get('error', '')}", file=sys.stderr, flush=True)
    if TRACE_PATH is not None:
        try:
            with TRACE_PATH.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass


def _cache_path(
    prompt: str, model: str, output_schema: dict[str, Any] | None, temperature: float,
    num_predict: int | None = None,
) -> Path:
    payload = json.dumps(
        {"prompt": prompt, "model": model, "schema": output_schema, "temperature": temperature,
         "num_predict": num_predict},
        sort_keys=True,
        ensure_ascii=True,
    )
    key = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return ROOT / ".cache" / "llm" / f"{key}.json"


def _schema_json(schema: type[BaseModel]) -> dict[str, Any]:
    if hasattr(schema, "model_json_schema"):
        return schema.model_json_schema()
    return schema.schema()


def call(
    prompt: str,
    *,
    model: str | None = None,
    output_schema: dict[str, Any] | None = None,
    temperature: float = 0.0,
    num_predict: int | None = None,
    _cache_response: bool = True,
) -> str:
    """Call Ollama, caching successful raw response text by request content."""
    selected_model = model or os.getenv("FORGE_MODEL", DEFAULT_MODEL)
    cache_file = _cache_path(prompt, selected_model, output_schema, temperature, num_predict)
    if _cache_response and output_schema is None and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))["response"]

    endpoint = os.getenv("OLLAMA_HOST", DEFAULT_ENDPOINT).rstrip("/")
    body: dict[str, Any] = {
        "model": selected_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, **({"num_predict": num_predict} if num_predict else {})},
    }
    if output_schema is not None:
        body["format"] = output_schema

    response = requests.post(f"{endpoint}/api/generate", json=body, timeout=300)
    response.raise_for_status()
    text = response.json().get("response", "")
    if not isinstance(text, str) or not text.strip():
        return ""
    if output_schema is not None or not _cache_response:
        return text

    _write_cache(cache_file, text)
    return text


def _write_cache(cache_file: Path, text: str) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_file.with_suffix(".tmp")
    temporary.write_text(json.dumps({"response": text}), encoding="utf-8")
    temporary.replace(cache_file)


def _validate_json(raw: str, schema: type[T]) -> T:
    value = json.loads(raw)
    if hasattr(schema, "model_validate"):
        return schema.model_validate(value)
    return schema.parse_obj(value)


def _fallback_value(annotation: Any) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is not None:
        if origin is list:
            return []
        if origin is dict:
            return {}
        if args:
            non_null = [arg for arg in args if arg is not type(None)]
            return None if len(non_null) != len(args) else _fallback_value(non_null[0])
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _fallback_instance(annotation, None)
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return next(iter(annotation), None)
    return {str: "", int: 0, float: 0.0, bool: False}.get(annotation)


def _fallback_instance(schema: type[T], fallback: Any) -> T:
    if fallback is not None:
        value = fallback() if callable(fallback) else fallback
        if isinstance(value, schema):
            return value
        if hasattr(schema, "model_validate"):
            return schema.model_validate(value)
        return schema.parse_obj(value)

    fields = getattr(schema, "model_fields", getattr(schema, "__fields__", {}))
    values: dict[str, Any] = {}
    for name, field in fields.items():
        required = field.is_required() if hasattr(field, "is_required") else field.required
        if not required:
            continue
        annotation = getattr(field, "annotation", None) or getattr(field, "outer_type_", Any)
        values[name] = _fallback_value(annotation)
    if hasattr(schema, "model_validate"):
        return schema.model_validate(values)
    return schema.parse_obj(values)


def json_call(
    prompt: str,
    schema: type[T],
    *,
    model: str | None = None,
    fallback: Any = None,
    temperature: float = 0.0,
    num_predict: int | None = None,
) -> T:
    """Return a Pydantic-validated model, repairing invalid JSON twice at most."""
    output_schema = _schema_json(schema)
    current_prompt = prompt
    last_error = "No response received"
    repair_template = (ROOT / "prompts" / "json_repair.md").read_text(encoding="utf-8")
    selected_model = model or os.getenv("FORGE_MODEL", DEFAULT_MODEL)

    for attempt in range(MAX_REPAIR_RETRIES + 1):
        cache_file = _cache_path(current_prompt, selected_model, output_schema, temperature, num_predict)
        raw = ""
        try:
            if cache_file.exists():
                raw = json.loads(cache_file.read_text(encoding="utf-8"))["response"]
            else:
                raw = call(
                    current_prompt, model=model, output_schema=output_schema,
                    temperature=temperature, num_predict=num_predict, _cache_response=False,
                )
            if not raw.strip():
                raise ValueError("Empty LLM response")
            parsed = _validate_json(raw, schema)
            _write_cache(cache_file, raw)
            return parsed
        except (requests.RequestException, ValueError, TypeError) as error:
            cache_file.unlink(missing_ok=True)
            last_error = str(error)
            _log_event("exception", error=last_error, attempt=attempt + 1)
            if attempt == MAX_REPAIR_RETRIES:
                break
            current_prompt = (
                repair_template.replace("{{schema}}", json.dumps(output_schema))
                .replace("{{prompt}}", prompt)
                .replace("{{output}}", raw)
                .replace("{{error}}", last_error)
            )

    try:
        value = _fallback_instance(schema, fallback)
    except Exception as error:
        last_error = f"{last_error}; deterministic fallback failed: {error}"
        _log_event("fallback_error", error=last_error)
        raise LLMFallback(last_error) from error
    _log_event("fallback", error=last_error)
    raise LLMFallback(last_error, value)