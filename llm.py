"""Transports for document annotation with Ollama or OpenAI."""

import json
import os
import re
import time
from dataclasses import dataclass
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ModelError(RuntimeError):
    def __init__(self, message, *, retryable=False, fatal=False):
        super().__init__(message)
        self.retryable = retryable
        self.fatal = fatal


@dataclass(frozen=True)
class AnnotationRequest:
    instructions: str
    text: str
    schema: dict
    images: tuple = ()


@dataclass(frozen=True)
class AnnotationResponse:
    text: str
    model: str
    seconds: float
    input_tokens: int | None
    output_tokens: int | None


def nullable(schema):
    kinds = schema["type"]
    return isinstance(kinds, list) and "null" in kinds


def sparse_schema(schema):
    if schema["type"] == "object":
        properties = schema["properties"]
        return {**schema, "properties": {name: sparse_schema(field) for name, field in properties.items()},
                "required": [name for name in schema["required"] if not nullable(properties[name])]}
    if schema["type"] == "array":
        return {**schema, "items": sparse_schema(schema["items"])}
    return schema


def fill_nulls(value, schema):
    if isinstance(value, dict) and schema["type"] == "object":
        fields = schema["properties"]
        return {**value, **{name: fill_nulls(value.get(name), field) for name, field in fields.items()
                            if name in value or nullable(field)}}
    if isinstance(value, list) and schema["type"] == "array":
        return [fill_nulls(row, schema["items"]) for row in value]
    return value


RESULT_KEYS = {
    "metric_name": "metric", "raw_value": "value", "raw_unit": "unit", "spread_value": "spread",
    "n_devices": "count", "time_point": "time", "time_unit": "time_unit",
    "device_id": "device", "measurement_id": "measurement",
    "cited_publication_id": "citation", "aggregation": "aggregation", "extraction_status": "status",
    "source_page": "page", "source_section": "section", "source_table": "table",
    "source_figure": "figure", "source_fragment": "quote",
}
VALUE_FIELDS = {"metric_name", "raw_value", "raw_unit", "spread_value", "n_devices", "time_point", "time_unit"}
CANONICAL_KEYS = {short: field for field, short in RESULT_KEYS.items()}
RESULT_FIELD_PATTERN = re.compile(r"\b(?:" + "|".join(RESULT_KEYS) + r")\b")


def grouped_result_schema(schema):
    def object_schema(fields):
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}

    fields = schema["properties"]["results"]["items"]["properties"]
    values = {RESULT_KEYS[key]: field for key, field in fields.items() if key in VALUE_FIELDS}
    context = {RESULT_KEYS[key]: field for key, field in fields.items() if key not in VALUE_FIELDS
               and key != "result_origin"}
    context["metrics"] = {"type": "array", "items": object_schema(values)}
    return object_schema({"results": {"type": "array", "items": object_schema(context)}})


def expand_result_groups(value):
    if not isinstance(value, dict) or set(value) != {"results"} or not isinstance(value["results"], list):
        raise ValueError("Ожидался список групп результатов")
    rows = []
    for group in value["results"]:
        if not isinstance(group, dict) or not isinstance(group.get("metrics"), list) or not group["metrics"]:
            raise ValueError("В группе отсутствуют метрики")
        context = {CANONICAL_KEYS.get(key, key): item for key, item in group.items() if key != "metrics"}
        context["result_origin"] = "cited" if context.get("cited_publication_id") else "primary"
        for metric in group["metrics"]:
            if not isinstance(metric, dict):
                raise ValueError("Метрика должна быть объектом")
            rows.append({**context, **{CANONICAL_KEYS.get(key, key): item for key, item in metric.items()}})
    return {"results": rows}


def post_json(url, payload, timeout, headers=None):
    request = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        with error:
            try:
                problem = json.loads(error.read(8192)).get("error", "")
            except (ValueError, AttributeError):
                problem = ""
        detail = problem.get("message", "") if isinstance(problem, dict) else problem
        if error.code == 429:
            code = problem.get("code") if isinstance(problem, dict) else None
            kind = problem.get("type") if isinstance(problem, dict) else None
            if code == "credit_balance_exhausted" or "no credits remaining" in str(detail).casefold():
                raise ModelError("HTTP 429: у организации закончились кредиты OpenAI API. Пополните баланс в API Billing.",
                                 fatal=True) from error
            if kind == "insufficient_quota" or code in (
                "insufficient_quota", "organization_spend_limit_exceeded", "project_spend_limit_exceeded",
                "organization_usage_limit_exceeded",
            ):
                raise ModelError(f"HTTP 429: проверьте баланс и лимиты OpenAI API. {detail}", fatal=True) from error
        raise ModelError(f"HTTP {error.code}: {detail}", retryable=error.code == 429 or error.code >= 500,
                         fatal=error.code in {401, 403, 404}) from error
    except (URLError, TimeoutError, HTTPException, OSError) as error:
        reason = getattr(error, "reason", error)
        if isinstance(reason, TimeoutError):
            raise ModelError(f"Истёк лимит {timeout} с для запроса к {url}") from error
        refused = isinstance(reason, ConnectionRefusedError)
        raise ModelError(f"Ошибка подключения к {url}: {reason}", retryable=not refused, fatal=refused) from error
    except ValueError as error:
        raise ModelError("Сервер вернул некорректный JSON", retryable=True) from error


class Ollama:
    name = "ollama"

    def __init__(self, model, timeout, *, url=None, threads=4, context=4096, max_output=2048):
        self.model = model or os.getenv("DATASET_OLLAMA_MODEL") or "qwen3.5:9b"
        self.timeout = timeout
        host = url or os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434"
        self.url = (host if "://" in host else f"http://{host}").rstrip("/")
        self.options = {"temperature": 0, "num_thread": threads, "num_ctx": context, "num_predict": max_output}

    def annotate(self, request):
        instructions = request.instructions.replace("Use null for any unknown field.", "")
        instructions += "\nOmit unknown or inapplicable optional fields. Use concise values."
        grouped = set(request.schema["properties"]) == {"results"}
        wire_schema = request.schema
        if grouped:
            wire_schema = grouped_result_schema(wire_schema)
            instructions = RESULT_FIELD_PATTERN.sub(lambda match: RESULT_KEYS[match[0]], instructions)
            instructions += ("\nSet citation only when attributing values to an explicitly identified reference. "
                             "Own measurements from the paper have no citation and use the matching device ID. "
                             "Skip changes such as an improvement in Voc by a given amount. "
                             "Omit literature values with no identifiable citation. Group measurements that share "
                             "device, conditions, status and source excerpt. Put each metric in the metrics array. "
                             "Copy the excerpt just once per group, using a short verbatim span containing every "
                             "number in the group. For a table use one group per row and aggregation.")
        message = {"role": "user", "content": request.text}
        if request.images:
            message["images"] = request.images
        payload = {"model": self.model, "messages": [{"role": "system", "content": instructions}, message],
                   "format": sparse_schema(wire_schema), "stream": False, "think": False,
                   "keep_alive": "5m", "options": self.options}
        start = time.monotonic()
        result = post_json(f"{self.url}/api/chat", payload, self.timeout)
        text = (result.get("message") or {}).get("content", "")
        if result.get("done_reason") == "length":
            raise ModelError("Ollama достигла предела токенов ответа")
        if not result.get("done") or not text:
            raise ModelError("Ollama вернула незавершённый ответ")
        value = json.loads(text)
        if grouped:
            value = expand_result_groups(value)
        value = fill_nulls(value, request.schema)
        return AnnotationResponse(json.dumps(value, ensure_ascii=False), result.get("model", self.model),
                                  time.monotonic() - start, result.get("prompt_eval_count"), result.get("eval_count"))


class OpenAI:
    name = "openai"

    def __init__(self, model, timeout, *, max_output=4096):
        self.model = model or os.getenv("DATASET_OPENAI_MODEL")
        self.key = os.getenv("OPENAI_API_KEY")
        if not self.key or not self.model:
            raise ValueError("Для OpenAI задайте OPENAI_API_KEY и --model или DATASET_OPENAI_MODEL")
        self.timeout = timeout
        self.max_output = max_output

    def annotate(self, request):
        content = [{"type": "input_text", "text": request.text}]
        content.extend({"type": "input_image", "image_url": f"data:image/jpeg;base64,{image}",
                        "detail": "high"} for image in request.images)
        payload = {
            "model": self.model,
            "instructions": request.instructions,
            "input": [{"role": "user", "content": content}],
            "text": {"format": {"type": "json_schema", "name": "article_annotation",
                                "schema": request.schema, "strict": True}},
            "max_output_tokens": self.max_output,
            "store": False,
        }
        start = time.monotonic()
        result = post_json("https://api.openai.com/v1/responses", payload, self.timeout,
                           {"Authorization": f"Bearer {self.key}"})
        pieces = [part for item in result.get("output", []) if item.get("type") == "message"
                  for part in item.get("content", [])]
        text = "".join(part["text"] for part in pieces if part.get("type") == "output_text")
        if result.get("status") != "completed" or any(p.get("type") == "refusal" for p in pieces) or not text:
            raise ModelError("OpenAI вернула незавершённую разметку или отказ")
        usage = result.get("usage") or {}
        return AnnotationResponse(text, result.get("model", self.model), time.monotonic() - start,
                                  usage.get("input_tokens"), usage.get("output_tokens"))
