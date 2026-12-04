"""Async OpenAI-compatible client for a vLLM server: structured JSON output, rate limiting,
retries, and an on-disk cache keyed by (item key, prompt hash)."""

import asyncio
import hashlib
import json
import logging
import random
import time
from pathlib import Path

import jsonschema
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

log = logging.getLogger("constructs.llm")


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class RateLimiter:
    """Simple async limiter: at most `rate` request starts per second."""

    def __init__(self, rate: float):
        self.interval = 1.0 / rate if rate > 0 else 0.0
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def wait(self):
        if not self.interval:
            return
        async with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + self.interval
        if delay > 0:
            await asyncio.sleep(delay)


class NonRetryable(Exception):
    pass


class StructuredLLM:
    def __init__(self, base_url: str, model: str, *, temperature: float = 0.0, max_tokens: int = 4096,
                 enable_thinking: bool = False, concurrency: int = 32, rate: float = 20.0,
                 max_retries: int = 4, timeout: float = 600.0, seed: int = 0):
        self.client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout, max_retries=0)
        self.model = model
        self.gen = dict(temperature=temperature, max_tokens=max_tokens, seed=seed)
        self.enable_thinking = enable_thinking
        self.sem = asyncio.Semaphore(concurrency)
        self.limiter = RateLimiter(rate)
        self.max_retries = max_retries

    def prompt_hash(self, system: str, user_template: str, schema: dict) -> str:
        """Hash of everything that determines the response apart from the item itself."""
        return sha({"system": system, "user_template": user_template, "schema": schema, "model": self.model,
                    "gen": self.gen, "enable_thinking": self.enable_thinking})[:16]

    async def complete_json(self, system: str, user: str, schema: dict, schema_name: str) -> tuple[dict, dict]:
        """Returns (parsed_json, meta). Retries transient errors and invalid JSON; raises on final failure."""
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                async with self.sem:
                    await self.limiter.wait()
                    t0 = time.time()
                    resp = await self.client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                        response_format={"type": "json_schema",
                                         "json_schema": {"name": schema_name, "schema": schema, "strict": True}},
                        extra_body={"chat_template_kwargs": {"enable_thinking": self.enable_thinking}},
                        **self.gen,
                    )
                choice = resp.choices[0]
                text = choice.message.content or ""
                if choice.finish_reason == "length":
                    # Deterministic at temperature 0, so retrying would just repeat the truncation.
                    raise NonRetryable(f"output truncated at max_tokens ({len(text)} chars)")
                data = json.loads(text)
                jsonschema.validate(data, schema)
                meta = {"attempts": attempt, "latency_s": round(time.time() - t0, 2),
                        "prompt_tokens": resp.usage.prompt_tokens if resp.usage else None,
                        "completion_tokens": resp.usage.completion_tokens if resp.usage else None}
                return data, meta
            except NonRetryable:
                raise
            except APIStatusError as e:
                if e.status_code in (400, 404, 422):  # bad request (e.g. context too long): not transient
                    raise NonRetryable(f"HTTP {e.status_code}: {str(e)[:500]}") from e
                last_err = e
            except (APIConnectionError, APITimeoutError, json.JSONDecodeError, jsonschema.ValidationError) as e:
                last_err = e
            backoff = min(60.0, 2 ** attempt) + random.random()
            log.warning("attempt %d/%d failed (%s: %s); retrying in %.1fs", attempt, self.max_retries,
                        type(last_err).__name__, str(last_err)[:200], backoff)
            await asyncio.sleep(backoff)
        raise RuntimeError(f"failed after {self.max_retries} attempts: {type(last_err).__name__}: {last_err}")


class JsonCache:
    """One JSON file per item under <root>/<prompt_hash>/<sha(key)[:2]>/<sha(key)>.json."""

    def __init__(self, root: Path, prompt_hash: str):
        self.dir = Path(root) / prompt_hash

    def _path(self, key: str) -> Path:
        h = hashlib.sha256(key.encode()).hexdigest()
        return self.dir / h[:2] / f"{h}.json"

    def get(self, key: str):
        p = self._path(key)
        if p.exists():
            try:
                return json.loads(p.read_text())
            except json.JSONDecodeError:
                return None
        return None

    def put(self, key: str, value: dict):
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        tmp.replace(p)
