"""LLM clients for the explainer (blueprint §4 "Knowledge and LLM"; Day 8).

- ``OllamaClient`` calls a local Ollama server over its REST API (``/api/chat``) with the output
  schema as ``format``, so decoding is constrained to the JSON schema. Temperature is low and the
  seed fixed. The standard library's ``urllib`` is used instead of the ``ollama`` package: two
  endpoints do not justify another dependency (and its own) in an audited supply chain.
- ``RecordingClient`` wraps a client and appends every response to a JSONL file.
- ``ReplayClient`` answers from such a file without a model. CI and the Day 12 injection suite use
  it: model outputs are recorded once on the Mac, then re-validated on every push.
- ``CachedClient`` replays what is recorded and calls the model for the rest (resumable runs).

Responses are keyed by a hash of the model name, the messages and the schema, so a replayed
answer is only used for exactly the prompt that produced it.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

Messages = list[dict[str, str]]


class LLMError(RuntimeError):
    """The model could not be reached or returned nothing usable."""


@dataclass(frozen=True)
class LLMInfo:
    backend: str
    model: str
    digest: str | None = None
    temperature: float | None = None
    seed: int | None = None


class LLMClient(Protocol):
    def info(self) -> LLMInfo: ...

    def complete(self, messages: Messages, schema: dict[str, Any]) -> str: ...


def _row_key(row: dict[str, Any]) -> str:
    """A recorded row's prompt hash (``key`` in recordings made before Day 12)."""
    return str(row.get("prompt_sha256") or row["key"])


def request_key(model: str, messages: Messages, schema: dict[str, Any]) -> str:
    blob = json.dumps([model, messages, schema], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class OllamaClient:
    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "qwen2.5:7b-instruct",
        temperature: float = 0.1,
        seed: int = 42,
        num_ctx: int = 8192,
        timeout: float = 300.0,
    ) -> None:
        if not host.startswith(("http://", "https://")):
            raise ValueError(f"OLLAMA_HOST must be an http(s) URL, got {host!r}")
        self.host = host.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.num_ctx = num_ctx
        self.timeout = timeout
        self._digest: str | None = None

    def _request(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310 - scheme checked in __init__
            f"{self.host}{path}", data=data, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 - http(s) only, checked in __init__  # nosec B310
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise LLMError(f"Ollama {path} returned HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise LLMError(
                f"Cannot reach Ollama at {self.host} ({e}). Start it with `ollama serve` "
                "(or open the Ollama app)."
            ) from e

    def check(self) -> LLMInfo:
        """Fail early, with a useful message, if the server is down or the model is not pulled."""
        tags = self._request("/api/tags").get("models", [])
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        for m in tags:
            if m.get("name") in (self.model, wanted) or m.get("model") in (self.model, wanted):
                self._digest = m.get("digest")
                return self.info()
        available = ", ".join(sorted(m.get("name", "?") for m in tags)) or "none"
        raise LLMError(
            f"Model {self.model!r} is not pulled. Run `ollama pull {self.model}` "
            f"(available: {available})."
        )

    def info(self) -> LLMInfo:
        return LLMInfo("ollama", self.model, self._digest, self.temperature, self.seed)

    def complete(self, messages: Messages, schema: dict[str, Any]) -> str:
        resp = self._request(
            "/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "format": schema,
                "stream": False,
                "keep_alive": "10m",
                "options": {
                    "temperature": self.temperature,
                    "seed": self.seed,
                    "num_ctx": self.num_ctx,
                },
            },
        )
        content = (resp.get("message") or {}).get("content")
        if not content:
            raise LLMError(f"Ollama returned no content: {str(resp)[:200]}")
        return str(content)


class RecordingClient:
    def __init__(self, inner: LLMClient, path: Path) -> None:
        self.inner = inner
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def info(self) -> LLMInfo:
        return self.inner.info()

    def complete(self, messages: Messages, schema: dict[str, Any]) -> str:
        text = self.inner.complete(messages, schema)
        info = self.inner.info()
        row = {
            # SHA-256 of model + messages + schema. Not named "key": Gitleaks reads
            # "key": "<64 hex>" as an API key (Day 12: 122 false findings in one commit).
            "prompt_sha256": request_key(info.model, messages, schema),
            "model": info.model,
            "digest": info.digest,
            "text": text,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return text


class ReplayClient:
    last_hit = True  # every answer is a recording: never timed as a model call

    def __init__(self, path: Path, model: str | None = None) -> None:
        if not path.exists():
            raise LLMError(
                f"No recorded responses at {path}; run `ae explain --llm ollama` first (it records every response)"
            )
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            raise LLMError(f"{path} is empty")
        self.model = model or rows[-1]["model"]
        self.digest = next((r.get("digest") for r in rows if r["model"] == self.model), None)
        self._responses = {_row_key(r): r["text"] for r in rows if r["model"] == self.model}

    def info(self) -> LLMInfo:
        return LLMInfo("replay", self.model, self.digest)

    def complete(self, messages: Messages, schema: dict[str, Any]) -> str:
        key = request_key(self.model, messages, schema)
        if key not in self._responses:
            raise LLMError("no recorded response for this prompt (prompt or alert changed?)")
        return self._responses[key]


class CachedClient:
    """Replay what is recorded, call (and record) the inner client for the rest.

    Makes a long live run resumable (the Day 12 injection suite is ~130 calls at ~50 s each):
    interrupt it, run it again, and only the missing prompts reach the model.
    """

    def __init__(self, inner: LLMClient, path: Path) -> None:
        self.inner = inner
        self.recorder = RecordingClient(inner, path)
        self._cache: dict[str, str] = {}
        if path.exists():
            model = inner.info().model
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row["model"] == model:
                        self._cache[_row_key(row)] = row["text"]
        self.hits = 0
        self.last_hit = False  # whether the latest ``complete`` was answered from the cache
        self.live_latencies: list[float] = []  # seconds, calls the cache could not answer

    def info(self) -> LLMInfo:
        return self.inner.info()

    def complete(self, messages: Messages, schema: dict[str, Any]) -> str:
        key = request_key(self.inner.info().model, messages, schema)
        if key in self._cache:
            self.hits += 1
            self.last_hit = True
            return self._cache[key]
        self.last_hit = False
        t0 = time.perf_counter()
        text = self.recorder.complete(messages, schema)
        self.live_latencies.append(round(time.perf_counter() - t0, 3))
        self._cache[key] = text
        return text


def timed(client: LLMClient, messages: Messages, schema: dict[str, Any]) -> tuple[str, float]:
    t0 = time.perf_counter()
    text = client.complete(messages, schema)
    return text, time.perf_counter() - t0
