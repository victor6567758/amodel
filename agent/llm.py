"""One thin wrapper around Ollama. Every model call in the project goes through here, which makes it
the natural place for the cross-cutting concerns of an agent:

  * structured output   - the reply must match a JSON schema (constrained decoding)
  * a token budget      - a ticket can never burn more than MAX_RUN_TOKENS
  * a context guard     - refuse prompts that cannot fit, and warn when Ollama may have truncated one
  * a response cache    - optional, for fast, repeatable development (never for benchmarking)
  * a tool loop         - bounded, read-only tool calling for "agentic" retrieval
  * metrics and audit   - tokens and timing per stage, plus an append-only trail of every call
"""
import hashlib
import json
import time
from collections.abc import Callable

import ollama
from pydantic import BaseModel, ValidationError

from agent.config import Settings
from agent.metrics import RunRecorder

CHARS_PER_TOKEN = 3          # deliberately pessimistic for source code
RESERVED_FOR_OUTPUT = 2048   # head-room we keep free for the model's answer


class BudgetExceeded(RuntimeError):
    """The ticket used up its token budget."""


class ContextOverflow(RuntimeError):
    """The prompt cannot fit in the context window we asked for."""


def estimate_tokens(*texts: str) -> int:
    return sum(len(t) for t in texts) // CHARS_PER_TOKEN + 1


def _text(message) -> str:
    return message["content"] if isinstance(message, dict) else (message.content or "")


class LLM:

    def __init__(self, settings: Settings, recorder: RunRecorder, cache=None):
        self.settings = settings
        self.recorder = recorder
        self.cache = cache if settings.cache_llm else None
        self.ollama_client = ollama.Client(host=settings.ollama_host)

    # ---- public methods ----------------------------------------------------

    def ask(self, model: str, system: str, user: str, schema: type[BaseModel], stage: str = "other",
            retries: int = 2):
        """One structured answer. Put stable text first and changing text last in `user`: Ollama reuses
        the cached prefix of the previous prompt, so a stable prefix means less prompt processing."""
        key = None
        if self.cache is not None:
            digest = hashlib.sha256(json.dumps([model, system, user, schema.model_json_schema()],
                                               sort_keys=True).encode()).hexdigest()
            key = f"llmcache:{digest}"
            hit = self.cache.get(key)
            if hit:
                try:
                    result = schema.model_validate_json(hit)
                    self.recorder.incr("cache_hits")
                    self.recorder.audit("llm_cache_hit", stage=stage, model=model)
                    return result
                except ValidationError:
                    pass
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self._structured(model, messages, schema, stage, retries, cache_key=key)

    def ask_with_tools(self, model: str, system: str, user: str, tools: list[Callable],
                       schema: type[BaseModel], stage: str = "other", max_steps: int = 6, retries: int = 2):
        """A bounded tool loop (the ReAct pattern): the model may call read-only tools, we run them and
        feed the results back, then a final structured call produces the answer. Two limits keep it safe:
        `max_steps` bounds the loop, and the tools themselves are read-only."""
        registry = {fn.__name__: fn for fn in tools}
        messages: list = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for _ in range(max_steps):
            resp = self._chat(model, messages, stage, tools=tools)
            calls = resp.message.tool_calls or []
            if not calls:
                break
            messages.append(resp.message)
            for call in calls:
                name, args = call.function.name, dict(call.function.arguments or {})
                fn = registry.get(name)
                try:
                    result = str(fn(**args)) if fn else f"unknown tool '{name}'"
                except Exception as exc:  # noqa: BLE001 - tool errors go back to the model as text
                    result = f"tool error: {exc}"
                self.recorder.audit("tool_call", stage=stage, tool=name, args=args, result_chars=len(result))
                messages.append({"role": "tool", "tool_name": name, "content": result[:4000]})
        messages.append({"role": "user", "content": "Stop searching. Give your final answer in the required JSON format."})
        return self._structured(model, messages, schema, stage, retries)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per text. With CACHE_LLM on, texts seen before come from Redis and only the
        unseen ones are sent to Ollama (embedding is deterministic, so this is safe)."""
        if not texts:
            return []
        if self.cache is None:
            return self.ollama_client.embed(model=self.settings.embed_model, input=texts).embeddings
        keys = [self._embed_key(t) for t in texts]
        vectors = [json.loads(hit) if hit else None for hit in self.cache.mget(keys)]
        missing = [i for i, v in enumerate(vectors) if v is None]
        if missing:
            fresh = self.ollama_client.embed(model=self.settings.embed_model, input=[texts[i] for i in missing]).embeddings
            for i, vec in zip(missing, fresh):
                vectors[i] = vec
                self.cache.set(keys[i], json.dumps(vec), ex=7 * 86400)
        if len(texts) > len(missing):
            self.recorder.incr("embed_cache_hits", len(texts) - len(missing))
        return vectors

    # ---- private methods ---------------------------------------------------

    def _chat(self, model: str, messages: list, stage: str, schema: type[BaseModel] | None = None,
              tools: list[Callable] | None = None):
        if self.recorder.tokens_used() >= self.settings.max_run_tokens:
            raise BudgetExceeded(f"token budget of {self.settings.max_run_tokens} used up before stage '{stage}'")
        estimate = estimate_tokens(*(_text(m) for m in messages))
        if estimate > self.settings.num_ctx - RESERVED_FOR_OUTPUT:
            raise ContextOverflow(f"prompt for '{stage}' is about {estimate} tokens but NUM_CTX is "
                                  f"{self.settings.num_ctx}; reduce CONTEXT_BUDGET_TOKENS or the ticket size")
        kwargs = {"model": model, "messages": messages, "keep_alive": self.settings.keep_alive,
                  # NUM_CTX must be identical on every call: a different value makes Ollama reload the model
                  "options": {"temperature": 0.1, "num_ctx": self.settings.num_ctx}}
        if schema is not None:
            kwargs["format"] = schema.model_json_schema()
        if tools:
            kwargs["tools"] = tools
        t0 = time.time()
        resp = self.ollama_client.chat(**kwargs)
        tokens_in, tokens_out = self.recorder.record_llm(model, resp, time.time() - t0, stage)
        if tokens_in >= self.settings.num_ctx - 64:     # heuristic: Ollama silently drops what does not fit
            self.recorder.incr("ctx_near_limit")
            self.recorder.audit("context_truncation_suspected", stage=stage, model=model,
                           prompt_tokens=tokens_in, num_ctx=self.settings.num_ctx)
        self.recorder.audit("llm_call", stage=stage, model=model, tokens_in=tokens_in, tokens_out=tokens_out,
                       prompt_sha=hashlib.sha256(_text(messages[-1]).encode()).hexdigest()[:12])
        return resp

    def _structured(self, model, messages, schema, stage, retries, cache_key=None):
        last_error = ""
        for _ in range(retries + 1):
            resp = self._chat(model, messages, stage, schema=schema)
            content = resp.message.content
            try:
                result = schema.model_validate_json(content)
            except ValidationError as exc:   # schema-valid JSON can still fail our own validators
                last_error = str(exc)
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"That did not match the schema: {last_error}\nTry again."},
                ]
                continue
            if cache_key and self.cache is not None:
                self.cache.set(cache_key, content, ex=7 * 86400)
            return result
        raise RuntimeError(f"Model {model} never produced valid output: {last_error}")

    def _embed_key(self, text: str) -> str:
        """The model name is part of the key: vectors from different models must never be mixed."""
        return "embcache:" + hashlib.sha256(json.dumps([self.settings.embed_model, text]).encode()).hexdigest()
