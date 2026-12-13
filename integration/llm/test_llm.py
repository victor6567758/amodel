"""Integration test for agent/llm.py, wired exactly like execute_run() in agent/cli.py.

The production path with your .env settings: get_redis(REDIS_URL) -> RunRecorder -> LLM
(OLLAMA_HOST, CODER_MODEL, EMBED_MODEL), including the real Redis response cache.

What it checks
    1. ask()       the real model writes JSON that matches a Pydantic schema, and the token counts
                   land in the run record and in the audit stream in Redis
    2. cache       the same prompt asked twice is answered from Redis and spends no tokens
    3. embed()     one vector per text, deterministic, and cached per model + text
    4. guards      a used-up token budget and an oversized prompt stop the call before Ollama is
                   asked anything (a fake client would fail the test if it were called)

Needs: `docker compose up -d` (Redis) and Ollama with CODER_MODEL and EMBED_MODEL pulled. A missing
service or model skips instead of failing. Cleanup deletes the cache keys and the Redis run record
this test created; entries that were already in Redis are never touched.

Run by hand from the project root (a real model answers, so it takes a few seconds):

    python -m pytest integration/llm -v -s
"""
import dataclasses
import json
import uuid
from types import SimpleNamespace

import ollama
import pytest
from pydantic import BaseModel

from agent.llm import LLM, BudgetExceeded, ContextOverflow


class Echo(BaseModel):
    """The smallest useful schema: one string the model has to copy exactly."""
    value: str


def step(title: str) -> None:
    print(f"\n=== {title}")


def audit_events(redis_client, run_id: str, event: str) -> list[dict]:
    """Every `event` this run appended to the audit stream, oldest first."""
    entries = redis_client.xrevrange("audit", count=1000)
    return [json.loads(fields["data"]) for _, fields in reversed(entries)
            if fields["event"] == event and fields["run_id"] == run_id]


# ----------------------------------------------------------------------------- setup / cleanup
@pytest.fixture
def run_id():
    return f"it-llm-{uuid.uuid4().hex[:6]}"            # same idea as the run id in cli.execute_run


@pytest.fixture
def coder_ready(settings, services_ready):
    """Skip unless CODER_MODEL is pulled too: the shared fixture only insists on EMBED_MODEL."""
    names = [m.model for m in ollama.Client(host=settings.ollama_host).list().models]
    wanted = settings.coder_model
    if not any(n == wanted or n.split(":")[0] == wanted.split(":")[0] for n in names):
        pytest.skip(f"coder model missing, run: ollama pull {wanted}")


@pytest.fixture
def llm_cache(redis_client):
    """The real Redis cache. Deletes only the keys this test added, pre-existing entries stay."""
    before = set(redis_client.scan_iter("llmcache:*")) | set(redis_client.scan_iter("embcache:*"))
    yield redis_client
    new = (set(redis_client.scan_iter("llmcache:*")) | set(redis_client.scan_iter("embcache:*"))) - before
    if new:
        redis_client.delete(*new)
        print(f"\n[cleanup] deleted {len(new)} cache key(s)")


@pytest.fixture
def cached_llm(settings, recorder, llm_cache):
    """The same constructor call as cli.execute_run, with CACHE_LLM forced on for the cache checks."""
    return LLM(dataclasses.replace(settings, cache_llm=True), recorder, cache=llm_cache)


# ------------------------------------------------------------------------------------- the test
def test_llm_against_real_ollama_and_redis(settings, services_ready, coder_ready, cached_llm, recorder,
                                           llm_cache, run_id):
    print(f"\nOllama: {settings.ollama_host}  coder model: {settings.coder_model}  "
          f"embed model: {settings.embed_model}  Redis: {settings.redis_url}")

    # ---- 1. structured output: the real model fills a schema, Redis gets tokens and an audit entry
    step("1. ask() returns schema-valid JSON and records tokens and the audit trail")
    token = uuid.uuid4().hex[:8]                      # unique prompt: the cache is guaranteed cold
    system = "You copy the token into the JSON. Never change it."
    question = f"Copy this token into the value field, exactly: {token}"
    answer = cached_llm.ask(settings.coder_model, system, question, Echo, stage="it-llm")
    print(f"  answer: {answer.value!r} (expected {token!r})")
    assert isinstance(answer, Echo) and answer.value == token
    assert recorder.tokens_used() > 0

    record = llm_cache.hgetall(f"run:{run_id}")
    assert int(record["tok_in"]) > 0 and int(record["tok_out"]) > 0
    assert int(record["tin_it-llm"]) == int(record["tok_in"])        # per-stage totals are kept too
    calls = audit_events(llm_cache, run_id, "llm_call")
    assert calls and calls[-1]["stage"] == "it-llm" and calls[-1]["model"] == settings.coder_model

    # ---- 2. the response cache: the same prompt costs nothing the second time
    step("2. an identical prompt is answered from Redis and spends no tokens")
    spent = recorder.tokens_used()
    hits_before = int(llm_cache.hget(f"run:{run_id}", "cache_hits") or 0)
    same = cached_llm.ask(settings.coder_model, system, question, Echo, stage="it-llm")
    assert same == answer
    assert recorder.tokens_used() == spent
    assert int(llm_cache.hget(f"run:{run_id}", "cache_hits") or 0) == hits_before + 1
    hits = audit_events(llm_cache, run_id, "llm_cache_hit")
    assert hits and hits[-1]["stage"] == "it-llm"
    print(f"  second answer was free: tokens still {spent}")

    # ---- 3. embeddings: real vectors, deterministic, and cached per model + text
    step("3. embed() returns one vector per text, deterministic, and cached per model + text")
    unique = uuid.uuid4().hex[:8]                     # never-seen texts, so the first call is a miss
    discount, password = f"apply a discount {unique}", f"hash a password {unique}"
    vectors = cached_llm.embed([discount, discount, password])
    print(f"  {len(vectors)} vectors, {len(vectors[0])} numbers each")
    assert len(vectors) == 3 and len(vectors[0]) > 100
    assert vectors[0] == vectors[1] and vectors[0] != vectors[2]     # same text -> same vector
    assert cached_llm.embed([discount]) == [vectors[0]]              # served from Redis
    assert int(llm_cache.hget(f"run:{run_id}", "embed_cache_hits") or 0) == 1

    # ---- 4. guards: both fail before any network call (the fake client would fail the test)
    step("4. a used-up budget and an oversized prompt stop the call before Ollama is asked")
    def fail_chat(**kwargs):
        pytest.fail(f"a guard should have raised before calling Ollama, got {sorted(kwargs)}")

    broke = LLM(dataclasses.replace(settings, max_run_tokens=0), recorder)
    broke.ollama_client = SimpleNamespace(chat=fail_chat)
    with pytest.raises(BudgetExceeded, match="before stage 'it-guard'"):
        broke.ask(settings.coder_model, "s", "u", Echo, stage="it-guard")

    small = LLM(dataclasses.replace(settings, num_ctx=4096), recorder)
    small.ollama_client = SimpleNamespace(chat=fail_chat)
    with pytest.raises(ContextOverflow, match="NUM_CTX is 4096"):
        small.ask(settings.coder_model, "s", "x" * 20_000, Echo, stage="it-guard")
    print("  both guards fired without a model call")
