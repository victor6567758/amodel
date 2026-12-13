"""Shared setup for the integration tests (real Ollama, real Redis, real .env).

This folder sits next to tests/, not inside it, so the unit-test conftest (which hides .env on purpose)
does not apply here: settings load exactly like in the real app.
"""
import uuid

import ollama
import pytest

from agent.config import load_settings
from agent.llm import LLM
from agent.metrics import RunRecorder, get_redis


@pytest.fixture
def settings():
    return load_settings()          # reads .env exactly like `python -m agent run`


@pytest.fixture
def services_ready(settings):
    """Skip (not fail) when Ollama, the embedding model or Redis is not available on this machine."""
    try:
        names = [m.model for m in ollama.Client(host=settings.ollama_host).list().models]
    except Exception as exc:        # noqa: BLE001 - any connection problem means "not available"
        pytest.skip(f"Ollama is not reachable at {settings.ollama_host}: {exc}")
    wanted = settings.embed_model
    if not any(n == wanted or n.split(":")[0] == wanted.split(":")[0] for n in names):
        pytest.skip(f"embedding model missing, run: ollama pull {wanted}")
    try:
        get_redis(settings.redis_url).ping()
    except Exception as exc:        # noqa: BLE001
        pytest.skip(f"Redis is not reachable at {settings.redis_url} (docker compose up -d?): {exc}")


@pytest.fixture
def run_id():
    return f"it-{uuid.uuid4().hex[:6]}"                # same idea as the run id in cli.execute_run


@pytest.fixture
def redis_client(settings, run_id, services_ready):
    r = get_redis(settings.redis_url)                  # the real Redis from docker compose
    yield r
    r.delete(f"run:{run_id}")                          # cleanup: the record RunRecorder created
    r.srem("runs", run_id)
    print(f"\n[cleanup] removed Redis run record {run_id}")


@pytest.fixture
def recorder(redis_client, settings, run_id):
    return RunRecorder(redis_client, run_id, model=settings.coder_model, retrieval=settings.retrieval,
                       integration_test=1)


@pytest.fixture
def llm(settings, recorder, redis_client):
    return LLM(settings, recorder, cache=redis_client)    # same constructor call as cli.execute_run
