"""Run recording and the audit trail. Everything is plain key/value data in Redis.

The agent never talks to Prometheus. A separate exporter (agent/exporter.py) reads Redis
and exposes the numbers, so short-lived `docker compose run` containers still show up.

Redis layout:
  runs                  set of run ids
  run:<id>              hash with one record per ticket run (including tokens per stage)
  llm:<model>           hash with token and timing totals per model
  llm_models            set of model names
  llmcache:<sha>        cached model answers (only when CACHE_LLM=true)
  audit                 stream: one entry per model call, tool call, file write, policy decision
"""
import json
import time
from contextlib import contextmanager

import redis


def get_redis(url: str) -> redis.Redis:
    return redis.Redis.from_url(url, decode_responses=True)


class RunRecorder:
    def __init__(self, r: redis.Redis, run_id: str, **meta):
        self.redis = r
        self.run_id = run_id
        self.redis_key = f"run:{run_id}"
        self.started_at = time.time()
        r.sadd("runs", run_id)
        r.hset(self.redis_key, mapping={"run_id": run_id, "started_at": int(self.started_at),
                                  **{k: str(v) for k, v in meta.items()}})

    def set(self, **fields) -> None:
        self.redis.hset(self.redis_key, mapping={k: str(v) for k, v in fields.items()})

    def incr(self, field: str, n: int = 1) -> None:
        self.redis.hincrby(self.redis_key, field, n)

    @contextmanager
    def stage(self, name: str):
        """Time one stage, store the time, and print a progress line so a human can follow the run."""
        print(f"  > {name} ...", flush=True)
        t0 = time.time()
        try:
            yield
        finally:
            elapsed = time.time() - t0
            self.redis.hincrbyfloat(self.redis_key, f"t_{name}", elapsed)
            print(f"  < {name} finished in {elapsed:.1f}s", flush=True)

    def tokens_used(self) -> int:
        return int(self.redis.hget(self.redis_key, "tok_in") or 0) + int(self.redis.hget(self.redis_key, "tok_out") or 0)

    def record_llm(self, model: str, resp, wall_seconds: float, stage: str = "other") -> tuple[int, int]:
        """`resp` is an Ollama ChatResponse; durations are reported in nanoseconds."""
        tokens_in = getattr(resp, "prompt_eval_count", 0) or 0
        tokens_out = getattr(resp, "eval_count", 0) or 0
        gen_seconds = (getattr(resp, "eval_duration", 0) or 0) / 1e9
        self.redis.sadd("llm_models", model)
        pipe = self.redis.pipeline()
        pipe.hincrby(f"llm:{model}", "calls", 1)
        pipe.hincrby(f"llm:{model}", "tokens_in", tokens_in)
        pipe.hincrby(f"llm:{model}", "tokens_out", tokens_out)
        pipe.hincrbyfloat(f"llm:{model}", "gen_seconds", gen_seconds)
        pipe.hincrbyfloat(f"llm:{model}", "wall_seconds", wall_seconds)
        # per-run totals, and per-stage totals: this is how we see WHERE tokens go
        pipe.hincrby(self.redis_key, "tok_in", tokens_in)
        pipe.hincrby(self.redis_key, "tok_out", tokens_out)
        pipe.hincrby(self.redis_key, f"tin_{stage}", tokens_in)
        pipe.hincrby(self.redis_key, f"tout_{stage}", tokens_out)
        pipe.execute()
        return tokens_in, tokens_out

    def audit(self, event: str, **data) -> None:
        """Append-only trail of what the agent did and what the guardrails decided."""
        self.redis.xadd("audit", {"run_id": self.run_id, "event": event, "ts": f"{time.time():.3f}",
                              "data": json.dumps(data, default=str)[:2000]}, maxlen=50000, approximate=True)

    def finish(self, outcome: str, reason: str = "") -> None:
        self.set(outcome=outcome, failure_reason=reason, duration_s=round(time.time() - self.started_at, 1))
