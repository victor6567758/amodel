"""Turns the run records in Redis into Prometheus metrics. Runs as its own container."""
import time
from collections import defaultdict

from prometheus_client import REGISTRY, start_http_server
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

from agent.config import load_settings
from agent.metrics import get_redis

SUCCESS = {"ready", "pr_open", "merged"}
STAGES = ["index", "plan", "tests", "code", "checks", "review", "publish"]


def _f(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


class RedisCollector:
    def __init__(self, url: str):
        self.redis = get_redis(url)

    def collect(self):
        runs = [self.redis.hgetall(f"run:{rid}") for rid in self.redis.smembers("runs")]
        runs = [x for x in runs if x.get("outcome")]          # only finished runs

        by_group = defaultdict(list)                           # (model, rag) -> runs
        for run in runs:
            by_group[(run["model"], run.get("retrieval", "rag"))].append(run)

        count = CounterMetricFamily("agentflow_runs", "Finished runs", labels=["model", "retrieval", "outcome"])
        success = GaugeMetricFamily("agentflow_success_ratio", "Share of runs that ended well", labels=["model", "retrieval"])
        first = GaugeMetricFamily("agentflow_first_pass_ratio", "Share approved on the first attempt", labels=["model", "retrieval"])
        ac = GaugeMetricFamily("agentflow_ac_coverage_ratio", "Average share of acceptance criteria satisfied", labels=["model", "retrieval"])
        attempts = GaugeMetricFamily("agentflow_attempts_avg", "Average coder attempts per run", labels=["model", "retrieval"])
        duration = GaugeMetricFamily("agentflow_duration_seconds_avg", "Average wall-clock seconds per run", labels=["model", "retrieval"])
        stage = GaugeMetricFamily("agentflow_stage_seconds_avg", "Average seconds per stage", labels=["model", "retrieval", "stage"])
        tokens_stage = GaugeMetricFamily("agentflow_stage_tokens_avg", "Average tokens per ticket by stage",
                                         labels=["model", "retrieval", "stage", "direction"])
        tokens_run = GaugeMetricFamily("agentflow_run_tokens_avg", "Average total tokens per ticket",
                                       labels=["model", "retrieval"])
        near_limit = CounterMetricFamily("agentflow_context_near_limit", "Prompts that may have been truncated",
                                         labels=["model"])
        cache_hits = CounterMetricFamily("agentflow_llm_cache_hits", "Model calls served from the Redis cache",
                                         labels=["model"])
        failures = CounterMetricFamily("agentflow_failures", "Failed runs by reason", labels=["model", "reason"])
        per_run = GaugeMetricFamily("agentflow_run_duration_seconds", "Duration of each run",
                                    labels=["run_id", "model", "issue", "outcome"])

        fail_counts = defaultdict(int)
        for (model, rag), rs in by_group.items():   # `rag` holds the retrieval mode
            n = len(rs)
            outcomes = defaultdict(int)
            for x in rs:
                outcomes[x["outcome"]] += 1
                if x["outcome"] not in SUCCESS:
                    fail_counts[(model, x.get("failure_reason") or "unknown")] += 1
                per_run.add_metric([x.get("run_id", ""), model, x.get("issue", "?"), x["outcome"]], _f(x.get("duration_s")))
            for outcome, c in outcomes.items():
                count.add_metric([model, rag, outcome], c)
            success.add_metric([model, rag], sum(x["outcome"] in SUCCESS for x in rs) / n)
            first.add_metric([model, rag], sum(_f(x.get("first_pass")) for x in rs) / n)
            ac.add_metric([model, rag], sum(_f(x.get("ac_passed")) / max(_f(x.get("ac_total")), 1) for x in rs) / n)
            attempts.add_metric([model, rag], sum(_f(x.get("attempts")) for x in rs) / n)
            duration.add_metric([model, rag], sum(_f(x.get("duration_s")) for x in rs) / n)
            tokens_run.add_metric([model, rag], sum(_f(x.get("tok_in")) + _f(x.get("tok_out")) for x in rs) / n)
            near_limit.add_metric([model], sum(_f(x.get("ctx_near_limit")) for x in rs))
            cache_hits.add_metric([model], sum(_f(x.get("cache_hits")) for x in rs))
            for st in STAGES:
                stage.add_metric([model, rag, st], sum(_f(x.get(f"t_{st}")) for x in rs) / n)
                tokens_stage.add_metric([model, rag, st, "prompt"], sum(_f(x.get(f"tin_{st}")) for x in rs) / n)
                tokens_stage.add_metric([model, rag, st, "output"], sum(_f(x.get(f"tout_{st}")) for x in rs) / n)
        for (model, reason), c in fail_counts.items():
            failures.add_metric([model, reason], c)

        tps = GaugeMetricFamily("agentflow_llm_tokens_per_second", "Generation speed", labels=["model"])
        tok_out = CounterMetricFamily("agentflow_llm_tokens_out", "Tokens generated", labels=["model"])
        tok_in = CounterMetricFamily("agentflow_llm_tokens_in", "Prompt tokens processed", labels=["model"])
        calls = CounterMetricFamily("agentflow_llm_calls", "Model calls", labels=["model"])
        for model in self.redis.smembers("llm_models"):
            h = self.redis.hgetall(f"llm:{model}")
            if _f(h.get("gen_seconds")) > 0:
                tps.add_metric([model], _f(h.get("tokens_out")) / _f(h.get("gen_seconds")))
            tok_out.add_metric([model], _f(h.get("tokens_out")))
            tok_in.add_metric([model], _f(h.get("tokens_in")))
            calls.add_metric([model], _f(h.get("calls")))

        yield from (count, success, first, ac, attempts, duration, stage, tokens_stage, tokens_run, near_limit,
                    cache_hits, failures, per_run, tps, tok_out, tok_in, calls)


if __name__ == "__main__":
    REGISTRY.register(RedisCollector(load_settings().redis_url))
    start_http_server(9100)
    print("exporter listening on :9100/metrics")
    while True:
        time.sleep(3600)
